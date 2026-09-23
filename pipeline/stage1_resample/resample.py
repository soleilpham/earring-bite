"""Derive wall-clock time for each earring's samples from its own clock.

Input:  stage_1/P#_<device>_data_and_log.txt      (or *_outside_data.txt)
Output: stage_1/P#_<device>_resampled.txt         (or *_outside_resampled.txt)

Column layout in, 11 columns with a header:
  0 earring_ms  1 unix_ms  2 datetime  3 device  4 ppg_ir  5 ppg_green
  6 acc_x  7 acc_y  8 acc_z  9 temperature  10 label

Column layout out, 10 columns (`device` drops out; it is in the filename):
  earring_ms, unix_ms, datetime, ppg_ir, ppg_green, acc_x, acc_y, acc_z,
  temperature, label

NO RESAMPLING GRID AND NO INTERPOLATION. Every real sample passes through
unchanged and in order; the only derived values are `unix_ms` and `datetime`,
recomputed from `earring_ms` through a linear fit. A dropped BLE packet stays a
gap between two real adjacent rows — it never becomes a synthetic filled-in row.

Why fit at all: the phone stamps one `System.currentTimeMillis()` per BLE packet
and back-fills the 16 samples inside it at a nominal 20 ms, so the raw `unix_ms`
carries BLE arrival jitter that the earring's own clock does not. The fit keeps
the earring's spacing and borrows only the phone's rate and offset. The two
clocks are genuinely independent — measured on P10/L their difference drifts
+112 ms/hour (a real +31 ppm oscillator difference), which is exactly what the
slope recovers.

A device reboot resets `earring_ms` near zero (see epochs.py); samples are split
into independent epochs at each reset, and each epoch is fitted separately, then
all epochs are concatenated in arrival order.
"""
from __future__ import annotations
import os

import numpy as np
import pandas as pd

from .parse  import parse_data_and_log
from .fit    import (predict_unix_ms, unix_to_utc_str, segment_bounds,
                     fit_segment, offset_for_slope)
from .epochs import detect_epochs
from .. import config as C

_OUT_COLUMNS = ["earring_ms", "unix_ms", "datetime", "ppg_ir", "ppg_green",
                "acc_x", "acc_y", "acc_z", "temperature", "label"]


def _fit_epoch(earring_ms: np.ndarray, unix_ms: np.ndarray):
    """Fit one epoch as gap-split segments; return (slope, intercept, segments).

    `segments` is [(lo, hi, slope, intercept, slope_trusted), ...] covering the
    epoch in order. See fit.py's `fit_segment` for why a segment's slope can be
    refused: a short burst of packets flushed after a dropout cannot identify a
    clock rate, and least squares over one returned slopes as far off as -175.99
    on this data. Refused segments reuse the reference slope and fit only their
    offset.
    """
    bounds = segment_bounds(earring_ms, C.stage1.fit_gap_ms)
    fitted = []
    for lo, hi in bounds:
        sl, ic, trusted = fit_segment(
            earring_ms[lo:hi], unix_ms[lo:hi],
            min_span_ms   = C.stage1.min_fit_span_ms,
            min_samples   = C.stage1.min_fit_samples,
            max_slope_dev = C.stage1.max_slope_dev)
        fitted.append([lo, hi, sl, ic, trusted])

    trusted = [f for f in fitted if f[4]]
    if trusted:
        # Reference = the trusted segment covering the most earring time, i.e.
        # the one whose slope is best identified, not merely the first.
        ref = max(trusted, key=lambda f: earring_ms[f[1] - 1] - earring_ms[f[0]])
        ref_slope, ref_intercept = ref[2], ref[3]
    else:
        # Nothing here can identify a rate. 1.0 is the honest prior: both clocks
        # count real milliseconds, so only the offset is left to estimate.
        ref_slope, ref_intercept = 1.0, offset_for_slope(earring_ms, unix_ms, 1.0)

    for f in fitted:
        if not f[4]:
            f[2] = ref_slope
            f[3] = offset_for_slope(earring_ms[f[0]:f[1]], unix_ms[f[0]:f[1]], ref_slope)
    return ref_slope, ref_intercept, [tuple(f) for f in fitted]


def _resample_earring(src_path: str, out_path: str) -> dict:
    """Recompute unix_ms/datetime for one earring file; write the resampled CSV."""
    raw        = parse_data_and_log(src_path)
    earring_ms = raw["earring_ms"]
    if len(earring_ms) < 2:
        raise ValueError(f"Too few rows in {os.path.basename(src_path)}")

    epoch_ids, resets = detect_epochs(earring_ms, C.stage1.reset_threshold_ms)
    n_epochs = int(epoch_ids.max()) + 1

    frames: list[pd.DataFrame] = []
    n_untrusted = n_segments = 0
    for e in range(n_epochs):
        mask = epoch_ids == e
        sub  = {k: v[mask] for k, v in raw.items()}

        # BLE reconnects can deliver one packet out of order within an epoch;
        # sort so downstream stages can assume ascending time.
        order = np.argsort(sub["earring_ms"], kind="stable")
        sub   = {k: v[order] for k, v in sub.items()}

        _, _, segs = _fit_epoch(sub["earring_ms"], sub["unix_ms"])
        unix_col = np.empty(len(sub["earring_ms"]), dtype=np.int64)
        for lo, hi, sl, ic, _ in segs:
            unix_col[lo:hi] = predict_unix_ms(sub["earring_ms"][lo:hi], sl, ic)

        n_segments  += len(segs)
        n_untrusted += sum(1 for *_, trusted in segs if not trusted)

        frames.append(pd.DataFrame({
            "earring_ms":  sub["earring_ms"],
            "unix_ms":     unix_col,
            "datetime":    unix_to_utc_str(unix_col),
            "ppg_ir":      sub["ppg_ir"],
            "ppg_green":   sub["ppg_green"],
            "acc_x":       sub["acc_x"],
            "acc_y":       sub["acc_y"],
            "acc_z":       sub["acc_z"],
            "temperature": sub["temperature"],
            "label":       sub["label"],
        })[_OUT_COLUMNS])

    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return dict(rows=len(df), n_epochs=n_epochs, n_resets=len(resets),
                n_segments=n_segments, n_segments_untrusted=n_untrusted)


def resample_session(out_dir: str, number: int,
                     src_suffix: str | None = None,
                     out_suffix: str | None = None,
                     tag: str = "resample") -> list[dict]:
    """Resample every earring file of one family for one participant.

    The suffix pair selects the family: the study (`_data_and_log` ->
    `_resampled`, the default) or the post-session tail (`_outside_data` ->
    `_outside_resampled`). Both carry identical columns, so the same clock fit
    applies unchanged.
    """
    src_suffix = src_suffix or C.files.data_and_log_suffix
    out_suffix = out_suffix or C.files.resampled_suffix
    stats: list[dict] = []

    for stem, side in C.files.sensor_stem_patterns:
        device   = stem.replace("_data", "")
        src_path = os.path.join(out_dir, f"P{number}_{device}{src_suffix}")
        if not os.path.exists(src_path):
            continue
        out_name = f"P{number}_{device}{out_suffix}"
        out_path = os.path.join(out_dir, out_name)
        try:
            stat = _resample_earring(src_path, out_path)
        except Exception as exc:
            C.log("stage1", tag, f"P{number}/{device} FAILED: {exc}")
            continue
        stat.update(device=device, side=side)
        stats.append(stat)
        C.log("stage1", tag,
              f"P{number}/{device} -> {out_name} ({stat['rows']:,} rows, "
              f"{stat['n_epochs']} epoch(s), {stat['n_segments']} segment(s)"
              + (f", {stat['n_segments_untrusted']} offset-only"
                 if stat["n_segments_untrusted"] else "") + ")")
    return stats
