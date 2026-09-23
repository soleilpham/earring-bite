"""Link B: LEFT earring -> RIGHT earring, from the PPG heartbeat.

The left earring is never struck during the tap calibration (taps.py), so it is
tied to the right only through the shared phone clock — and stage 1 showed those
two clocks differ by tens of ppm. Measuring the link directly is possible
because the pulse reaches both ears within ~1-2 ms physiologically: band-pass
both PPG traces to the cardiac band, cross-correlate, and essentially all of the
measured lag is clock error rather than physiology.

Measured per-participant offsets are consistent across all six of a
participant's foods:

    P10  -4ms    P9  -35ms   P2  +64ms   P12  -70ms     (already close)
    P8 +172ms    P7 -366ms   P11 +313ms                 (real offsets)
    P4          cardiac correlation 0.06 — unmeasurable

An uncorrected 172-366 ms offset is 8-18 samples at 50 Hz, i.e. up to ~70% of a
500 ms per-chew segment, so it matters for any model that fuses L and R.

CAVEAT: PPG is quasi-periodic, so cross-correlation is unambiguous only within
±half a cardiac period (~310-420 ms here). P7 and P11 sit near that boundary;
their sign and consistency are trustworthy, the exact magnitude is not. So the
lag is estimated per interval and reduced by the MEDIAN, and anything whose
cardiac correlation falls under `stage2.min_cardiac_corr` is left uncorrected
and flagged rather than shifted by a number nobody trusts.

WHY GREEN: green PPG has ~2x the cardiac correlation of IR here (0.66 vs 0.33)
despite IR's ~15x larger amplitude — IR is more motion- and drift-contaminated
in the cardiac band.
"""
from __future__ import annotations

import numpy as np

from ... import config as C
from ..grid import make_grid, on_grid

try:
    from scipy.signal import butter, sosfiltfilt
except ImportError:                                     # pragma: no cover
    butter = sosfiltfilt = None

_CHANNEL = "ppg_green"


def _bandpass(x: np.ndarray, lo: float, hi: float):
    """Zero-phase band-pass, or None when the segment is too short to filter."""
    x  = np.asarray(x, float)
    ok = np.isfinite(x)
    if sosfiltfilt is None or ok.sum() < C.stage2.fs * 10:
        return None
    x = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass",
                              fs=C.stage2.fs, output="sos"), x)


def xcorr_lag_ms(a: np.ndarray, b: np.ndarray, max_lag_ms: float):
    """Lag maximising corr(a, b), as a shift to ADD to b's time axis.

    SIGN: positive => b must move LATER to line up with a; negative => earlier.
    Equivalently, b arriving later than a yields a NEGATIVE lag. Verified
    numerically: shifting b 100 ms later returns -100 ms, and `b_time + lag`
    cancels a synthetic offset while `b_time - lag` doubles it.

    Parabolic interpolation gives sub-sample resolution — the 20 ms grid is
    coarse relative to the offsets being removed.
    """
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    K   = int(max_lag_ms / 1000.0 * C.stage2.fs)
    cc  = np.correlate(a, b, mode="full") / len(a)
    mid = len(cc) // 2
    seg = cc[mid - K: mid + K + 1]
    k    = int(np.argmax(seg))
    peak = float(seg[k])
    if 0 < k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = y0 - 2 * y1 + y2
        k += 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    return (k - K) * 1000.0 / C.stage2.fs, peak


def estimate_lag_ms(right: dict, left: dict, spans, min_span_s: float = 30.0):
    """LEFT->RIGHT clock offset over a list of `(start_ms, end_ms)` spans.

    Estimated once per span and reduced by the median, because a single span can
    land on a cardiac-period alias. Spans shorter than `min_span_s`, or where
    either earring covers under half the span, are skipped — off-body PPG has no
    pulse to correlate.

    Returns `(lag_ms | None, corr | None, n_spans_used)`.
    """
    lags, corrs = [], []
    for a, b in spans:
        grid = make_grid(a, b)
        if len(grid) < C.stage2.fs * min_span_s:
            continue
        gr = on_grid(grid, right["unix_ms"], right[_CHANNEL])
        gl = on_grid(grid, left["unix_ms"],  left[_CHANNEL])
        if min(np.mean(np.isfinite(gr)), np.mean(np.isfinite(gl))) < 0.5:
            continue
        fr, fl = _bandpass(gr, *C.stage2.cardiac_band), _bandpass(gl, *C.stage2.cardiac_band)
        if fr is None or fl is None:
            continue
        lag, c = xcorr_lag_ms(fr, fl, C.stage2.max_lr_lag_ms)
        if c >= C.stage2.min_cardiac_corr:
            lags.append(lag)
            corrs.append(c)
    if not lags:
        return None, None, 0
    return float(np.median(lags)), float(np.median(corrs)), len(lags)
