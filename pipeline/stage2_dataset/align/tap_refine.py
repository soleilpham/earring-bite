"""Derive the audio<->sensor offset from the calibration taps instead of by eye.

WHY THIS EXISTS
---------------
tap_alignment.py places every chew with

    chew_unix_ms = start_ms + (tick_s + audio_offset_s) * 1000

where `audio_offset_s` was set by dragging a slider in web_app/templates/get_tap_data.html
until the traces looked lined up. `tap_annotations.json` ALSO stores
`tap_times_s` -- the audio times of the three calibration taps -- but nothing
ever used them numerically.

The taps are physical ground truth: the participant struck the right earring and
the contact mic at the same instant, so each tap is both an audio event and a
large accelerometer transient. Solving for the offset that best maps one onto
the other is strictly better than eyeballing it.

Measured on the raw data, the eyeballed offset differs from the tap-derived one
by a median of 77 ms and up to 158 ms on clean sessions. That error is CONSTANT
within a food, so every chew in that food inherits the same bias -- which
matters most for models that cut a short segment around each chew (a 77 ms bias
is ~15% of a 500 ms segment).

WHAT IT CAN AND CANNOT DO
-------------------------
The three taps span ~1.4 s at the very start of a recording, so they identify an
OFFSET but not a clock RATE. Over a 5-minute interval a typical crystal drifts
only a few ms, so offset-only is sufficient here.

`residual_ms` (the spread left after the best constant shift) is the honest
quality signal. Small = trustworthy. Large = the taps were not found reliably --
usually weak taps, e.g. P2/broccoli peaks at jerk 6.4/3.3/3.2 versus P2/beef at
23.0/20.2/18.1. Callers should fall back to the annotated offset when the
residual is large rather than trusting a bad fit.

NOTE the residual only measures whether the three taps agree WITH EACH OTHER.
A common-mode bias -- e.g. if the audio annotation marks tap onset while the
accelerometer peaks at impact -- would leave the residual at zero while shifting
the whole calibration. Detecting that needs the audio waveform, which this does
not read.
"""
from __future__ import annotations

import numpy as np

SEARCH_S      = 30.0    # +- around the predicted tap cluster
TOL_MS        = 60.0    # how close to the templated position a peak must sit
STEP_MS       = 20.0    # candidate-offset resolution (= one sample)
MIN_TAP_SNR   = 10.0    # matched tap amplitude / background jerk; below = reject

# WHY A MATCHED FILTER AND NOT "the 3 strongest peaks"
# ---------------------------------------------------
# Measured on this dataset the calibration taps are a median 544 ms apart, and the
# chew annotations have a pooled median inter-chew interval of 683 ms (IQR 597-768,
# per-participant medians 512-853). Three chews therefore look almost exactly like
# three taps, so picking the three largest transients in a window locks onto
# chewing whenever the taps are soft --
# and widening the window makes that WORSE, not better (measured: P3/chicken went
# from 391 ms to 9268 ms residual when the window grew from +-6 s to +-30 s).
#
# Instead the KNOWN spacing is used as a template: slide the whole 3-tap pattern
# and score each candidate offset by the WEAKEST of its three peaks (min, not
# sum, so one large chew cannot carry a bad match). With that constraint a +-30 s
# window is safe, and it recovered all 9 entries that the old detector missed.
#
# QUALITY SIGNAL: use MIN_TAP_SNR, not the residual. Once peaks are only accepted
# within TOL_MS of the templated position, the residual is bounded by construction
# and a small value no longer proves anything. Tap amplitude relative to the local
# background jerk does: confirmed taps score 69-286, background is ~0.07.


def refine_offset_s(unix_ms: np.ndarray, acc_x: np.ndarray, acc_y: np.ndarray,
                    acc_z: np.ndarray, start_ms: int, tap_times_s, seed_offset_s: float):
    """Tap-derived audio->sensor offset for one food.

    unix_ms / acc_*  : RIGHT-earring resampled columns (the taps are on the right
                       earring only; the left is never struck).
    start_ms         : the food's start from the clean activity log.
    tap_times_s      : tap_annotations.json -> tap_times_s (audio seconds).
    seed_offset_s    : the eyeballed audio_offset_s, used ONLY to know where to
                       search; it does not enter the result.

    Returns (offset_s, residual_ms, n_taps_used, tap_snr). offset_s is None when
    the taps could not be located, so the caller can fall back to the annotation.
    """
    taps = np.asarray(sorted(tap_times_s or []), dtype=float)
    if taps.size < 2:
        # 4-tuple like every other return path -- callers unpack four names.
        return None, None, int(taps.size), None

    base = start_ms + taps * 1000.0
    cand = np.arange(seed_offset_s * 1000.0 - SEARCH_S * 1000.0,
                     seed_offset_s * 1000.0 + SEARCH_S * 1000.0, STEP_MS)
    lo, hi = base[0] + cand[0] - 1000.0, base[-1] + cand[-1] + 1000.0
    idx = np.where((unix_ms >= lo) & (unix_ms <= hi))[0]
    if idx.size < 50:
        return None, None, 0, None

    mag = np.sqrt(np.asarray(acc_x, float) ** 2 +
                  np.asarray(acc_y, float) ** 2 +
                  np.asarray(acc_z, float) ** 2)
    t = np.asarray(unix_ms, float)[idx]
    jerk = np.abs(np.diff(mag[idx], prepend=mag[idx][0]))
    background = float(np.median(jerk))

    best_score, best_shift = -1.0, None
    for d in cand:
        weakest = np.inf
        for pos in base + d:
            w = np.abs(t - pos) <= TOL_MS
            weakest = min(weakest, float(jerk[w].max()) if w.any() else 0.0)
            if weakest <= best_score:
                break                       # cannot win; stop early
        if weakest > best_score:
            best_score, best_shift = weakest, d
    if best_shift is None:
        return None, None, 0, None

    observed, amps = [], []
    for pos in base + best_shift:
        w = np.where(np.abs(t - pos) <= TOL_MS)[0]
        if w.size:
            k = w[int(np.argmax(jerk[w]))]
            observed.append(t[k]); amps.append(float(jerk[k]))
        else:
            observed.append(pos); amps.append(0.0)
    observed = np.asarray(observed, float)

    delta = observed - base
    offset_s = float(np.mean(delta)) / 1000.0
    residual_ms = float(np.std(delta - np.mean(delta)))
    snr = float(min(amps) / max(background, 1e-9))
    return offset_s, residual_ms, int(taps.size), snr


def choose_offset_s(annotated_offset_s: float, refined_offset_s, residual_ms,
                    tap_snr=None, min_snr: float = MIN_TAP_SNR):
    """Prefer the tap-derived offset; fall back to the annotation when the taps
    were too weak to trust. Gating is on tap SNR, not the residual (see the
    module note). Returns (offset_s, source, residual_ms)."""
    if refined_offset_s is None:
        return float(annotated_offset_s), "annotated (taps not found)", residual_ms
    if tap_snr is not None and tap_snr < min_snr:
        return (float(annotated_offset_s),
                f"annotated (tap SNR {tap_snr:.1f} below {min_snr:g})", residual_ms)
    return float(refined_offset_s), "tap-derived", residual_ms
