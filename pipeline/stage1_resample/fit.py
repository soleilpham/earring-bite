"""Derive wall-clock unix_ms/datetime from the earring's monotonic clock.

MainActivity.java timestamps each BLE packet with both the earring's own
uptime clock (embedded_timestamp_ms) and System.currentTimeMillis() at
receive time (phone_timestamp_ms) — see MainActivity.java writeDataToCSV().
phone_timestamp_ms carries BLE/queueing jitter, so we fit a straight line
through all (earring_ms, unix_ms) pairs and use the fit's prediction instead
of the raw noisy phone timestamp.

WHAT THE TWO COLUMNS ACTUALLY CONTAIN (measured on P10/L, 1.58M raw rows):
a BLE packet holds 16 samples, and BOTH columns are back-filled at a nominal
20 ms inside it. 98.9% of earring_ms steps are exactly 20, and every deviation
sits at a packet boundary — binned by position mod 16, phase 15 carries 17.3%
non-20 steps and phases 0-14 carry exactly 0.0000. So the earring's clock is
really read once per 320 ms; the 15 samples between are drawn on a grid.

That grid is not a problem for the fit: the device's true cadence is
20.0044 ms/sample (49.989 Hz), so assuming 20.000 ms inside a packet is off by
~0.07 ms by the packet's far end, and it re-anchors every 320 ms so nothing
accumulates. What it does mean is that real sub-packet sampling jitter is
unobservable in this data, and that the fit's effective sample count is 16x
smaller than its row count — the slope is unbiased either way (fitting anchors
only reproduces it to 0.000 ppm), but any precision claim off it is not.

The two clocks are genuinely independent, so the slope is a real measurement
and not an artefact: (unix_ms - earring_ms) drifts +112 ms/hour on this file,
a +31 ppm oscillator difference, and per-device slopes differ (P10 L +32 ppm
vs R +2 ppm). A back-filled or derived timestamp could produce neither.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit_unix_ms(earring_ms: np.ndarray, unix_ms: np.ndarray) -> tuple[float, float]:
    """Least-squares fit unix_ms ≈ slope * earring_ms + intercept."""
    slope, intercept = np.polyfit(earring_ms.astype(np.float64),
                                   unix_ms.astype(np.float64), 1)
    return float(slope), float(intercept)


def predict_unix_ms(earring_ms: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Apply the fit to a batch of earring_ms values, rounded to whole ms."""
    return np.round(slope * earring_ms.astype(np.float64) + intercept).astype(np.int64)


def unix_to_utc_str(unix_ms_arr: np.ndarray) -> np.ndarray:
    """Format unix ms as UTC 'YYYY-MM-DD HH:MM:SS.mmm' strings."""
    dti  = pd.to_datetime(unix_ms_arr, unit="ms")   # timezone-naive UTC
    base = dti.strftime("%Y-%m-%d %H:%M:%S")
    ms   = pd.Series(unix_ms_arr % 1000).astype(str).str.zfill(3)
    return (base + "." + ms.values).values


# ── Segmented, guarded fitting ───────────────────────────────────────────────
# Everything above fits one line through one array. The three functions below
# decide WHICH samples share a line, and refuse to trust a line that cannot be
# identified from them. Both matter as soon as a file spans more than a tidy
# on-body session:
#
#   * A forward gap in earring_ms is real lost time (this pipeline never
#     interpolates). Across a multi-hour BLE dropout the phone clock's offset
#     drifts — measured on P10, from +15 ms in the first hour to -105 ms in the
#     eighth — so one line through both sides biases everything in between.
#
#   * A short burst of packets flushed after a dropout spans too little time to
#     identify a RATE. Least squares over such a burst returned slopes of
#     0.000926, 7.57 and -175.99 on this dataset (P8, P12) where the true value
#     is ~1.0; applied, those put their samples hours away from where they
#     belong. 550k rows of the post-session data were affected before this
#     guard existed. No food-bout row ever was, so the six-food dataset is
#     unchanged by it.
#
# A rejected segment keeps the device's reference slope (the longest accepted
# segment's, else 1.0) and gets only its OFFSET fitted, via the median — which
# is identifiable from a single sample and is not dragged by the arrival-time
# outliers that a flush produces.

import numpy as _np


def segment_bounds(earring_ms, gap_ms: int) -> list[tuple[int, int]]:
    """Contiguous [start, end) index ranges, split at forward gaps > gap_ms.

    Assumes earring_ms is sorted ascending (resample.py sorts each epoch before
    calling this).
    """
    n = len(earring_ms)
    if n == 0:
        return []
    cuts = _np.where(_np.diff(_np.asarray(earring_ms, _np.float64)) > gap_ms)[0]
    bounds, start = [], 0
    for c in cuts:
        bounds.append((start, int(c) + 1))
        start = int(c) + 1
    bounds.append((start, n))
    return bounds


def fit_segment(earring_ms, unix_ms, *, min_span_ms: float, min_samples: int,
                max_slope_dev: float) -> tuple[float, float, bool]:
    """Fit one segment; return (slope, intercept, slope_is_trusted).

    The slope is believed only when the segment is long enough to identify one
    AND the answer lands near 1.0 (both clocks measure real seconds). Otherwise
    (0.0, 0.0, False) is returned and the caller supplies a reference slope.
    """
    e = _np.asarray(earring_ms, _np.float64)
    u = _np.asarray(unix_ms,    _np.float64)
    if len(e) < max(2, min_samples) or (e[-1] - e[0]) < min_span_ms:
        return 0.0, 0.0, False
    slope, intercept = fit_unix_ms(e, u)
    if not _np.isfinite(slope) or abs(slope - 1.0) > max_slope_dev:
        return 0.0, 0.0, False
    return slope, intercept, True


def offset_for_slope(earring_ms, unix_ms, slope: float) -> float:
    """Intercept for a fixed slope, as the MEDIAN residual.

    Median, not mean: a dropout ends with the earring flushing its buffer, so a
    handful of samples carry an arrival timestamp far later than their true
    time (up to 406 s out on P8). A least-squares intercept follows those
    outliers; the median ignores them.
    """
    e = _np.asarray(earring_ms, _np.float64)
    u = _np.asarray(unix_ms,    _np.float64)
    if e.size == 0:
        return 0.0
    return float(_np.median(u - slope * e))
