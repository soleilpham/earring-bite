"""Standalone copy of the two-stage fitted-PPG decomposition originally
written in food_classification/src/texture_features.py (remove_dominant_cosine
+ smooth_residual_envelope), duplicated here so this package
doesn't need to import across into the (32GB, data-heavy, not fully
committed) food_classification/ tree just to reuse two pure numpy/scipy
functions. Logic is unchanged (the original module is no longer in the repo; its
design-history docstring explained why PCHIP-through-extrema beat a second cosine
fit and a Savitzky-Golay smooth).

residual1 = raw signal minus a fitted slow-wave cosine (dominant frequency
in the 0.05-0.5 Hz band).
residual2 = residual1 minus a PCHIP spline through residual1's own
prominence-filtered peaks/troughs -- "flat lines with fine noise" when the
signal is undisturbed, bursty when something (e.g. chewing) perturbs it.
"""
from __future__ import annotations

import numpy as np


def remove_dominant_cosine(x, fs=50.0, band=(0.05, 0.5)):
    arr = np.asarray(x, dtype=float)
    n = arr.size
    if n < 20:
        return arr, np.nan

    centered = arr - arr.mean()
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_mag = np.abs(np.fft.rfft(centered))
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(band_mask):
        return arr, np.nan
    band_idx = np.where(band_mask)[0]
    f0 = float(freqs[band_idx[np.argmax(fft_mag[band_idx])]])
    if f0 <= 0:
        return arr, np.nan

    t = np.arange(n, dtype=float) / fs
    basis = np.column_stack([np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t), np.ones(n)])
    coeffs, *_ = np.linalg.lstsq(basis, arr, rcond=None)
    residual = arr - basis @ coeffs
    return residual, f0


def smooth_residual_envelope(residual1, fs=50.0, min_distance_s=0.15, prominence_frac=0.3):
    from scipy.interpolate import PchipInterpolator
    from scipy.signal import find_peaks

    arr = np.asarray(residual1, dtype=float)
    n = arr.size
    if n < 10:
        return arr.copy(), np.zeros_like(arr)

    std = arr.std()
    if std == 0:
        return arr.copy(), np.zeros_like(arr)

    min_distance = max(1, int(round(min_distance_s * fs)))
    prominence = prominence_frac * std
    peak_idx, _ = find_peaks(arr, distance=min_distance, prominence=prominence)
    trough_idx, _ = find_peaks(-arr, distance=min_distance, prominence=prominence)
    anchor_idx = np.unique(np.concatenate([[0], peak_idx, trough_idx, [n - 1]]))
    if len(anchor_idx) < 4:
        return arr.copy(), np.zeros_like(arr)

    spline = PchipInterpolator(anchor_idx, arr[anchor_idx])
    smoothed = spline(np.arange(n))
    residual2 = arr - smoothed
    return smoothed, residual2


def compute_residual2(x, fs=50.0):
    """Convenience: raw array -> residual2 in one call. Returns a
    zero-mean-ish fallback (raw minus its own mean) if the dominant-cosine
    search fails (e.g. too short / flat window) rather than raising."""
    residual1, f0 = remove_dominant_cosine(x, fs=fs)
    if np.isnan(f0):
        arr = np.asarray(x, dtype=float)
        return arr - arr.mean() if arr.size else arr
    _smoothed, residual2 = smooth_residual_envelope(residual1, fs=fs)
    return residual2
