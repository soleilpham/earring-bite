"""Per-channel periodicity and shape statistics used by features_v2.per_channel.

* **Periodicity.** Chewing is a ~1-2 Hz rhythm. The original set has band powers,
  which say how much energy sits near that rate, but nothing that says whether
  the signal is actually PERIODIC there. The autocorrelation peak in a 0.3-2.0 s
  lag window, its lag (the chew period), and its sharpness are the three
  features that distinguish rhythmic chewing from any other burst of motion in
  the same band.
* **Shape.** Skewness, kurtosis, Hjorth mobility and complexity, and spectral
  entropy describe whether the window is a rhythm, a single lunge, or noise —
  distinctions that variance and range cannot make.

Every feature is a function of one window and nothing else; nothing is fitted.
"""
from __future__ import annotations


import numpy as np

from . import signals as D

MIN_LAG_S, MAX_LAG_S = 0.3, 2.0          # 0.5-3.3 Hz — the plausible chew-rate range


def autocorr_features(x: np.ndarray, fs: int = D.FS) -> list[np.ndarray]:
    """Why: the periodicity block. A rhythmic chew produces a tall, sharp
    autocorrelation peak at its period; a single head movement with the same band
    power produces none.
    Uses: MIN_LAG_S, MAX_LAG_S, FS.
    Returns: [peak height, peak lag in seconds, peak prominence, mean |acf| in band].
    """
    n = x.shape[-1]
    xc = x - x.mean(axis=-1, keepdims=True)
    f  = np.fft.rfft(xc, n=2 * n, axis=-1)
    acf = np.fft.irfft(f * np.conj(f), axis=-1)[..., :n]
    acf = acf / (acf[..., :1] + 1e-9)

    lo, hi = int(MIN_LAG_S * fs), int(MAX_LAG_S * fs)
    band = acf[..., lo:hi]
    k    = band.argmax(axis=-1)
    peak = np.take_along_axis(band, k[..., None], axis=-1)[..., 0]
    return [peak, (k + lo) / fs, peak - band.mean(axis=-1), np.abs(band).mean(axis=-1)]


def hjorth(x: np.ndarray) -> list[np.ndarray]:
    """Why: mobility and complexity summarise the signal's dominant frequency and
    how far it is from a pure sinusoid, in two numbers and without an FFT — a
    classic and cheap descriptor of physiological rhythm.
    Uses: nothing.
    Returns: [mobility, complexity].
    """
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0 = x.var(axis=-1) + 1e-12
    v1 = d1.var(axis=-1) + 1e-12
    v2 = d2.var(axis=-1) + 1e-12
    mob = np.sqrt(v1 / v0)
    return [mob, np.sqrt(v2 / v1) / mob]
