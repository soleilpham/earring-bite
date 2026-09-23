"""Remove baseline wander and the cardiac (heartbeat) component from PPG signals.

Designed for the earring PPG data sampled at 50 Hz. The goal is to isolate the
higher-frequency content of the PPG signal (e.g. chewing-related motion) by
removing:

  1. Baseline wander: slow DC drift, typically < ~0.2 Hz.
  2. The cardiac pulsatile component: a quasi-periodic wave whose
     frequency (the heart rate) varies over time and between people.
     Default band is 0.8-3 Hz (48-180 bpm); widen it if a person's heart
     rate during eating can plausibly fall outside that range.

Both are removed with plain zero-phase Butterworth filtering:
  - a high-pass at `baseline_cutoff_hz` for baseline wander, then
  - a band-stop over `heartbeat_band_hz` for the heartbeat.

The band-stop deliberately covers the *whole* physiological heart-rate
range rather than notching a single estimated frequency: heart rate drifts
within a session and varies between people, so a narrow notch tuned to one
estimate misses that variation and leaves an audible pulse behind. A wide
band-stop has no such dependency -- it removes whatever is in that frequency
range regardless of the exact instantaneous rate. The trade-off is that
chewing-related content whose frequency happens to fall inside the same band
(mastication is roughly 1-2 Hz) is removed too; widen/narrow
`heartbeat_band_hz` or raise `order` to trade off aggressiveness vs. how much
of that overlap you're willing to accept.

All filtering is zero-phase (`sosfiltfilt`) and the signal is
reflect-padded before filtering so that boundary transients settle inside
the padded region and are discarded afterward, instead of contaminating the
returned signal.

Callers decide the unit of signal passed in -- a single window's array, or a
whole session's continuous array split into gap-free segments (which is what
`add_filter.py` does to *_resampled.txt). This module has no opinion on that,
it just filters whatever 1-D array it's given.

Example usage (what add_filter.py does per gap-free segment):

    from .ppg_filters import remove_baseline_wander, remove_heartbeat

    no_wander = remove_baseline_wander(segment, fs=50)
    no_heartbeat_and_wander = remove_heartbeat(no_wander, fs=50)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _reflect_pad_filtfilt(sos: np.ndarray, x: np.ndarray, pad_len: int) -> np.ndarray:
    """Zero-phase SOS filtering with explicit reflect padding to avoid edge artifacts.

    pad_len is clamped to len(x) - 1, the maximum np.pad(mode='reflect') allows.
    """
    n = x.size
    pad = min(pad_len, n - 1)
    if pad < 1:
        pad = n - 1
    padded = np.pad(x, pad, mode="reflect")
    filtered = sosfiltfilt(sos, padded)
    return filtered[pad:pad + n]


def remove_baseline_wander(
    ppg: np.ndarray,
    fs: float = 50.0,
    cutoff_hz: float = 0.2,
    order: int = 4,
    pad_seconds: float = 2.0,
) -> np.ndarray:
    """High-pass filter to remove slow baseline drift from a PPG signal.

    Parameters
    ----------
    ppg : 1-D array of PPG samples (any length).
    fs : sampling rate in Hz.
    cutoff_hz : high-pass cutoff. Baseline wander lives below ~0.2 Hz.
    order : Butterworth filter order (applied forward+backward, so the
        effective roll-off is doubled).
    pad_seconds : amount of reflect-padding (in seconds) added to each end
        before filtering, to keep filtfilt edge transients out of the
        returned signal. Automatically clamped for short inputs.
    """
    ppg = np.asarray(ppg, dtype=float)
    if ppg.ndim != 1:
        raise ValueError("ppg must be a 1-D array")
    if ppg.size < 3:
        raise ValueError("ppg too short to filter")

    sos = butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    pad_len = int(round(pad_seconds * fs))
    return _reflect_pad_filtfilt(sos, ppg, pad_len)


def remove_heartbeat(
    ppg: np.ndarray,
    fs: float = 50.0,
    band_hz: tuple[float, float] = (0.8, 3.0),
    order: int = 4,
    pad_seconds: float = 2.0,
) -> np.ndarray:
    """Band-stop filter to remove the cardiac pulsatile component from a PPG signal.

    Removes the entire `band_hz` range rather than notching a single
    estimated heart-rate frequency, so it's insensitive to natural
    beat-to-beat/session-to-session heart rate variation. To make removal
    more aggressive, widen `band_hz` (e.g. (0.5, 5.0) or (0.4, 6.0) to also
    catch higher heart rates and pulse harmonics) and/or raise `order` for
    a steeper roll-off at the band edges.
    """
    ppg = np.asarray(ppg, dtype=float)
    sos = butter(order, list(band_hz), btype="bandstop", fs=fs, output="sos")
    pad_len = int(round(pad_seconds * fs))
    return _reflect_pad_filtfilt(sos, ppg, pad_len)
