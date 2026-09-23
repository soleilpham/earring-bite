"""Derived per-timestep (not summary-scalar) signal channels for the 28-07
raw-waveform CNN sweep: acc -> {position, velocity, acceleration, jerk} per
axis + magnitude, and ppg_ir/ppg_green -> {residual1, residual2} + magnitude.

Integration convention matches feature_pipeline.py's existing velocity_stats
(mean-remove input, cumsum/fs, mean-remove output) so these raw-waveform
channels are consistent with the tabular scalar features already in use.
Double integration (position) compounds the same per-window drift removal
one level deeper -- still just a per-window mean-center, not a highpass, so
position channels are the noisiest/most drift-prone by construction; that's
an expected property of the signal, not a bug, and left as-is so the CNN
sees the same kind of "position" a real double integration would produce.
"""
from __future__ import annotations

import numpy as np


def velocity(acc_axis: np.ndarray, fs: float = 50.0) -> np.ndarray:
    arr = np.asarray(acc_axis, dtype=np.float64)
    if arr.size < 2:
        return np.zeros_like(arr)
    centered = arr - arr.mean()
    vel = np.cumsum(centered) / fs
    return vel - vel.mean()


def position(acc_axis: np.ndarray, fs: float = 50.0) -> np.ndarray:
    vel = velocity(acc_axis, fs=fs)
    if vel.size < 2:
        return np.zeros_like(vel)
    pos = np.cumsum(vel) / fs
    return pos - pos.mean()


def jerk(acc_axis: np.ndarray, fs: float = 50.0) -> np.ndarray:
    arr = np.asarray(acc_axis, dtype=np.float64)
    if arr.size < 2:
        return np.zeros_like(arr)
    return np.gradient(arr) * fs


def magnitude3(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sqrt(np.asarray(x, dtype=np.float64) ** 2 +
                    np.asarray(y, dtype=np.float64) ** 2 +
                    np.asarray(z, dtype=np.float64) ** 2)


def magnitude2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.asarray(a, dtype=np.float64) ** 2 + np.asarray(b, dtype=np.float64) ** 2)


# Canonical channel list for the big extended cache (build_raw_kinematic_cache.py).
# Order matters -- this is the single source of truth for channel index lookup.
KINEMATIC_AXES = ["acc", "vel", "pos", "jerk"]
ACC_AXIS_NAMES = ["x", "y", "z"]

ALL_CHANNELS = (
    [f"{k}_{a}" for k in KINEMATIC_AXES for a in ACC_AXIS_NAMES]  # acc_x..jerk_z (12)
    + [f"{k}_mag" for k in KINEMATIC_AXES]  # acc_mag, vel_mag, pos_mag, jerk_mag (4)
    + ["res1_ir", "res2_ir", "res1_green", "res2_green", "res1_mag", "res2_mag"]  # ppg (6)
)  # 22 channels total
