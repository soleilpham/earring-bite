"""The shared 50 Hz analysis grid both earrings are placed on.

Stage 1 hands over real samples at their real times, with real gaps where BLE
dropped. Stage 2 needs the two earrings on ONE axis to compare them, which means
a regular grid.

NO INTERPOLATION HAPPENS HERE, in either stage. `on_grid` assigns each grid
point the value of the NEAREST REAL SAMPLE, and only if that sample lies within
`stage2.sample_tol_ms` of the grid point; otherwise the point is NaN. Every
number that reaches a model is therefore a number the device actually measured,
never a blend of two measurements taken either side of a dropout.

Why the tolerance is one sampling period (20 ms) rather than something larger:
the earrings sample at a nominal 50 Hz but their oscillators run +-140 ppm off,
so the phase between a sample train and the fixed grid slides continuously and a
grid point's nearest sample sits anywhere in +-10 ms of it. One period admits
that phase slide and nothing else -- a single dropped BLE packet is 16 samples,
320 ms, which leaves the middle of the hole far outside any sample's reach and
correctly reports it as missing.
"""
from __future__ import annotations

import numpy as np

from .. import config as C

DT_MS = 1000.0 / C.stage2.fs


def make_grid(start_ms: float, end_ms: float) -> np.ndarray:
    """The uniform 50 Hz grid covering [start_ms, end_ms)."""
    return np.arange(start_ms, end_ms, DT_MS)


def _nearest(grid: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index of nearest sample in `t`, its distance) for every grid point."""
    if len(t) == 0:
        return np.zeros(len(grid), np.int64), np.full(len(grid), np.inf)
    if len(t) == 1:
        return np.zeros(len(grid), np.int64), np.abs(t[0] - grid)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    take_left = np.abs(t[j - 1] - grid) <= np.abs(t[j] - grid)
    k = np.where(take_left, j - 1, j)
    return k, np.abs(t[k] - grid)


def on_grid(grid: np.ndarray, t: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Nearest real sample of (t, v) at each grid point; NaN if none is close.

    "Close" is `stage2.sample_tol_ms`. No value is ever computed from two
    samples -- see the module docstring.
    """
    k, near = _nearest(grid, t)
    if len(t) == 0:
        return np.full(len(grid), np.nan)
    return np.where(near <= C.stage2.sample_tol_ms,
                    np.asarray(v, dtype=float)[k], np.nan)


def labels_on_grid(grid: np.ndarray, t: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Nearest-sample string label for each grid point.

    Nearest rather than interpolated: a label is a name, not a quantity. Grid
    points past either end of the real data take the nearest end's label, which
    cannot happen in practice because every grid here is built from the data's
    own span.
    """
    k, _ = _nearest(grid, t)
    return labels[k]
