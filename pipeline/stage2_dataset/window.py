"""Step: slice one aligned continuous record into fixed windows.

Window *i* covers grid points `[i*step, i*step + win)`, where the grid is the
uniform 50 Hz axis record.py built. Step is 1 s (50 points) and the window is
one of `stage2.window_sizes_s` — 3, 4, 5, 8, 12 or 16 s. ONE SIZE PER RUN: at
step 1 s a 16 s window stores every sample sixteen times over, so building all
six at once multiplies the dataset by 48x for no new information.

Because the grid is uniform, every window has exactly `win_s * 50` points and
the whole set is one `(n_windows, win_len)` array per channel — no ragged rows.
The cost of a uniform grid is NaN wherever stage 1 had a real gap, and under
`stage2.require_full_coverage` (the default) A WINDOW HOLDING ANY SUCH POINT IS
DROPPED: what survives is only windows every one of whose grid points carries a
real, measured sample. The caller passes the coverage indicator of whichever
earring the window set belongs to, so the two earrings are windowed
independently and one device's dropout never discards the other's good data.
Each window still carries `data_count`, which under this policy equals `win_len`
for every kept window and is retained so an incomplete-window build stays
readable by the same code.

Dropping rather than keeping-and-counting is deliberate. A partially covered
window is not a window with less information in it, it is a window whose missing
points are NaN, and every downstream consumer must then either impute them (the
interpolation this pipeline refuses to do) or learn from the imputation. Gaps
here are BLE dropouts of 16 samples or more, not stray points.
"""
from __future__ import annotations

import numpy as np

from .. import config as C

STEP_LEN = C.stage2.step_s * C.stage2.fs


def window_length(window_s: int) -> int:
    return int(window_s * C.stage2.fs)


def window_starts(n_points: int, win_len: int, step_len: int = STEP_LEN) -> np.ndarray:
    """Start index of every whole window that fits inside `n_points`."""
    if n_points < win_len:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, n_points - win_len + 1, step_len, dtype=np.int64)


def slice_windows(x: np.ndarray, starts: np.ndarray, win_len: int) -> np.ndarray:
    """`(len(starts), win_len)` view-then-copy of `x` at the given starts.

    `sliding_window_view` builds a stride trick over the whole array with no
    copy; indexing it with `starts` materialises exactly the windows kept, so a
    dropped window is never allocated.
    """
    if starts.size == 0:
        return np.empty((0, win_len), dtype=x.dtype)
    view = np.lib.stride_tricks.sliding_window_view(x, win_len)
    return np.ascontiguousarray(view[starts])


def count_in_windows(flags: np.ndarray, starts: np.ndarray, win_len: int) -> np.ndarray:
    """How many True values each window contains, via a prefix sum.

    The obvious version — slice every window out and sum along the row — costs
    `n_windows * win_len` and materialises a temporary the size of the whole
    windowed dataset just to produce one integer per window. A prefix sum is
    O(n) in the grid instead, which matters when the grid is a 20-hour tail.
    """
    cs = np.concatenate(([0], np.cumsum(flags, dtype=np.int64)))
    return cs[starts + win_len] - cs[starts]


def modal_label(labels: np.ndarray, starts: np.ndarray, win_len: int) -> np.ndarray:
    """The most frequent per-point label in each window.

    Labels are mapped to small integer codes and counted with `count_in_windows`
    per code, so the cost is `n_labels` prefix sums over the grid rather than a
    slice of every window. There are only a handful of distinct labels.
    """
    if starts.size == 0:
        return np.zeros(0, dtype=object)
    names, codes = np.unique(labels, return_inverse=True)
    counts = np.empty((len(starts), len(names)), dtype=np.int64)
    for k in range(len(names)):
        counts[:, k] = count_in_windows(codes == k, starts, win_len)
    return names[counts.argmax(axis=1)]


def build_windows(grid: np.ndarray, data: dict, labels: np.ndarray,
                  cov: np.ndarray, window_s: int, step_len: int = STEP_LEN):
    """Slice a continuous record into windows, keeping only complete ones.

    Returns `(windows, time_ms, label, data_count, starts)` where `windows` maps
    each channel name in `data` to an `(n_windows, win_len)` float32 array,
    `time_ms` is each window's first grid point, and `data_count` is how many of
    its points `cov` marks as really covered.

    `cov` is the coverage indicator of whichever earring this window set belongs
    to (the AND of both for the fusion set). Under
    `stage2.require_full_coverage` a window survives only if EVERY one of its
    grid points is covered; with the policy off, the old rule applies and only
    windows nothing reached at all are dropped.
    """
    win_len = window_length(window_s)
    starts  = window_starts(len(grid), win_len, step_len)
    if starts.size == 0:
        return {}, np.zeros(0), np.zeros(0, dtype=object), np.zeros(0, np.int32), starts

    counts = count_in_windows(cov, starts, win_len)
    keep   = (counts == win_len) if C.stage2.require_full_coverage else (counts > 0)
    starts, counts = starts[keep], counts[keep]

    windows = {name: slice_windows(arr, starts, win_len) for name, arr in data.items()}
    return (windows,
            grid[starts],
            modal_label(labels, starts, win_len),
            counts.astype(np.int32),
            starts)
