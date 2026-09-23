"""Build one participant's aligned continuous record — the base of all three datasets.

Every stage-2 dataset starts the same way: read both earrings' stage-1 output,
measure and remove the LEFT->RIGHT clock offset, and place both on one shared
50 Hz grid. What differs afterwards is only the span covered and what is done
with it:

    session_data        one record per food bout, kept continuous
    eating_or_not_data  one record over the whole meal session, then windowed
    outside_data        one record over the post-session tail, then windowed

so that alignment is written once, here, and the three cannot drift apart.

Channels come back as `R_<channel>` / `L_<channel>` in float32. The left side is
all-NaN when that earring never recorded. `label` is the per-grid-point string
stage 1 wrote (a food name, a bout name, or `idle`).
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from .align.heartbeat import estimate_lag_ms
from .grid import DT_MS, make_grid, labels_on_grid, on_grid
from .io import find_device_files, read_resampled, resolve_suffix


def load_earrings(number: int, family: str, stage1_dir: str,
                  filtered: str = "auto"):
    """Read both earrings for one family -> (right, left, channels, labels, suffix).

    `right`/`left` are the column dicts from io.read_resampled; `left` is None
    when that earring has no file or fewer than 2 rows (one row cannot be placed
    on a grid at all). `channels` is intersected across the two sides so a
    filtered right and an unfiltered left cannot produce half-empty columns.
    `labels` is the RIGHT earring's label column, paired with the LEFT's so a
    stretch only the left earring recorded can still be labelled — see
    `place_on_grid`. The two devices agree wherever both recorded, since stage 1
    labels a row by its timestamp and not by which ear produced it.
    """
    suffix = resolve_suffix(family, filtered, stage1_dir, number)
    paths  = find_device_files(stage1_dir, number, suffix)
    if "R" not in paths:
        return None, None, (), None, suffix

    right, channels, labels = read_resampled(paths["R"])
    if len(right["unix_ms"]) < 2:
        return None, None, (), None, suffix

    left = None
    if "L" in paths:
        left, l_channels, l_labels = read_resampled(paths["L"])
        if len(left["unix_ms"]) < 2:
            left = None
        else:
            channels = tuple(c for c in channels if c in l_channels)
            left["label"] = l_labels
    return right, left, channels, labels, suffix


def align_lr(right, left, spans, lr_lag_override=None, min_span_s: float = 30.0):
    """Decide the LEFT->RIGHT shift to apply. -> (applied_ms, meta dict).

    Applied only when the cardiac correlation clears `stage2.min_cardiac_corr`;
    below that the measurement is not trusted and 0 is applied, flagged in meta
    rather than guessed. `lr_lag_override` skips measurement entirely.
    """
    if lr_lag_override is not None:
        return float(lr_lag_override), dict(lr_lag_applied_ms=round(float(lr_lag_override), 1),
                                            lr_lag_measured_ms=None, lr_cardiac_corr=None,
                                            lr_lag_n_spans=0, lr_lag_source="override")
    if left is None:
        return 0.0, dict(lr_lag_applied_ms=0.0, lr_lag_measured_ms=None,
                         lr_cardiac_corr=None, lr_lag_n_spans=0,
                         lr_lag_source="no left earring")

    lag, corr, n = estimate_lag_ms(right, left, spans, min_span_s)
    trusted = lag is not None and corr is not None and corr >= C.stage2.min_cardiac_corr
    applied = lag if trusted else 0.0
    return float(applied), dict(
        lr_lag_applied_ms=round(float(applied), 1),
        lr_lag_measured_ms=None if lag is None else round(lag, 1),
        lr_cardiac_corr=None if corr is None else round(corr, 3),
        lr_lag_n_spans=n,
        lr_lag_source=("heartbeat" if trusted else
                       "none (uncorrected)" if lag is None else
                       f"none (cardiac corr {corr:.2f} < {C.stage2.min_cardiac_corr})"))


def place_on_grid(grid, right, left, channels, labels, applied_ms: float,
                  dtype=np.float32):
    """Both earrings onto one grid -> (data dict, per-point label array).

    SIGN: xcorr_lag_ms(right, left) returns +lag when the LEFT trace must move
    LATER to line up with the right, so it is ADDED to the left's timestamps.
    Applying the opposite sign DOUBLES the offset instead of cancelling it —
    verified by re-measuring the residual after correction.
    """
    l_unix = None if left is None else left["unix_ms"] + applied_ms
    data: dict[str, np.ndarray] = {}
    for c in channels:
        data[f"R_{c}"] = on_grid(grid, right["unix_ms"], right[c]).astype(dtype)
        data[f"L_{c}"] = (on_grid(grid, l_unix, left[c]).astype(dtype)
                          if left is not None
                          else np.full(len(grid), np.nan, dtype))

    # The label axis pools BOTH devices. Each earring is windowed on its own
    # coverage, so a window can exist over a stretch only the left earring
    # recorded; labelling from the right earring alone would there reach for its
    # nearest sample hours away and carry the wrong interval's name.
    t_lab, v_lab = right["unix_ms"], labels
    if left is not None and "label" in left:
        t_lab = np.concatenate([t_lab, l_unix])
        v_lab = np.concatenate([v_lab, left["label"]])
        order = np.argsort(t_lab, kind="stable")
        t_lab, v_lab = t_lab[order], v_lab[order]
    grid_labels = labels_on_grid(grid, t_lab, v_lab)
    return data, grid_labels


def coverage(grid, right, left, applied_ms: float):
    """Which grid points each earring actually reached.

    `acc_z` stands in for the whole row: every channel arrives in the same BLE
    packet, so they share coverage exactly.
    """
    cov_r = np.isfinite(on_grid(grid, right["unix_ms"], right["acc_z"]))
    cov_l = (np.isfinite(on_grid(grid, left["unix_ms"] + applied_ms, left["acc_z"]))
             if left is not None else np.zeros(len(grid), bool))
    return cov_r, cov_l


__all__ = ["load_earrings", "align_lr", "place_on_grid", "coverage",
           "make_grid", "DT_MS"]
