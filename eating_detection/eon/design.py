"""Feature matrix construction: normalisation blocks and the context stack.

Two decisions live here, and both were measured rather than assumed.

**Within-recording z.** Each feature is kept twice: raw, and standardised by the
mean and spread of the recording it came from. The z block removes the
per-participant sensor-fit offset; the raw block keeps absolute amplitude, which
carries real information in-meal. Statistics use unlabelled signal only.

**Context stack.** A window is one epoch of a continuous stream, and eating does
not start and stop within a second. Stacking the +/-k neighbouring windows' features
turns an isolated 8 s decision into a (2k+1)+7 second view. This is the single
most important knob in the whole model: an importance audit put only 11.8% of the
tree's weight on the centre window and the other 88% on its neighbours, and
raising k from 4 to 12 moved both in-meal macro-F1 and daily-wear specificity.
Neighbours are taken WITHIN a recording in wall-clock order; edges repeat the end
window rather than wrapping into another meal.
"""
from __future__ import annotations

import numpy as np


def z_within(F: np.ndarray, key: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Per-recording standardisation. `rows` restricts the statistics to those
    rows, which is what a strictly leak-free split needs when a recording spans
    both sides of the fold boundary (leave-one-food-out); pass None to fit on the
    whole recording, which is the leave-one-subject-out convention.
    """
    Z = np.empty_like(F)
    mask = np.zeros(len(F), bool)
    if rows is not None:
        mask[rows] = True
    for g in np.unique(key):
        r = key == g
        src = (r & mask) if rows is not None else r
        if src.sum() < 2:
            src = r
        Z[r] = (F[r] - F[src].mean(0)) / (F[src].std(0) + 1e-6)
    return Z


def add_context(X: np.ndarray, key: np.ndarray, t0: np.ndarray, k: int) -> np.ndarray:
    """Returns (N, F*(2k+1)) with the centre window's own features first."""
    if k <= 0:
        return X
    out = [X] + [np.empty_like(X) for _ in range(2 * k)]
    for g in np.unique(key):
        rows = np.flatnonzero(key == g)
        rows = rows[np.argsort(t0[rows])]
        for j, off in enumerate([o for o in range(-k, k + 1) if o != 0]):
            idx = np.clip(np.arange(len(rows)) + off, 0, len(rows) - 1)
            out[j + 1][rows] = X[rows[idx]]
    return np.concatenate(out, axis=1)


def build(features, key, t0, context, mode="both", rows=None) -> np.ndarray:
    """The full design matrix: normalisation blocks, then the context stack."""
    Z = z_within(features, key, rows)
    X = np.concatenate([features, Z], axis=1) if mode == "both" else Z
    return add_context(X, key, t0, context)
