"""Cross-validation splits, and the guards that make each one leak-free.

Two questions, two splits, and they are not interchangeable:

**Leave-one-subject-out** — hold out one participant entirely. This is the
deployment estimate: a shipped model meets new people. Nothing of the held-out
person is in training, validation, or any normalisation statistic, so the only
guard needed is the participant mask itself.

**Leave-one-food-out** — hold out one food across all participants, cutting the
recording midway through the idle gap between consecutive bouts. Every
participant appears on both sides by construction, so this measures transfer to
an unseen texture, NOT to an unseen person, and its scores are not comparable to
LOSO's. Three leakage paths open here that LOSO does not have:

1. windows are 8 s long stepping 1 s, so two windows either side of a boundary
   share samples;
2. a +/-k context row reads raw signal over [t-k, t+k+8], so a row near a boundary
   is assembled partly from the other fold;
3. the within-recording z block is fitted over a recording that spans every food.

(1) and (2) are closed together by `food_folds`, which keeps a window only when
its ENTIRE data span falls inside one food span. (3) is closed by passing the
fold's training rows to `design.build(..., rows=...)`.
"""
from __future__ import annotations

import numpy as np

from . import signals as D


def participants(part: np.ndarray) -> list[str]:
    return sorted(set(part.tolist()), key=lambda p: int(str(p)[1:]))


def loso_folds(part: np.ndarray, usable: np.ndarray):
    """Yields (held-out participant, train rows, test rows)."""
    for p in participants(part):
        yield (p,
               np.flatnonzero(usable & (part != p)),
               np.flatnonzero(usable & (part == p)))


def assign_food(part, t0, spans, context, window_s=None):
    """Label each window with its food, or "" if its data span straddles a
    boundary. A row at t reads [t-context, t+context+window]; requiring that whole
    interval to sit in one span is what closes the overlap and context paths at
    once."""
    w = D.WINDOW_S if window_s is None else window_s
    lo = t0 - context * 1000.0
    hi = t0 + (context + w) * 1000.0
    out = np.full(len(t0), "", dtype=object)
    for p, sp in spans.items():
        m = np.flatnonzero(part == p)
        for food, a, b in sp:
            inside = (lo[m] >= a) & (hi[m] <= b)
            out[m[inside]] = food
    return out


def food_folds(part, t0, spans, usable, context):
    """Yields (food, train rows, test rows) with boundary-straddling rows dropped
    from BOTH sides."""
    food = assign_food(part, t0, spans, context)
    ok = usable & (food != "")
    for f in sorted({x for sp in spans.values() for x, _, _ in sp}):
        yield f, np.flatnonzero(ok & (food != f)), np.flatnonzero(ok & (food == f))
