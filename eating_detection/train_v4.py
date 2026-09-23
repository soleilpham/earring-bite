"""v2's late fusion, plus v3's bilateral block: per-ear rows that also see the asymmetry.

v3 tested the bilateral features and lost 0.0017 to v2 -- but it changed two
things at once. It added the bilateral block AND replaced late fusion with early
fusion: v2 makes one row per (window, earring), doubling the training rows and
averaging two independent predictions, while v3 averages the two ears' FEATURES
before the estimator sees them. This project has found repeatedly that the only
ensemble that pays here is the two earrings, because they are genuinely
decorrelated; collapsing them into one row throws that away.

So this keeps v2's structure -- one row per (window, earring), predictions
averaged per window -- and attaches the bilateral columns to BOTH of a window's
rows. A window with one earring carries zeros there and `has_both` = 0, so the
same model still serves it.

Only the two helpers `train_v5.py` imports (`bilateral_lookup`, `attach`) are kept.
"""
from __future__ import annotations


import numpy as np


def bilateral_lookup(path):
    """(participant, t0) -> the window's bilateral columns, from the v3 cache."""
    with np.load(path, allow_pickle=False) as d:
        names = [str(n) for n in d["feature_names"]]
        cols = [i for i, n in enumerate(names) if n.startswith("bil_")] + \
               [names.index("has_both")]
        F = d["features"][:, cols].astype(np.float32)
        key = {(p, int(t)): i for i, (p, t) in
               enumerate(zip(d["participant"].astype(str), d["t0_ms"]))}
    return F, key, [names[i] for i in cols]


def attach(part, t0, F, bil, key):
    idx = np.array([key.get((p, int(t)), -1) for p, t in zip(part, t0)])
    add = np.zeros((len(part), bil.shape[1]), np.float32)
    ok = idx >= 0
    add[ok] = bil[idx[ok]]
    return np.concatenate([F, add], axis=1)
