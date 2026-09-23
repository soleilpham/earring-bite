"""Food spans for leave-one-food-out, reconstructed from the windowed dataset.

The windowed product carries no bout intervals, so spans are rebuilt from the
per-window `food_label`: contiguous runs of one food are a bout, and the idle run
between two bouts is cut at its midpoint. Used by `train_v5_lofo.py`.
"""
from __future__ import annotations


import numpy as np


def spans_from_labels(part, t0, food, window_s):
    """{participant: [(food, t_start_ms, t_end_ms)]} from per-window food labels,
    cutting each idle gap at its midpoint."""
    out = {}
    for p in sorted(set(part.tolist()), key=lambda x: int(str(x)[1:])):
        m = np.flatnonzero(part == p)
        m = m[np.argsort(t0[m])]
        seq, ts = food[m], t0[m]
        bouts, i = [], 0
        while i < len(seq):
            if seq[i] == "idle":
                i += 1
                continue
            j = i
            while j + 1 < len(seq) and seq[j + 1] == seq[i]:
                j += 1
            bouts.append((seq[i], float(ts[i]), float(ts[j] + window_s * 1000)))
            i = j + 1
        a, b = float(ts[0]), float(ts[-1] + window_s * 1000)
        spans = []
        for k, (f, s, e) in enumerate(bouts):
            lo = a if k == 0 else (bouts[k - 1][2] + s) / 2
            hi = b if k == len(bouts) - 1 else (e + bouts[k + 1][1]) / 2
            spans.append((f, lo, hi))
        out[p] = spans
    return out
