"""One model that reads either earring, or both.

The three window builds are nested by admission standard: a window enters the
both-ear build only if BOTH earrings recorded it completely, and enters the
single-ear build if that earring did. Dispatching between a two-ear model and two
one-ear models would be three models and would train each on a fraction of the
data, so this does something simpler and stronger.

The model is EAR-AGNOSTIC. Features are computed per earring and the ear identity
is stripped from their names, so `R_ppg_ir__std` and `L_ppg_ir__std` become the
same column `ppg_ir__std`. One training row is then one (window, earring) pair: a
both-ear window contributes two rows, a single-ear window contributes one. The
estimator never sees which side it is looking at, which is the point -- chewing
is the same event on either side of the jaw, so an ear-specific model would be
learning the mounting, not the behaviour.

At prediction time a window is scored once per earring it actually has, and the
probabilities are averaged. Nothing is imputed: a missing earring contributes no
row, not a filled-in one. Consequences:

  coverage   every window with at least one good earring gets a decision --
             173,665 daily-wear windows against the both-ear build's 125,255
  data       both-ear windows double the training rows, and the two sides act as
             a natural augmentation against per-device idiosyncrasy
  averaging  where both earrings exist, two views are averaged, which is the one
             ensemble in this project whose members are genuinely decorrelated:
             different hardware, different placement, same event

Daily wear is EVALUATION ONLY. No daily-wear window enters training, validation,
or any normalisation statistic, and each is scored by the fold model that never
saw that participant.

Only the helpers `train_v5.py` / `train_v5_lofo.py` import are kept (`strip_ear`,
`load_cache`, `align`, `combine`).
"""
from __future__ import annotations

import re

import numpy as np


EAR = re.compile(r"\b([RL])_")


def strip_ear(name):
    """`R_ppg_ir__std` -> `ppg_ir__std`; `coh_R_acc_x_R_ppg_ir__mean` -> `coh_acc_x_ppg_ir__mean`."""
    return EAR.sub("", name.replace("R_", "", 0)) if False else re.sub(r"(?:^|(?<=_))([RL])_", "", name)


def load_cache(path):
    with np.load(path, allow_pickle=False) as d:
        c = {k: d[k] for k in d.files}
    c["names"] = [strip_ear(str(n)) for n in c["feature_names"]]
    # defence in depth: a cache built before the builder clipped its output can
    # still hold inf from a float64 spectral moment cast to float32
    c["features"] = np.clip(np.nan_to_num(c["features"].astype(np.float64), nan=0.0,
                                          posinf=1e6, neginf=-1e6),
                            -1e6, 1e6).astype(np.float32)
    return c


def align(a, b):
    """Column order shared by the two ears, by ear-agnostic name."""
    ia = {n: i for i, n in enumerate(a["names"])}
    common = [n for n in b["names"] if n in ia]
    return ([ia[n] for n in common],
            [i for i, n in enumerate(b["names"]) if n in ia], common)


def combine(part, t0, p, keep):
    """Average the per-ear probabilities of each window; returns one row per window."""
    key = np.array([f"{a}|{int(b)}" for a, b in zip(part[keep], t0[keep])])
    order = np.argsort(key, kind="stable")
    k, pp = key[order], p[keep][order]
    uniq, start = np.unique(k, return_index=True)
    sums = np.add.reduceat(pp, start)
    counts = np.diff(np.append(start, len(pp)))
    return uniq, sums / counts, counts
