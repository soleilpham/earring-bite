"""Pooling and metrics, at the package's three levels.

`mean` is the only vote rule here. `data2.pool_logits` is the repo's single
implementation of all four, and `test_fewshot.py` asserts this agrees with it on
the mean rule -- reimplemented rather than imported only so the offline battery
never has to load torch.

WHICH LEVEL IS THE HEADLINE, and it is not the biggest one. A query set of
~9,000 chews sits inside 6 recordings; chews within a recording share the
participant, the food, the session and the earring. Chew and block counts are
RESOLUTION. But the recording level is not usable as the headline HERE either,
for a reason specific to few-shot: under `same_rec` the support is drawn from
the very recording being scored, so a recording-level score is at most 6 votes
on 6 recordings the learner has already been shown a piece of. The battery
therefore reports all three and reads BLOCK level (a burst -- one mouthful) as
the operating point, with the recording level printed beside it.
"""
from __future__ import annotations

import numpy as np


def pool(logits: np.ndarray, gids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (sorted unique group ids, mean logit per group)."""
    uniq = np.unique(gids)
    out = np.zeros((len(uniq), logits.shape[1]))
    for i, g in enumerate(uniq):
        out[i] = logits[gids == g].mean(axis=0)
    return uniq, out


def confusion(y: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def f1_acc(cm: np.ndarray) -> tuple[float, float]:
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))
    return f1, float(tp.sum() / max(cm.sum(), 1))


def episode_cms(logits, y, block_id, recording, n_classes: int):
    """The three confusion matrices one episode's query set contributes."""
    chew = confusion(y, logits.argmax(1), n_classes)
    ub, lb = pool(logits, block_id)
    yb = np.array([y[block_id == g][0] for g in ub])
    block = confusion(yb, lb.argmax(1), n_classes)
    rec_of_block = np.array([recording[block_id == g][0] for g in ub])
    ur, lr = pool(lb, rec_of_block)
    yr = np.array([yb[rec_of_block == g][0] for g in ur])
    rec = confusion(yr, lr.argmax(1), n_classes)
    return chew, block, rec
