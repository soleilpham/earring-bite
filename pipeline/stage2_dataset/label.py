"""Step: turn each window's chews into an eating label.

The rule is unchanged from the original `label_eating/classifier.py`:

    no chews at all                                  -> 0  not eating
    chews land in >= stage2.eating_coverage_frac of  -> 1  eating
      the window's 1-second bins (spread through it)
    chews present but concentrated in fewer bins     -> 2  partial eating

A window is "eating" when chewing runs through it, not merely when a chew
appears in it — a single burst at one end is a chew that happened, not a meal in
progress. Because windows step by 1 s, consecutive windows differ by dropping
their first second and gaining a new last one, and a chew arriving in that newly
gained second is what moves a window from 0 to 2, or 2 to 1.

THE OUTSIDE FAMILY CANNOT USE THIS RULE. It has no audio and therefore no chew
ticks, so every window would score 0 and the hand-marked bouts would vanish.
`from_log` labels those windows from the activity log instead: a window whose
modal label is a bout name is eating, `idle` is not. There is no partial class
there — the log records that a meal was happening, not how continuously.
"""
from __future__ import annotations

import numpy as np

from .. import config as C


def from_chews(chew_ms: np.ndarray, chew_ptr: np.ndarray,
               window_ms: float) -> np.ndarray:
    """Per-window 0/1/2 from the chew offsets attached by chew.py."""
    n = len(chew_ptr) - 1
    out = np.full(n, C.stage2.label_not_eating, dtype=np.int8)
    seg_ms = C.stage2.eating_seg_s * 1000.0
    n_bins = max(1, round(window_ms / seg_ms))
    for i in range(n):
        lo, hi = chew_ptr[i], chew_ptr[i + 1]
        if hi <= lo:
            continue
        bins = np.minimum((chew_ms[lo:hi] // seg_ms).astype(np.int64), n_bins - 1)
        coverage = np.unique(bins).size / n_bins
        out[i] = (C.stage2.label_eating if coverage >= C.stage2.eating_coverage_frac
                  else C.stage2.label_partial_eating)
    return out


def from_log(window_labels: np.ndarray) -> np.ndarray:
    """Per-window 0/1 from the modal activity-log label: a name eats, idle does not."""
    return np.where(np.asarray(window_labels, dtype=str) == C.IDLE_LABEL,
                    C.stage2.label_not_eating,
                    C.stage2.label_eating).astype(np.int8)
