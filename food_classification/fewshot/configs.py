"""The two substrate configurations, as argv, and their fold keys.

Nothing here trains. `substrate.sh` runs these two argvs through `train2.py`
with the three dump flags on; this module exists so the offline battery can ask
"which of the npz files in `embeddings/` belong to S" and get an exact answer
rather than a guess from a filename.

The key is computed by `train2.unit_key` itself -- the same function that named
the file -- so a drift between what was run and what is read is impossible by
construction rather than by convention.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

#: The ten LOSO folds, in the order `train2` iterates them.
PARTICIPANTS = ["P10", "P11", "P12", "P2", "P3", "P4", "P5", "P7", "P8", "P9"]

_COMMON = ("--target food --features ppg_green --mode contrastive "
           "--contrastive-epochs 20 --front 2d_fusion --readout gru --bursts "
           "--seg-ms 250 --max-chews 32 --max-epochs 30").split()

#: name -> argv. `S` is the battery's substrate, `R` the stage-8 reference,
#: `C` the cheap arm the participant learning curve is drawn with.
#:
#: `C` drops contrastive pretraining and two thirds of the supervised epochs.
#: The curve exists to answer whether the score is still RISING at nine
#: participants -- a question about the shape -- and at ~50 training runs the
#: full budget would cost more than every other experiment in this package put
#: together. `curves.py` runs its n=9 point under both budgets so the offset
#: between the cheap curve and the real model is measured rather than assumed.
CONFIGS: dict[str, list[str]] = {
    "S": _COMMON + ["--burst-split", "drop_tail", "--split-min-tail", "2"],
    "R": list(_COMMON),
    "C": ("--target food --features ppg_green --mode baseline --front 2d_fusion "
          "--readout gru --bursts --seg-ms 250 --max-chews 32 --max-epochs 20 "
          "--burst-split drop_tail --split-min-tail 2").split(),
    # `M` is `S` plus the episodic fine-tune. Same everything else, same seed,
    # so `M` minus `S` on any prototype method is the meta-objective's effect
    # and nothing else.
    "M": (_COMMON + ["--burst-split", "drop_tail", "--split-min-tail", "2",
                     "--meta-epochs", "10", "--meta-episodes", "40",
                     "--meta-shot", "2", "--meta-query", "4",
                     "--meta-lr", "1e-4"]),
}

_KEYS: dict[str, dict[str, str]] = {}


def fold_keys(name: str) -> dict[str, str]:
    """participant -> unit_key, for every fold of configuration `name`."""
    if name in _KEYS:
        return _KEYS[name]
    import train2 as T                                     # noqa: PLC0415 (torch import)
    a = T.parse_args(CONFIGS[name])
    feats = sorted(a.features)
    _KEYS[name] = {p: T.unit_key(a, feats, p) for p in PARTICIPANTS}
    return _KEYS[name]
