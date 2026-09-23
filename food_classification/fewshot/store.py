"""Loading the dumped substrate: one `Fold` per held-out participant.

WHAT IS ON DISK, and why the three files are one object

    embeddings/<key>.npz          the held-out participant, one row per CHEW:
                                  emb, y, recording, block_id, token, t0,
                                  food, device.  Written by `_save_embeddings`.
    embeddings/<key>.source.npz   the NINE training participants' chews in the
                                  same encoder space, class-stratified to 24k.
                                  Written by `_save_fewshot_source`.
    embeddings/<key>.head.npz     that fold's classifier head as plain arrays.
    tile_logits/<key>.npz         the same held-out rows' logits.

ROW ALIGNMENT IS ASSERTED, NOT ASSUMED. `_save_embeddings` and
`_save_tile_logits` both flatten `np.nonzero(valid_test)`, so row i of `emb` and
row i of `logits` are the same chew -- but that is two functions agreeing, not
one function used twice, so `Fold.load` checks the labels match element-wise and
refuses the fold if they do not. A silent misalignment here would put every
number in the battery on the wrong chew.

`head(emb)` reproduces `logits` in numpy: the head is
Dropout-Linear-GELU-Dropout-Linear and dropout is the identity at eval. That
equivalence is verified in `test_fewshot.py`, and it is what lets every
adaptation that rewrites an embedding ask what the ORIGINAL classifier now says
without loading torch.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
EMBED_DIR = os.environ.get("CG2D_EMBEDDINGS", os.path.join(_PKG, "embeddings"))
LOGIT_DIR = os.environ.get("CG2D_TILE_LOGITS", os.path.join(_PKG, "tile_logits"))


def gelu(x: np.ndarray) -> np.ndarray:
    """The exact erf GELU torch's nn.GELU uses by default (not the tanh one)."""
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


@dataclass
class Head:
    w1: np.ndarray; b1: np.ndarray; w2: np.ndarray; b2: np.ndarray

    def __call__(self, emb: np.ndarray) -> np.ndarray:
        return gelu(emb @ self.w1.T + self.b1) @ self.w2.T + self.b2


@dataclass
class Fold:
    """One held-out participant's chews, in that fold's encoder space."""

    participant: str
    key: str
    emb: np.ndarray            # (N, D) float32, one row per chew
    logits: np.ndarray         # (N, C) the base model's own per-chew logits
    y: np.ndarray              # (N,) food 0..5
    recording: np.ndarray      # (N,) 0..119, the session (participant x food x ear)
    block_id: np.ndarray       # (N,) the burst
    token: np.ndarray          # (N,) index of the chew within its block
    t0: np.ndarray             # (N,) chew time in ms from the RECORDING's start
    device: np.ndarray         # (N,) 'L' | 'R'
    head: Head
    src_emb: np.ndarray        # (M, D) the nine training participants
    src_y: np.ndarray          # (M,)

    @property
    def n(self) -> int:
        return len(self.y)

    def rec_ids(self, ear: str | None = None) -> np.ndarray:
        m = np.ones(self.n, bool) if ear is None else (self.device == ear)
        return np.unique(self.recording[m])

    @staticmethod
    def load(key: str, participant: str) -> "Fold":
        z = np.load(os.path.join(EMBED_DIR, f"{key}.npz"), allow_pickle=True)
        lg = np.load(os.path.join(LOGIT_DIR, f"{key}.npz"), allow_pickle=True)
        y, ylg = z["y"].astype(np.int64), lg["y_true"].astype(np.int64)
        if len(y) != len(ylg) or not np.array_equal(y, ylg):
            raise RuntimeError(
                f"{participant}: embedding rows and logit rows disagree "
                f"({len(y)} vs {len(ylg)} chews). The two dumps flatten the same "
                f"valid mask, so this means one of them was written by a "
                f"different run -- delete both and re-run the fold.")
        if not np.array_equal(z["block_id"].astype(np.int64), lg["block_ids"].astype(np.int64)):
            raise RuntimeError(f"{participant}: embedding and logit block ids disagree")
        h = np.load(os.path.join(EMBED_DIR, f"{key}.head.npz"))
        src = np.load(os.path.join(EMBED_DIR, f"{key}.source.npz"), allow_pickle=True)
        return Fold(participant=participant, key=key,
                    emb=z["emb"].astype(np.float64), logits=lg["logits"].astype(np.float64),
                    y=y, recording=z["recording"].astype(np.int64),
                    block_id=z["block_id"].astype(np.int64), token=z["token"].astype(np.int64),
                    t0=z["t0"].astype(np.float64), device=z["device"].astype(str),
                    head=Head(h["head1_w"].astype(np.float64), h["head1_b"].astype(np.float64),
                              h["head4_w"].astype(np.float64), h["head4_b"].astype(np.float64)),
                    src_emb=src["emb"].astype(np.float64), src_y=src["y"].astype(np.int64))


def load_config(name: str) -> dict[str, Fold]:
    """Every available fold of configuration `name`, keyed by participant."""
    from configs import fold_keys                          # noqa: PLC0415
    out = {}
    for p, k in fold_keys(name).items():
        if os.path.exists(os.path.join(EMBED_DIR, f"{k}.npz")):
            out[p] = Fold.load(k, p)
    return out


def nuisance_features(f: Fold, session: bool = True) -> np.ndarray:
    """A per-chew feature vector with ZERO morphology, for the control arm.

    TWO KINDS OF NUISANCE, and conflating them would have made this control much
    weaker than it looks:

    `rate` (always present) -- six clocks and counters INSIDE the recording:
        elapsed time and its square root, the chew's index in its burst, the
        interval since the previous chew, the burst's length, and the chew's
        relative position in it. These cannot encode texture, but they are not
        information-free either: chewing RATE and burst structure genuinely
        differ by food, so this half is the direct analogue of the package's
        timing-only control and what it scores is a rhythm-only score.

        It cannot identify a recording. `t0` is measured from each recording's
        OWN start, so all twelve recordings span 0..~360 s and elapsed time says
        nothing about which meal a chew belongs to. An earlier draft of this
        docstring claimed the opposite; the claim was wrong.

    `session` (default on) -- two features that CAN identify the recording: its
        absolute start time within the session, and its ordinal position. Food
        order was not randomised, so session position is the confound this
        project has been fighting since 2026-07-25, where two timing features
        alone beat a 242-feature sensor model. Adding them turns this from a
        rhythm control into a genuine identity control, and it is what makes the
        control bite on `cross_ear`: the L and R recordings of one meal sit at
        the SAME session position, so a support chew from the left ear and a
        query chew from the right are matched by that number alone, with no
        sensor involved at all.

    Whatever this control scores is the part of a few-shot gain that needed no
    morphology.
    """
    dt = np.zeros(f.n)
    for b in np.unique(f.block_id):
        m = np.where(f.block_id == b)[0]
        o = m[np.argsort(f.t0[m])]
        d = np.diff(f.t0[o], prepend=f.t0[o[0]])
        dt[o] = d
    blen = np.zeros(f.n)
    for b in np.unique(f.block_id):
        m = f.block_id == b
        blen[m] = m.sum()
    t = f.t0 / 1000.0
    cols = [t, np.sqrt(np.maximum(t, 0)), f.token.astype(float),
            dt / 1000.0, blen, f.token / np.maximum(blen, 1)]
    if session:
        ts, ordinal = _session_position(f)
        cols += [ts, ordinal]
    return np.column_stack(cols)


_TSTART = None


def _session_position(f: Fold):
    """(seconds since this participant's first recording, ordinal 0..n) per chew.

    `f.recording` is the index into `fp.session.Blocks`, so the session clock is
    a lookup rather than anything reconstructed -- the same `t_start` the
    package's own timing control is built from.
    """
    global _TSTART
    if _TSTART is None:
        from fp import session                              # noqa: PLC0415
        _TSTART = np.asarray(session.Blocks().t_start, float)
    ts = _TSTART[f.recording]
    uniq = np.sort(np.unique(ts))
    rank = {v: i for i, v in enumerate(uniq)}
    return (ts - uniq.min()) / 1000.0, np.array([rank[v] for v in ts], float)
