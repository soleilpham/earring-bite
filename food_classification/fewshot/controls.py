"""The controls. Each one runs the WHOLE battery through a deliberately
crippled version of the substrate, so the question is never "is this number
big" but "is it bigger than the number a method with no food information gets".

  none      the real thing.

  nuisance_rate
            the embedding is replaced by six clocks and counters measured INSIDE
            the recording -- elapsed time, its square root, the chew's index in
            its burst, the interval since the previous chew, the burst's length,
            and the chew's relative position in it. No morphology, and no way to
            tell which meal a chew belongs to either, since every recording's
            clock restarts at zero. What it scores is what chewing RHYTHM alone
            is worth, and it is the graded bar a real method has to clear.

  nuisance_id
            `nuisance_rate` plus the recording's absolute session start time and
            its ordinal position -- still zero morphology, but now able to
            identify the meal. This one is not a bar, it is a TRIPWIRE: a
            protocol on which it scores near 1.0 has been solved without a
            sensor and cannot be evidence of anything. Measured on `cross_ear`
            at k=5: nearest-prototype on these eight numbers scores **1.0000**,
            because the left and right recordings of one meal share a session
            timestamp exactly.

  permute   the SUPPORT labels are shuffled inside the episode. Removes the
            support's information while keeping its size, its class balance and
            its position in the recording, so the residual is what the method
            scores on a support set that says nothing.

Under either nuisance control, every method that reads the fold's own head or its logits is
skipped rather than fed clocks: that head was fitted to 128-d encoder embeddings
and applying it to six counters is not a control, it is a type error. What
survives -- prototypes, Mahalanobis, k-NN, a linear probe -- is exactly the set
that learns only from the support, which is the set the control exists to bound.

There is deliberately no shuffled-FOOD-label control -- see the proof in
`episodes.py` for why it is provably invariant and therefore empty.
"""
from __future__ import annotations

import numpy as np

CONTROLS = ("none", "nuisance_rate", "nuisance_id", "permute")


def apply(control: str, f, ep, rng: np.random.Generator):
    """-> (emb, src_emb, src_y, sup_y, head_or_None) for this episode."""
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
    emb, src_emb, src_y = f.emb, f.src_emb, f.src_y
    sup_y = f.y[ep.sup]
    head = f.head
    if control.startswith("nuisance"):
        from store import nuisance_features                # noqa: PLC0415
        emb = nuisance_features(f, session=(control == "nuisance_id"))
        # The source side must live in the same space for `maha`/`coral` to be
        # defined. There are no clocks for the training participants in the
        # dump, so the control's source is the held-out person's own query-side
        # cloud -- which makes those two methods TRANSDUCTIVE under this control
        # and is noted in the report rather than hidden.
        src_emb, src_y = emb[ep.qry], f.y[ep.qry]
        head = None
    elif control == "permute":
        sup_y = rng.permutation(sup_y)
    return emb, src_emb, src_y, sup_y, head


def skip(control: str, method: str) -> bool:
    if control.startswith("nuisance") and method in ("base", "bias", "temp_bias", "pseudo",
                                            "tent", "center_qry", "zscore_qry", "coral",
                                            "head_ft", "linprobe_blend",
                                            "prior_match", "sinkhorn",
                                            "proto_src", "proto_src_centered"):
        return True                      # all of these need the fold's own head or logits
    if control == "permute" and method in ("base", "center_qry", "zscore_qry",
                                           "coral", "pseudo", "tent",
                                           "prior_match", "sinkhorn",
                                           "proto_src", "proto_src_centered"):
        return True                      # label-free: a permuted support changes nothing
    return False
