"""Support/query construction -- the part of this study that decides what any
number means.

THE CONSTRAINT THAT SHAPES EVERYTHING. Each participant ate each food exactly
once, so a participant's chews of food F all come from ONE recording per ear.
There is no second beef session to enrol on. Every labelled chew a few-shot
learner could be given for food F therefore comes from the same meal as the
chews it is asked to classify, and a learner that recognises the MEAL scores
exactly as well as one that recognises the FOOD. That is not a flaw in the
protocol; it is a property of the dataset, and the only honest response is to
build the protocols so the two mechanisms can be told apart, and to run the
controls in `controls.py` that separate them.

THE THREE PROTOCOLS, weakest to strongest

  same_rec        support = the first k chews of a recording
                  query   = chews of THE SAME recording, >= `gap` later.
                  This is "the user labels their first few bites". It is the
                  protocol with the most leakage: support and query share the
                  meal, the earring, the placement, the session clock and the
                  sensor's baseline drift. It is included because it is what
                  the phrase "first few chews" describes, and because its gap
                  sweep measures how fast the advantage decays -- a food
                  signature should not decay with elapsed time, a nuisance
                  signature should.

  cross_ear       support = the first k chews of the LEFT ear's recording
                  query   = the RIGHT ear's recording of the same food.
                  Two physically separate devices, two placements, two
                  independent signal chains, one meal. Removes device and
                  placement identity; leaves meal identity.

  whole           NO SUPPORT AT ALL. The query is every chew the held-out
                  participant produced, and only the label-free methods can
                  run. This is the one protocol on this dataset that cannot be
                  gamed by matching a support chew to its own recording, so it
                  is where a real generalisation gain has to show up. Its `base`
                  row reproduces the fold's ordinary LOSO score exactly, which
                  is the check that the whole offline path is wired correctly.

  cross_ear_late  cross_ear, and the query further restricted to chews at
                  least `gap` after the support ended. Both directions of
                  separation at once. This is the strongest protocol the
                  dataset can express, and it is still an UPPER BOUND on true
                  personalisation, which would need a second session.

WHY THERE IS NO "SHUFFLED FOOD LABELS" CONTROL: it is provably empty. Within
one ear a participant has exactly one recording per food, so the map
recording -> food is a BIJECTION, and permuting the food names permutes the
recordings identically. Any method that reads only (support embeddings, support
labels) -- every prototype, probe, k-NN and head fine-tune here -- has its score
left exactly invariant by that permutation, because its prototypes are permuted
along with the labels. The control cannot discriminate, and running it would
produce a table of identical numbers dressed up as evidence. What that argument
establishes is worth more than the control would have been: INSIDE A
PARTICIPANT, CLASSIFYING THE FOOD AND IDENTIFYING THE RECORDING ARE THE SAME
TASK, and "food" is only a name for a recording. Food labels carry information
beyond the partition only across participants -- which is what `base` uses and
what the `nuisance` control in `controls.py` is calibrated against.

`pick`: "first" takes the earliest k chews, which is the claim under test.
"random" takes k at random from the whole recording and is the ablation that
asks whether it is the FIRSTNESS that matters or merely having k labels. If
random matches first, "the first few chews" is not a finding about chewing a
new food, it is a finding about having a few labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROTOCOLS = ("whole", "same_rec", "cross_ear", "cross_ear_late")
OTHER_EAR = {"L": "R", "R": "L"}


@dataclass
class Episode:
    participant: str
    protocol: str
    k: int
    gap_s: float
    pick: str
    sup_ear: str
    qry_ear: str
    sup: np.ndarray = field(repr=False)
    qry: np.ndarray = field(repr=False)

    @property
    def tag(self) -> str:
        return f"{self.participant}/{self.protocol}/k{self.k}/g{self.gap_s:g}/{self.pick}/{self.sup_ear}"


def _support_for(f, ear: str, k: int, pick: str, rng) -> dict[int, np.ndarray]:
    """food -> the k support row indices drawn from that food's `ear` recording."""
    out: dict[int, np.ndarray] = {}
    for r in f.rec_ids(ear):
        m = np.where(f.recording == r)[0]
        if len(m) < k + 1:
            continue
        order = m[np.argsort(f.t0[m])]
        take = order[:k] if pick == "first" else rng.choice(m, size=k, replace=False)
        out[int(f.y[m[0]])] = np.sort(take)
    return out


def build(f, protocol: str, k: int, gap_s: float = 0.0, pick: str = "first",
          seed: int = 0, min_query_per_class: int = 5) -> list[Episode]:
    """Every episode this fold can express for one (protocol, k, gap, pick).

    Two per participant -- one per supporting ear -- so that both ears take a
    turn as the enrolment device and neither one's placement dominates. An
    episode is DROPPED, not padded, when any of the six classes cannot supply
    `k` support chews or `min_query_per_class` query chews: a 5-class episode
    scored as if it were 6-class would quietly inflate macro-F1.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    if protocol == "cross_ear" and gap_s:
        raise ValueError("cross_ear ignores gap by construction; use cross_ear_late")
    if protocol == "whole":
        return [Episode(f.participant, protocol, 0, 0.0, "none", "-", "-",
                        sup=np.zeros(0, np.int64), qry=np.arange(f.n))]
    rng = np.random.default_rng(seed)
    eps: list[Episode] = []
    for sup_ear in ("L", "R"):
        qry_ear = sup_ear if protocol == "same_rec" else OTHER_EAR[sup_ear]
        sup_by_food = _support_for(f, sup_ear, k, pick, rng)
        if len(sup_by_food) < 6:
            continue
        # When the support is drawn at random rather than from the front, "the
        # support ended" has no meaning as a single instant; the gap is then
        # measured from the LAST support chew, which is the conservative read.
        sup_end = {c: f.t0[idx].max() for c, idx in sup_by_food.items()}
        sup = np.concatenate([sup_by_food[c] for c in sorted(sup_by_food)])
        qry_parts = []
        for r in f.rec_ids(qry_ear):
            m = np.where(f.recording == r)[0]
            c = int(f.y[m[0]])
            if c not in sup_end:
                continue
            keep = ~np.isin(m, sup)
            if protocol in ("same_rec", "cross_ear_late"):
                keep &= f.t0[m] >= sup_end[c] + gap_s * 1000.0
            if keep.sum() < min_query_per_class:
                qry_parts = []
                break
            qry_parts.append(m[keep])
        if not qry_parts or len(qry_parts) < 6:
            continue
        eps.append(Episode(f.participant, protocol, k, gap_s, pick, sup_ear, qry_ear,
                           sup=sup, qry=np.sort(np.concatenate(qry_parts))))
    return eps
