"""The estimator: one ExtraTrees factory shared by every training script.

An ExtraTrees over hand-written window statistics. That is not a fallback -- it
is the outcome of a 149-configuration neural architecture search across two
datasets (every fusion scheme, stream grouping, backbone, sequence-labelling
variant and nine self-supervised pretraining objectives), none of which matched
it. With ten participants, a model that must learn its representation from raw
signal has fewer subjects to generalise across than it has degrees of freedom,
and it overfits the people rather than the behaviour.
"""
from __future__ import annotations


from sklearn.ensemble import ExtraTreesClassifier


def make(cfg: dict) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=cfg["n_estimators"], min_samples_leaf=cfg["min_samples_leaf"],
        max_features=cfg["max_features"], n_jobs=-1, random_state=cfg["seed"])
