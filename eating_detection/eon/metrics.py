"""One scoring path, so every table in this package is computed the same way.

Why macro-F1 is the headline: the meal dataset is 60.8% eating, so accuracy is
inflated by the prior; macro-F1 weights both classes equally and balanced
accuracy sits beside it as a check.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def metrics(y_true, y_pred, y_proba=None) -> dict:
    out = {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro":          float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix":  confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n":                 int(len(y_true)),
        "n_eating":          int(np.sum(y_true)),
    }
    if y_proba is not None:
        for name, fn in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)):
            try:
                out[name] = float(fn(y_true, y_proba))
            except ValueError:
                out[name] = None
    return out
