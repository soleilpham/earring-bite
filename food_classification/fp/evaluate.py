"""Metrics and fold aggregation."""
from __future__ import annotations

import numpy as np


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)

    per_class_f1, per_class_recall = [], []
    for c in range(n_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        denom = 2 * tp + fp + fn
        per_class_f1.append(2 * tp / denom if denom else 0.0)
        support = int(cm[c, :].sum())
        per_class_recall.append(tp / support if support else 0.0)

    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "balanced_accuracy": float(np.mean(per_class_recall)),
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_f1": [float(v) for v in per_class_f1],
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def majority_baseline(y_train: np.ndarray, y_test: np.ndarray, n_classes: int) -> dict:
    """Always-predict-the-training-plurality-class reference."""
    if len(y_train) == 0:
        return classification_metrics(y_test, np.zeros_like(y_test), n_classes)
    majority = int(np.bincount(y_train, minlength=n_classes).argmax())
    return classification_metrics(y_test, np.full_like(y_test, majority), n_classes)
