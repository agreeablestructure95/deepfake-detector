"""Detection metrics used throughout the deepfake literature."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def equal_error_rate(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def summarize(labels, scores, threshold: float = 0.5) -> dict:
    """labels: 1 = fake. scores: probability of fake."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    real, fake = labels == 0, labels == 1
    out = {
        "n": int(labels.size),
        "n_fake": int(fake.sum()),
        "accuracy": float((preds == labels).mean()),
        "real_accuracy": float((preds[real] == 0).mean()) if real.any() else None,
        "fake_accuracy": float((preds[fake] == 1).mean()) if fake.any() else None,
    }
    if real.any() and fake.any():
        out.update(
            auc=float(roc_auc_score(labels, scores)),
            ap=float(average_precision_score(labels, scores)),
            eer=equal_error_rate(labels, scores),
        )
    return out
