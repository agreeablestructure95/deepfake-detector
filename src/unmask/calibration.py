"""Turn raw logits into honest probabilities and verdicts."""

from __future__ import annotations

import math

import numpy as np

# Calibrated probability of "fake" below LOW reads as likely authentic, above
# HIGH as likely manipulated; in between the detector does not commit.
LOW, HIGH = 0.35, 0.65


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def fit_temperature(logits: np.ndarray, labels: np.ndarray, steps: int = 400) -> float:
    """Temperature scaling (Guo et al., 2017) by minimising validation NLL.

    A single scalar T > 0 divides every logit. It changes confidence, not
    ranking, so AUC is unaffected while the probabilities become trustworthy.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    log_t = 0.0
    lr = 0.05
    for _ in range(steps):
        t = math.exp(log_t)
        z = logits / t
        p = 1.0 / (1.0 + np.exp(-z))
        # d(NLL)/d(log_t) = mean((p - y) * (-z))
        grad = float(np.mean((p - labels) * (-z)))
        log_t -= lr * grad
    return float(math.exp(log_t))


def probability(logit: float, temperature: float) -> float:
    return sigmoid(logit / temperature)


def verdict(p_fake: float) -> str:
    if p_fake >= HIGH:
        return "likely_manipulated"
    if p_fake <= LOW:
        return "likely_authentic"
    return "inconclusive"
