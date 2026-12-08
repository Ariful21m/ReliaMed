"""Selective prediction: how much does error drop if the model may abstain?

In clinical triage a model can defer low-confidence cases to a radiologist.
The risk-coverage curve shows the error rate on the cases the model keeps as
it keeps fewer and fewer of them. A good confidence score makes the curve
fall quickly; AURC summarises it (lower is better).
"""
from __future__ import annotations

import numpy as np

from ._utils import check_pair

__all__ = ["risk_coverage_curve", "aurc", "excess_aurc", "accuracy_at_coverage"]


def risk_coverage_curve(y_true, probs, confidence=None) -> dict:
    """Coverage and selective risk when keeping the k most confident cases, k = 1..n."""
    y, p = check_pair(y_true, probs)
    conf = p.max(axis=1) if confidence is None else np.asarray(confidence, dtype=float)
    errors = (p.argmax(axis=1) != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(errors[order])
    k = np.arange(1, len(y) + 1)
    return {"coverage": k / len(y), "risk": cum_err / k, "threshold": conf[order]}


def aurc(y_true, probs, confidence=None) -> float:
    """Area under the risk-coverage curve (Geifman & El-Yaniv, 2017)."""
    return float(np.mean(risk_coverage_curve(y_true, probs, confidence)["risk"]))


def excess_aurc(y_true, probs, confidence=None) -> float:
    """AURC minus the best AURC achievable with the same errors (E-AURC).

    Removes the effect of the model's accuracy so that only the quality of its
    confidence ranking is measured. 0 means errors are always ranked last.
    """
    y, p = check_pair(y_true, probs)
    errors = np.sort((p.argmax(axis=1) != y).astype(float))  # all correct first = ideal ranking
    k = np.arange(1, len(y) + 1)
    optimal = float(np.mean(np.cumsum(errors) / k))
    return aurc(y, p, confidence) - optimal


def accuracy_at_coverage(y_true, probs, coverage: float = 0.8, confidence=None) -> float:
    """Accuracy on the most confident ``coverage`` fraction of cases."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1].")
    curve = risk_coverage_curve(y_true, probs, confidence)
    idx = max(int(np.ceil(coverage * len(curve["risk"]))) - 1, 0)
    return float(1.0 - curve["risk"][idx])
