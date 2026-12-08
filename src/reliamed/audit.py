"""One-call reliability audit of a classifier's predictions."""
from __future__ import annotations

import numpy as np

from ._utils import check_pair
from .calibration import (TemperatureScaler, brier_score, classwise_ece, expected_calibration_error,
                          maximum_calibration_error, negative_log_likelihood)
from .conformal import SplitConformalClassifier, average_set_size, empirical_coverage
from .selective import accuracy_at_coverage, aurc, excess_aurc

__all__ = ["audit_predictions", "METRIC_INFO"]

METRIC_INFO = {
    "accuracy": ("Accuracy", "higher", "Share of cases whose top prediction is correct."),
    "ece": ("ECE (15 bins)", "lower", "Average gap between confidence and accuracy. Below 0.05 is usually acceptable."),
    "adaptive_ece": ("Adaptive ECE", "lower", "ECE with equal-count bins; robust when most confidences are near 1."),
    "mce": ("MCE", "lower", "Worst confidence-accuracy gap in any bin."),
    "classwise_ece": ("Class-wise ECE", "lower", "Calibration of every class probability, not just the top one."),
    "brier": ("Brier score", "lower", "Squared error of the probability vector (0 best, 2 worst)."),
    "nll": ("Negative log-likelihood", "lower", "Penalises confident mistakes heavily."),
    "aurc": ("AURC", "lower", "Average error when the model may abstain on uncertain cases."),
    "eaurc": ("E-AURC", "lower", "AURC above the ideal ranking; 0 means errors always have the lowest confidence."),
    "acc_at_80": ("Accuracy @ 80% coverage", "higher", "Accuracy if the 20% least-confident cases go to a clinician."),
}


def _metrics(y, p) -> dict:
    return {
        "accuracy": float(np.mean(p.argmax(axis=1) == y)),
        "ece": expected_calibration_error(y, p),
        "adaptive_ece": expected_calibration_error(y, p, strategy="quantile"),
        "mce": maximum_calibration_error(y, p),
        "classwise_ece": classwise_ece(y, p),
        "brier": brier_score(y, p),
        "nll": negative_log_likelihood(y, p),
        "aurc": aurc(y, p),
        "eaurc": excess_aurc(y, p),
        "acc_at_80": accuracy_at_coverage(y, p, 0.8),
    }


def audit_predictions(y_true, probs, alpha: float = 0.1, conformal_method: str = "lac",
                      seed: int = 0, class_names=None) -> dict:
    """Compute reliability metrics, then test two fixes on a held-out half.

    The data are split 50/50 at random (stratified by label) into a
    *calibration* half, used to fit temperature scaling and conformal
    prediction, and an *evaluation* half, on which before/after metrics are
    reported. Nothing is fitted on the cases used for evaluation.
    """
    y, p = check_pair(y_true, probs)
    n, k = p.shape
    names = list(class_names) if class_names is not None else [f"class_{i}" for i in range(k)]

    rng = np.random.default_rng(seed)
    cal_idx, eval_idx = [], []
    for c in range(k):
        idx = rng.permutation(np.flatnonzero(y == c))
        half = len(idx) // 2
        cal_idx.extend(idx[:half])
        eval_idx.extend(idx[half:])
    cal_idx, eval_idx = np.array(cal_idx, dtype=int), np.array(eval_idx, dtype=int)

    result = {
        "n_samples": int(n),
        "n_classes": int(k),
        "class_names": names,
        "class_counts": np.bincount(y, minlength=k).tolist(),
        "overall": _metrics(y, p),
        "alpha": alpha,
    }

    if len(cal_idx) >= 20 and len(eval_idx) >= 20:
        ts = TemperatureScaler().fit(p[cal_idx], y[cal_idx], from_probs=True)
        p_ts = ts.transform(p[eval_idx], from_probs=True)
        result["temperature"] = ts.temperature
        result["eval_before"] = _metrics(y[eval_idx], p[eval_idx])
        result["eval_after"] = _metrics(y[eval_idx], p_ts)
        result["probs_eval"] = p[eval_idx]
        result["probs_eval_scaled"] = p_ts
        result["y_eval"] = y[eval_idx]

        # conformal sets are built on the temperature-scaled probabilities
        cp = SplitConformalClassifier(alpha=alpha, method=conformal_method)
        cp.fit(ts.transform(p[cal_idx], from_probs=True), y[cal_idx])
        sets = cp.predict_sets(p_ts)
        sizes = sets.sum(axis=1)
        result["conformal"] = {
            "method": conformal_method,
            "target_coverage": 1 - alpha,
            "coverage": empirical_coverage(sets, y[eval_idx]),
            "avg_set_size": average_set_size(sets),
            "singleton_rate": float(np.mean(sizes == 1)),
            "set_size_counts": np.bincount(sizes, minlength=k + 1)[1:].tolist(),
            "per_class_coverage": [
                float(np.mean(sets[y[eval_idx] == c, c])) if np.any(y[eval_idx] == c) else float("nan")
                for c in range(k)
            ],
        }
    result["y"] = y
    result["probs"] = p
    return result
