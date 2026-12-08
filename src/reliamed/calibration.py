"""Calibration metrics and post-hoc recalibration.

A classifier is *calibrated* when its confidence matches its accuracy: among
all cases predicted with 80% confidence, about 80% should be correct. Deep
networks used in medical imaging are often over-confident, which is dangerous
because clinicians cannot tell a confident mistake from a confident success.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from ._utils import as_labels, check_pair, softmax

__all__ = [
    "reliability_curve",
    "expected_calibration_error",
    "maximum_calibration_error",
    "classwise_ece",
    "brier_score",
    "negative_log_likelihood",
    "TemperatureScaler",
]


def _bin_edges(conf: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        return np.unique(edges)
    raise ValueError("strategy must be 'uniform' or 'quantile'.")


def _binned(conf: np.ndarray, correct: np.ndarray, n_bins: int, strategy: str):
    edges = _bin_edges(conf, n_bins, strategy)
    # bin b holds confidences in (edges[b], edges[b+1]]; confidence 0 goes to bin 0
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, len(edges) - 2)
    nb = len(edges) - 1
    count = np.bincount(idx, minlength=nb).astype(float)
    conf_sum = np.bincount(idx, weights=conf, minlength=nb)
    acc_sum = np.bincount(idx, weights=correct.astype(float), minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.where(count > 0, conf_sum / count, np.nan)
        mean_acc = np.where(count > 0, acc_sum / count, np.nan)
    return edges, count, mean_conf, mean_acc


def reliability_curve(y_true, probs, n_bins: int = 15, strategy: str = "uniform") -> dict:
    """Per-bin confidence and accuracy for a reliability diagram (top-label)."""
    y, p = check_pair(y_true, probs)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    edges, count, mean_conf, mean_acc = _binned(conf, correct, n_bins, strategy)
    return {
        "bin_lower": edges[:-1],
        "bin_upper": edges[1:],
        "confidence": mean_conf,
        "accuracy": mean_acc,
        "count": count,
    }


def expected_calibration_error(y_true, probs, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Top-label ECE: weighted average gap between confidence and accuracy.

    ``strategy='quantile'`` gives the adaptive (equal-mass) ECE, which is less
    sensitive to empty bins when confidences are concentrated near 1.
    """
    curve = reliability_curve(y_true, probs, n_bins, strategy)
    w = curve["count"] / curve["count"].sum()
    gap = np.abs(curve["accuracy"] - curve["confidence"])
    return float(np.nansum(w * gap))


def maximum_calibration_error(y_true, probs, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Largest confidence-accuracy gap over non-empty bins (worst-case miscalibration)."""
    curve = reliability_curve(y_true, probs, n_bins, strategy)
    gap = np.abs(curve["accuracy"] - curve["confidence"])
    return float(np.nanmax(gap))


def classwise_ece(y_true, probs, n_bins: int = 15) -> float:
    """Average over classes of the ECE of each one-vs-rest probability.

    Catches miscalibration in non-predicted classes (e.g. a rare tumour type
    whose probability is systematically under-estimated).
    """
    y, p = check_pair(y_true, probs)
    scores = []
    for k in range(p.shape[1]):
        pk = p[:, k]
        is_k = y == k
        edges, count, mean_conf, mean_acc = _binned(pk, is_k, n_bins, "uniform")
        w = count / count.sum()
        scores.append(np.nansum(w * np.abs(mean_acc - mean_conf)))
    return float(np.mean(scores))


def brier_score(y_true, probs) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot label (0 is best, 2 is worst)."""
    y, p = check_pair(y_true, probs)
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def negative_log_likelihood(y_true, probs, eps: float = 1e-12) -> float:
    """Mean negative log-probability assigned to the true class (lower is better)."""
    y, p = check_pair(y_true, probs)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))


@dataclass
class TemperatureScaler:
    """Post-hoc temperature scaling (Guo et al., 2017).

    Learns one scalar ``T > 0`` on a held-out calibration set by minimising
    NLL, then rescales logits as ``softmax(logits / T)``. T > 1 softens an
    over-confident model; accuracy is unchanged because the argmax is unchanged.
    """

    temperature: float = 1.0
    bounds: tuple = (0.05, 20.0)

    @staticmethod
    def _to_logits(scores, from_probs: bool) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        if from_probs:
            if s.ndim == 1:
                s = np.stack([1.0 - s, s], axis=1)
            return np.log(np.clip(s, 1e-12, 1.0))
        return s

    def fit(self, scores, y_true, from_probs: bool = False) -> "TemperatureScaler":
        logits = self._to_logits(scores, from_probs)
        y = as_labels(y_true, logits.shape[1])

        def nll(log_t):
            p = softmax(logits / np.exp(log_t), axis=1)
            return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))

        res = minimize_scalar(nll, bounds=tuple(np.log(self.bounds)), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform(self, scores, from_probs: bool = False) -> np.ndarray:
        logits = self._to_logits(scores, from_probs)
        return softmax(logits / self.temperature, axis=1)

    def fit_transform(self, scores, y_true, from_probs: bool = False) -> np.ndarray:
        return self.fit(scores, y_true, from_probs).transform(scores, from_probs)
