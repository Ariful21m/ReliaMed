"""Split conformal prediction for classification.

Instead of one label, the model returns a *set* of plausible labels that is
guaranteed to contain the true label with probability at least ``1 - alpha``
(for exchangeable data). In practice: "this scan is glioma or meningioma, and
we are 95% sure the answer is in this set". Larger sets flag harder cases.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._utils import as_probabilities, check_pair

__all__ = ["SplitConformalClassifier", "empirical_coverage", "average_set_size"]


def _aps_scores(p: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Adaptive Prediction Sets score: total mass of classes ranked at or above the label."""
    order = np.argsort(-p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    rank = np.argmax(order == labels[:, None], axis=1)
    return cum[np.arange(len(p)), rank]


@dataclass
class SplitConformalClassifier:
    """Wraps any probabilistic classifier's outputs.

    Parameters
    ----------
    alpha : float
        Target miscoverage, e.g. 0.1 for 90% coverage.
    method : {"lac", "aps"}
        ``lac`` (least ambiguous set-valued classifier) gives the smallest sets
        on average; ``aps`` adapts set size to case difficulty.
    """

    alpha: float = 0.1
    method: str = "lac"
    qhat: float = field(default=np.nan, init=False)

    def fit(self, cal_probs, cal_labels) -> "SplitConformalClassifier":
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1).")
        y, p = check_pair(cal_labels, cal_probs)
        n = len(y)
        if self.method == "lac":
            scores = 1.0 - p[np.arange(n), y]
        elif self.method == "aps":
            scores = _aps_scores(p, y)
        else:
            raise ValueError("method must be 'lac' or 'aps'.")
        level = np.ceil((n + 1) * (1 - self.alpha)) / n
        if level > 1:
            raise ValueError(f"Need at least {int(np.ceil(1 / self.alpha)) - 1} calibration "
                             "samples for this alpha.")
        self.qhat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, probs) -> np.ndarray:
        """Boolean matrix (n, k): True where the class is in the prediction set."""
        if np.isnan(self.qhat):
            raise RuntimeError("Call fit() on a calibration set first.")
        p = as_probabilities(probs)
        if self.method == "lac":
            sets = p >= 1.0 - self.qhat
        else:
            order = np.argsort(-p, axis=1, kind="stable")
            sorted_p = np.take_along_axis(p, order, axis=1)
            cum = np.cumsum(sorted_p, axis=1)
            # a class is kept when its APS score (inclusive cumulative mass) is <= qhat
            keep_sorted = cum <= self.qhat + 1e-12
            sets = np.zeros_like(p, dtype=bool)
            np.put_along_axis(sets, order, keep_sorted, axis=1)
        # never return an empty set: fall back to the top class
        empty = ~sets.any(axis=1)
        sets[empty, p[empty].argmax(axis=1)] = True
        return sets


def empirical_coverage(sets: np.ndarray, y_true) -> float:
    """Fraction of cases whose true label is inside the prediction set."""
    y = np.asarray(y_true, dtype=int)
    return float(np.mean(sets[np.arange(len(y)), y]))


def average_set_size(sets: np.ndarray) -> float:
    return float(np.mean(sets.sum(axis=1)))
