"""Shared input validation helpers."""
from __future__ import annotations

import numpy as np


def as_probabilities(probs) -> np.ndarray:
    """Return an (n, k) probability matrix.

    Accepts an (n,) vector of positive-class probabilities (binary task) or an
    (n, k) matrix whose rows sum to 1.
    """
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Binary probabilities must lie in [0, 1].")
        p = np.stack([1.0 - p, p], axis=1)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("probs must have shape (n,) or (n, k) with k >= 2.")
    if np.any(p < -1e-9):
        raise ValueError("Probabilities must be non-negative.")
    sums = p.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-3):
        raise ValueError("Each row of probs must sum to 1 (got min %.4f, max %.4f). "
                         "Apply softmax to logits first." % (sums.min(), sums.max()))
    return p


def as_labels(y_true, n_classes: int | None = None) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1:
        raise ValueError("y_true must be a 1-D array of integer class labels.")
    if not np.issubdtype(y.dtype, np.integer):
        if np.all(np.mod(y.astype(float), 1) == 0):
            y = y.astype(int)
        else:
            raise ValueError("y_true must contain integer class indices.")
    if n_classes is not None and (y.min() < 0 or y.max() >= n_classes):
        raise ValueError(f"Labels must be in [0, {n_classes - 1}].")
    return y


def check_pair(y_true, probs):
    p = as_probabilities(probs)
    y = as_labels(y_true, p.shape[1])
    if len(y) != len(p):
        raise ValueError(f"y_true has {len(y)} samples but probs has {len(p)}.")
    if len(y) == 0:
        raise ValueError("Empty input.")
    return y, p


def softmax(logits, axis: int = -1) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
