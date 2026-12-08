"""Stability of saliency / attribution maps.

If a small, clinically irrelevant change to an image (a little noise, a
different scanner contrast) completely changes *where* the model says it is
looking, the explanation cannot be trusted. These functions compare a
reference saliency map with one computed on a perturbed input, without
needing a ground-truth lesion mask.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr

from .corruptions import corrupt

__all__ = ["normalize_map", "rank_correlation", "topk_overlap", "ssim", "map_stability",
           "stability_under_corruption"]


def normalize_map(saliency) -> np.ndarray:
    """Absolute value, collapse channels, and min-max scale to [0, 1]."""
    s = np.abs(np.asarray(saliency, dtype=float))
    if s.ndim == 3:
        s = s.mean(axis=-1)
    lo, hi = s.min(), s.max()
    return np.zeros_like(s) if hi - lo < 1e-12 else (s - lo) / (hi - lo)


def rank_correlation(a, b) -> float:
    """Spearman correlation of pixel importance rankings (1 = identical ordering)."""
    a, b = normalize_map(a).ravel(), normalize_map(b).ravel()
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def topk_overlap(a, b, k: float = 0.1) -> float:
    """IoU of the top-``k`` fraction most important pixels in each map."""
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1].")
    a, b = normalize_map(a).ravel(), normalize_map(b).ravel()
    n = max(int(round(k * a.size)), 1)
    top_a = set(np.argpartition(-a, n - 1)[:n])
    top_b = set(np.argpartition(-b, n - 1)[:n])
    return len(top_a & top_b) / len(top_a | top_b)


def ssim(a, b, sigma: float = 1.5) -> float:
    """Structural similarity of two maps (Wang et al., 2004), Gaussian window, data range 1."""
    a, b = normalize_map(a), normalize_map(b)
    if a.shape != b.shape:
        raise ValueError("maps must have the same shape.")
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = ndimage.gaussian_filter(a, sigma), ndimage.gaussian_filter(b, sigma)
    var_a = ndimage.gaussian_filter(a * a, sigma) - mu_a ** 2
    var_b = ndimage.gaussian_filter(b * b, sigma) - mu_b ** 2
    cov = ndimage.gaussian_filter(a * b, sigma) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def map_stability(reference, perturbed, k: float = 0.1) -> dict:
    """All three agreement scores between two saliency maps."""
    return {
        "spearman": rank_correlation(reference, perturbed),
        f"top{int(round(k * 100))}_iou": topk_overlap(reference, perturbed, k),
        "ssim": ssim(reference, perturbed),
    }


def stability_under_corruption(explain: Callable[[np.ndarray], np.ndarray], image,
                               corruptions: Iterable[str] = ("gaussian_noise", "contrast", "bias_field"),
                               severities: Iterable[int] = (1, 3, 5), k: float = 0.1, seed: int = 0) -> list:
    """Run ``explain`` on the clean image and on corrupted copies; return agreement rows.

    ``explain`` is any function mapping an image to a saliency map, e.g. a
    Grad-CAM or Integrated Gradients wrapper around your model.
    """
    reference = explain(np.asarray(image, dtype=float))
    rows = []
    for name in corruptions:
        for s in severities:
            pert = explain(corrupt(image, name, s, seed))
            rows.append({"corruption": name, "severity": s, **map_stability(reference, pert, k)})
    return rows
