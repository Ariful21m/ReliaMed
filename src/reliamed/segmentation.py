"""Segmentation quality and robustness metrics.

Dice and IoU measure overlap; the 95th-percentile Hausdorff distance (HD95)
measures how far the predicted boundary strays from the true one, which
matters for surgical and radiotherapy planning even when Dice looks good.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["dice", "iou", "hd95", "segmentation_metrics", "relative_degradation"]


def _binary(mask) -> np.ndarray:
    m = np.asarray(mask)
    return m.astype(bool) if m.dtype != bool else m


def dice(pred, target) -> float:
    """Dice similarity coefficient. Two empty masks count as a perfect match (1.0)."""
    p, t = _binary(pred), _binary(target)
    if p.shape != t.shape:
        raise ValueError("pred and target must have the same shape.")
    denom = p.sum() + t.sum()
    return 1.0 if denom == 0 else float(2.0 * np.logical_and(p, t).sum() / denom)


def iou(pred, target) -> float:
    """Intersection over union (Jaccard index)."""
    p, t = _binary(pred), _binary(target)
    union = np.logical_or(p, t).sum()
    return 1.0 if union == 0 else float(np.logical_and(p, t).sum() / union)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def hd95(pred, target, spacing=None) -> float:
    """95th-percentile symmetric Hausdorff distance between mask boundaries.

    ``spacing`` gives the physical pixel/voxel size (e.g. mm) per axis.
    Returns 0 when both masks are empty and ``inf`` when exactly one is empty.
    """
    p, t = _binary(pred), _binary(target)
    if p.shape != t.shape:
        raise ValueError("pred and target must have the same shape.")
    if not p.any() and not t.any():
        return 0.0
    if not p.any() or not t.any():
        return float("inf")
    sp, st = _surface(p), _surface(t)
    dt_t = ndimage.distance_transform_edt(~st, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    distances = np.concatenate([dt_t[sp], dt_p[st]])
    return float(np.percentile(distances, 95))


def segmentation_metrics(pred, target, labels=None, spacing=None) -> dict:
    """Per-label Dice, IoU and HD95 for a multi-class label map.

    ``labels`` defaults to every non-zero label found in either map (0 = background).
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    if labels is None:
        labels = sorted((set(np.unique(pred).tolist()) | set(np.unique(target).tolist())) - {0})
    out = {}
    for lab in labels:
        p, t = pred == lab, target == lab
        out[int(lab)] = {"dice": dice(p, t), "iou": iou(p, t), "hd95": hd95(p, t, spacing)}
    return out


def relative_degradation(clean: float, corrupted: float, higher_is_better: bool = True) -> float:
    """Relative change from the clean score, positive = worse.

    Example: Dice 0.90 -> 0.72 gives 0.20 (a 20% drop).
    """
    if clean == 0:
        return float("nan")
    change = (clean - corrupted) / abs(clean)
    return float(change if higher_is_better else -change)
