"""Small built-in demo data so every feature can be tried without a model."""
from __future__ import annotations

from importlib import resources

import numpy as np
from PIL import Image

from ._utils import softmax

TUMOUR_CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]


def synthetic_overconfident_predictions(n: int = 2000, sharpness: float = 2.5, seed: int = 0):
    """Simulate a 4-class brain-MRI classifier that is accurate but over-confident.

    True class probabilities come from random logits; labels are drawn from
    them, so the *true* probabilities are perfectly calibrated by construction.
    The "model" reports the same logits multiplied by ``sharpness`` (> 1), the
    typical failure of networks trained with cross-entropy for many epochs.
    Returns ``(y, probs, class_names)``. Synthetic data, for demonstration only.
    """
    rng = np.random.default_rng(seed)
    k = len(TUMOUR_CLASSES)
    centre = rng.integers(0, k, n)
    logits = rng.normal(0, 1.0, (n, k))
    logits[np.arange(n), centre] += rng.gamma(2.0, 1.1, n)
    true_p = softmax(logits, axis=1)
    y = np.array([rng.choice(k, p=row) for row in true_p])
    model_p = softmax(logits * sharpness, axis=1)
    return y, model_p, TUMOUR_CLASSES


def phantom(size: int = 256) -> np.ndarray:
    """Shepp-Logan head phantom in [0, 1], a standard test image for medical imaging."""
    with resources.files("reliamed").joinpath("data/shepp_logan_phantom.png").open("rb") as f:
        img = Image.open(f).convert("L")
        if img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=float) / 255.0


def phantom_lesion_mask(size: int = 256) -> np.ndarray:
    """A circular 'lesion' mask that sits inside the phantom, for segmentation demos."""
    yy, xx = np.mgrid[:size, :size]
    cy, cx, r = 0.58 * size, 0.62 * size, 0.07 * size
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
