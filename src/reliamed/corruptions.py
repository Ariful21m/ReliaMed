"""Realistic image corruptions for medical-imaging robustness testing.

Each corruption takes an image with values in [0, 1] (2-D grayscale or
H x W x C) and a severity from 1 (mild) to 5 (severe), and returns a new image
in [0, 1]. Results are reproducible through ``seed``.

Besides generic corruptions (noise, blur, contrast, JPEG), the module models
acquisition artefacts that matter in clinical scanners:

* ``rician_noise``      magnitude-MRI noise at low signal-to-noise ratio
* ``speckle_noise``     multiplicative noise typical of ultrasound
* ``bias_field``        smooth MRI intensity inhomogeneity (coil sensitivity)
* ``ghosting``          MRI ghosting from periodic k-space errors (e.g. breathing)
* ``spike``             MRI spike / herringbone artefact from a corrupted k-space point
* ``low_resolution``    thick slices or low-field acquisitions
"""
from __future__ import annotations

from typing import Callable

import io

import numpy as np
from PIL import Image
from scipy import ndimage

__all__ = ["CORRUPTIONS", "corrupt", "corrupt_all", "list_corruptions"]

SEVERITIES = (1, 2, 3, 4, 5)


def _check(image) -> np.ndarray:
    x = np.asarray(image, dtype=float)
    if x.ndim not in (2, 3):
        raise ValueError("image must be 2-D (H, W) or 3-D (H, W, C).")
    if x.max() > 1.0 + 1e-6 or x.min() < -1e-6:
        raise ValueError("image values must be in [0, 1]; divide uint8 images by 255.")
    return x


def _level(values, severity: int):
    if severity not in SEVERITIES:
        raise ValueError("severity must be an integer from 1 to 5.")
    return values[severity - 1]


def _spatial(fn, x: np.ndarray) -> np.ndarray:
    """Apply a 2-D operation to every channel."""
    if x.ndim == 2:
        return fn(x)
    return np.stack([fn(x[..., c]) for c in range(x.shape[-1])], axis=-1)


# ---------------------------------------------------------------- noise
def gaussian_noise(x, severity=3, rng=None):
    sigma = _level([0.02, 0.04, 0.06, 0.09, 0.12], severity)
    return x + rng.normal(0.0, sigma, x.shape)


def rician_noise(x, severity=3, rng=None):
    sigma = _level([0.02, 0.04, 0.06, 0.09, 0.12], severity)
    real = x + rng.normal(0.0, sigma, x.shape)
    imag = rng.normal(0.0, sigma, x.shape)
    return np.sqrt(real ** 2 + imag ** 2)


def speckle_noise(x, severity=3, rng=None):
    sigma = _level([0.08, 0.15, 0.25, 0.35, 0.5], severity)
    return x * (1.0 + rng.normal(0.0, sigma, x.shape))


# ---------------------------------------------------------------- blur
def gaussian_blur(x, severity=3, rng=None):
    sigma = _level([0.6, 1.0, 1.5, 2.2, 3.0], severity)
    return _spatial(lambda c: ndimage.gaussian_filter(c, sigma), x)


def motion_blur(x, severity=3, rng=None):
    length = _level([3, 5, 7, 11, 15], severity)
    angle = rng.uniform(0, np.pi)
    kernel = np.zeros((length, length))
    c = (length - 1) / 2
    for t in np.linspace(-c, c, 4 * length):
        i = int(round(c + t * np.sin(angle)))
        j = int(round(c + t * np.cos(angle)))
        kernel[i, j] = 1.0
    kernel /= kernel.sum()
    return _spatial(lambda ch: ndimage.convolve(ch, kernel, mode="reflect"), x)


# ---------------------------------------------------------------- intensity
def contrast(x, severity=3, rng=None):
    c = _level([0.75, 0.6, 0.45, 0.3, 0.2], severity)
    mean = x.mean(axis=(0, 1), keepdims=True)
    return (x - mean) * c + mean


def gamma(x, severity=3, rng=None):
    g = _level([1.25, 1.5, 1.8, 2.2, 2.8], severity)
    if rng.uniform() < 0.5:
        g = 1.0 / g  # brighten or darken with equal chance
    return np.clip(x, 0, 1) ** g


def bias_field(x, severity=3, rng=None):
    """Multiply by a smooth random field built from low-order polynomials."""
    strength = _level([0.15, 0.25, 0.35, 0.5, 0.65], severity)
    h, w = x.shape[:2]
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    field = np.zeros((h, w))
    for i in range(4):
        for j in range(4 - i):
            field += rng.uniform(-1, 1) * (xx ** i) * (yy ** j)
    field -= field.mean()
    field /= np.abs(field).max() + 1e-12
    gain = np.exp(strength * field)
    return x * (gain[..., None] if x.ndim == 3 else gain)


# ---------------------------------------------------------------- compression / resolution
def jpeg_compression(x, severity=3, rng=None):
    quality = _level([60, 40, 25, 15, 8], severity)

    def one(ch):
        img = Image.fromarray(np.uint8(np.clip(ch, 0, 1) * 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return np.asarray(Image.open(buf), dtype=float) / 255.0

    if x.ndim == 3 and x.shape[-1] == 3:
        img = Image.fromarray(np.uint8(np.clip(x, 0, 1) * 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return np.asarray(Image.open(buf), dtype=float) / 255.0
    return _spatial(one, x)


def low_resolution(x, severity=3, rng=None):
    factor = _level([1.5, 2.0, 3.0, 4.0, 6.0], severity)
    h, w = x.shape[:2]
    small = (max(int(w / factor), 1), max(int(h / factor), 1))

    def one(ch):
        img = Image.fromarray(np.float32(ch))  # float32 -> mode "F"
        return np.asarray(img.resize(small, Image.BILINEAR).resize((w, h), Image.BILINEAR), dtype=float)

    return _spatial(one, x)


# ---------------------------------------------------------------- MRI k-space artefacts
def ghosting(x, severity=3, rng=None):
    """Scale every n-th phase-encoding line of k-space (TorchIO-style ghosting)."""
    intensity = _level([0.2, 0.35, 0.5, 0.65, 0.8], severity)
    n_ghosts = int(rng.integers(2, 6))
    axis = int(rng.integers(0, 2))

    def one(ch):
        k = np.fft.fftshift(np.fft.fft2(ch))
        lines = np.zeros(k.shape[axis], dtype=bool)
        lines[::n_ghosts] = True
        centre = k.shape[axis] // 2
        lines[max(centre - 2, 0): centre + 3] = False  # keep low frequencies intact
        scale = np.where(lines, 1.0 - intensity, 1.0)
        k = k * (scale[:, None] if axis == 0 else scale[None, :])
        return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))

    return _spatial(one, x)


def spike(x, severity=3, rng=None):
    """Add a single high-energy point in k-space, producing a striped pattern."""
    strength = _level([0.4, 0.8, 1.4, 2.0, 3.0], severity)

    def one(ch):
        k = np.fft.fftshift(np.fft.fft2(ch))
        h, w = k.shape
        cy, cx = h // 2, w // 2
        r = rng.uniform(0.08, 0.3)
        theta = rng.uniform(0, 2 * np.pi)
        y = int(cy + r * h * np.sin(theta)) % h
        xpos = int(cx + r * w * np.cos(theta)) % w
        k[y, xpos] += strength * np.abs(k[cy, cx])
        return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))

    return _spatial(one, x)


CORRUPTIONS: dict[str, Callable] = {
    "gaussian_noise": gaussian_noise,
    "rician_noise": rician_noise,
    "speckle_noise": speckle_noise,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "contrast": contrast,
    "gamma": gamma,
    "bias_field": bias_field,
    "jpeg_compression": jpeg_compression,
    "low_resolution": low_resolution,
    "ghosting": ghosting,
    "spike": spike,
}

DESCRIPTIONS = {
    "gaussian_noise": "Additive electronic sensor noise",
    "rician_noise": "Magnitude-MRI noise at low SNR (biased, non-Gaussian)",
    "speckle_noise": "Multiplicative ultrasound speckle",
    "gaussian_blur": "Defocus or partial-volume blur",
    "motion_blur": "Patient motion during acquisition",
    "contrast": "Reduced tissue contrast (protocol or windowing differences)",
    "gamma": "Display / intensity-curve differences between scanners",
    "bias_field": "MRI coil-sensitivity intensity inhomogeneity",
    "jpeg_compression": "Lossy compression in PACS export or telemedicine",
    "low_resolution": "Thick slices or low-field scanners",
    "ghosting": "MRI ghosting from periodic motion (breathing, pulsation)",
    "spike": "MRI spike / herringbone artefact from a k-space glitch",
}


def list_corruptions() -> list[str]:
    return list(CORRUPTIONS)


def corrupt(image, name: str, severity: int = 3, seed: int | None = 0) -> np.ndarray:
    """Apply one corruption. ``seed`` makes stochastic corruptions reproducible."""
    if name not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption '{name}'. Choose from: {', '.join(CORRUPTIONS)}")
    x = _check(image)
    rng = np.random.default_rng(seed)
    out = CORRUPTIONS[name](x, severity=severity, rng=rng)
    return np.clip(out, 0.0, 1.0)


def corrupt_all(image, severities=SEVERITIES, names=None, seed: int | None = 0):
    """Yield ``(name, severity, corrupted_image)`` for every combination."""
    for name in names or CORRUPTIONS:
        for s in severities:
            yield name, s, corrupt(image, name, s, seed)
