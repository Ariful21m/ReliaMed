"""Matplotlib figures for reliability reports."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .calibration import expected_calibration_error, reliability_curve  # noqa: E402
from .corruptions import corrupt  # noqa: E402
from .selective import risk_coverage_curve  # noqa: E402

INK = "#1f2933"
ACCENT = "#2f6fb0"
GAP = "#d1495b"
MUTED = "#9aa5b1"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)


def reliability_diagram(y_true, probs, n_bins: int = 15, title: str = "Reliability diagram", ax=None,
                        min_count: int = 10):
    """Bars show accuracy per confidence bin; red shows the gap to perfect calibration.

    Bins holding fewer than ``min_count`` cases are drawn faded, because their
    accuracy is too noisy to interpret.
    """
    curve = reliability_curve(y_true, probs, n_bins)
    ece = expected_calibration_error(y_true, probs, n_bins)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=130)
    width = curve["bin_upper"] - curve["bin_lower"]
    for mask, alpha, label in ((curve["count"] >= min_count, 1.0, True),
                               ((curve["count"] > 0) & (curve["count"] < min_count), 0.25, False)):
        if not mask.any():
            continue
        ax.bar(curve["bin_lower"][mask], curve["accuracy"][mask], width=width[mask], align="edge",
               color=ACCENT, alpha=alpha, edgecolor="white", linewidth=0.6, label="Accuracy" if label else None)
        gap_bottom = np.minimum(curve["accuracy"], curve["confidence"])[mask]
        gap_height = np.abs(curve["accuracy"] - curve["confidence"])[mask]
        ax.bar(curve["bin_lower"][mask], gap_height, bottom=gap_bottom, width=width[mask], align="edge",
               color=GAP, alpha=0.35 * alpha, edgecolor=GAP, linewidth=0.6, label="Gap" if label else None)
    if np.any((curve["count"] > 0) & (curve["count"] < min_count)):
        ax.text(0.98, 0.02, f"faded: < {min_count} cases", ha="right", va="bottom", fontsize=7, color=MUTED,
                transform=ax.transAxes)
    ax.plot([0, 1], [0, 1], "--", color=INK, linewidth=1, label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence", color=INK)
    ax.set_ylabel("Accuracy", color=INK)
    ax.set_title(f"{title}\nECE = {ece:.3f}", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    _style(ax)
    if own:
        fig.tight_layout()
        return fig
    return ax


def confidence_histogram(y_true, probs, ax=None):
    p = np.asarray(probs)
    p = np.stack([1 - p, p], 1) if p.ndim == 1 else p
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == np.asarray(y_true)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=130)
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[correct], bins=bins, color=ACCENT, alpha=0.85, label="Correct")
    ax.hist(conf[~correct], bins=bins, color=GAP, alpha=0.75, label="Wrong")
    ax.axvline(conf.mean(), color=INK, linestyle="--", linewidth=1)
    ax.text(conf.mean(), ax.get_ylim()[1] * 0.92, f" mean conf {conf.mean():.2f}", fontsize=8, color=INK)
    ax.set_xlabel("Confidence", color=INK)
    ax.set_ylabel("Cases", color=INK)
    ax.set_title("Confidence of correct vs wrong predictions", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    if own:
        fig.tight_layout()
        return fig
    return ax


def risk_coverage_plot(y_true, probs, ax=None):
    curve = risk_coverage_curve(y_true, probs)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=130)
    ax.plot(curve["coverage"], curve["risk"], color=ACCENT, linewidth=1.8)
    full = curve["risk"][-1]
    ax.axhline(full, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.02, full, f" error at full coverage {full:.1%}", va="bottom", fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(full * 1.6, 0.05))
    ax.set_xlabel("Coverage (share of cases the model keeps)", color=INK)
    ax.set_ylabel("Error on kept cases", color=INK)
    ax.set_title("Risk-coverage: what abstaining buys you", fontsize=10, color=INK)
    _style(ax)
    if own:
        fig.tight_layout()
        return fig
    return ax


def corruption_grid(image, names, severities=(1, 3, 5), seed: int = 0, cmap="gray"):
    """Grid of corrupted versions: one row per corruption, one column per severity."""
    x = np.asarray(image, dtype=float)
    rows, cols = len(names), len(severities) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 1.9 * rows + 0.3), dpi=110, squeeze=False)
    for r, name in enumerate(names):
        imgs = [x] + [corrupt(x, name, s, seed) for s in severities]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im, cmap=cmap if im.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title("clean" if c == 0 else f"severity {severities[c - 1]}", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(name.replace("_", " "), fontsize=9, color=INK)
    fig.tight_layout()
    return fig
