"""Loading predictions from CSV files."""
from __future__ import annotations

import csv

import numpy as np

LABEL_NAMES = ("label", "y_true", "true_label", "target", "y", "ground_truth")
PROB_PREFIXES = ("prob_", "p_", "proba_", "score_")


def load_predictions_csv(path, label_col: str | None = None, prob_cols=None):
    """Read a CSV with one row per case.

    Expected layout (column names are flexible)::

        label,prob_glioma,prob_meningioma,prob_pituitary,prob_no_tumor
        0,0.81,0.10,0.05,0.04

    * The label column is ``label`` / ``y_true`` / ``target`` (or set ``label_col``).
      Labels may be integers or class names that match the probability columns.
    * Probability columns start with ``prob_`` / ``p_`` / ``proba_`` / ``score_``
      (or set ``prob_cols``). A single ``prob`` column is read as a binary task.

    Returns ``(y, probs, class_names)``.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("The CSV file has no rows.")
    cols = list(rows[0].keys())
    lower = {c.lower().strip(): c for c in cols}

    if label_col is None:
        label_col = next((lower[n] for n in LABEL_NAMES if n in lower), None)
        if label_col is None:
            raise ValueError(f"No label column found. Name it one of: {', '.join(LABEL_NAMES)}.")
    if prob_cols is None:
        prob_cols = [c for c in cols if c.lower().strip().startswith(PROB_PREFIXES)]
        if not prob_cols and "prob" in lower:
            prob_cols = [lower["prob"]]
        if not prob_cols:
            raise ValueError("No probability columns found. Prefix them with 'prob_' (e.g. prob_glioma).")

    probs = np.array([[float(r[c]) for c in prob_cols] for r in rows], dtype=float)
    if probs.shape[1] == 1:
        probs = probs[:, 0]
        class_names = ["negative", "positive"]
    else:
        class_names = [c.split("_", 1)[1] if "_" in c else c for c in prob_cols]

    raw = [r[label_col].strip() for r in rows]
    try:
        y = np.array([int(float(v)) for v in raw])
    except ValueError:
        lookup = {n.lower(): i for i, n in enumerate(class_names)}
        try:
            y = np.array([lookup[v.lower()] for v in raw])
        except KeyError as e:
            raise ValueError(f"Label {e} is neither an integer nor one of {class_names}.") from None
    return y, probs, class_names
