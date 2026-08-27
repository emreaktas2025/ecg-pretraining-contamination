"""Per-class AUROC over cached predictions.

Shared by everything that scores an already-computed prediction matrix rather
than fitting a model: the patient-level aggregation control, and the
patient-level bootstrap of the primary estimand. Both re-score the same cached
out-of-fold predictions many times over, so scoring has to be a plain function
of ``(y, pred)`` with no fitting in it.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from .labels import CLASSES


def per_class_auroc(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Per-class + macro AUROC over the rows where a prediction exists.

    Returns the same dict shape as ``probes.linear.probe_auroc`` and
    ``models.baseline.train_baseline`` -- every class plus ``macro`` -- so the
    three are directly comparable. A class with no predictions, or one that is
    single-valued among the rows that have them, is NaN (no AUROC exists) and
    is excluded from ``macro``; an all-NaN set leaves ``macro`` NaN rather than
    inventing a number.
    """
    scores: dict[str, float] = {}
    for j, name in enumerate(CLASSES):
        mask = ~np.isnan(pred[:, j])
        col = y[mask, j]
        scores[name] = (float(roc_auc_score(col, pred[mask, j]))
                        if mask.any() and len(np.unique(col)) == 2
                        else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")
    return scores
