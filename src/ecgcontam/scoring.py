"""Per-class AUROC over cached predictions.

Shared by everything that scores an already-computed prediction matrix rather
than fitting a model: the patient-level aggregation control, the patient-level
bootstrap of the primary estimand, and the supervised baseline's mean-over-
seeds aggregation (``mean_over_seeds_auroc``). All of these re-score the same
cached out-of-fold predictions many times over, so scoring has to be a plain
function of ``(y, pred)`` with no fitting in it.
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


def mean_over_seeds_auroc(y: np.ndarray, per_seed_pred: np.ndarray) -> dict[str, float]:
    """Mean-over-seeds AUROC: each seed's own per-class AUROC, averaged across
    the seeds that could score that class -- NEVER a single AUROC scored over
    per-record predictions pooled/averaged across seeds first.

    ``per_seed_pred`` is ``(n_seeds, n_records, n_classes)``, NaN wherever a
    seed made no prediction for a record (outside that seed's own holdout, or
    outside a bootstrap replicate's resampled rows). Each seed is scored
    independently with ``per_class_auroc`` -- which already restricts itself
    to the rows that seed covers -- and the per-class and macro results are
    averaged over the seeds that had a defined (non-NaN) value for that
    entry. A seed contributes nothing to a class it never scored, including a
    seed that covers none of the given rows at all: that seed's whole row of
    scores is NaN and is excluded from every average, not substituted with a
    fabricated value. If NO seed scores a given class -- or, in the extreme,
    none of them score anything -- that entry, or the whole dict, comes back
    NaN rather than inventing a number; callers (``like_for_like_advantage``,
    the patient-level bootstrap) already treat that as "undefined here", not
    as zero.

    R19 ruling: this replaces an earlier version that instead pooled each
    seed's raw per-record logits into one matrix (elementwise mean, NaN where
    no seed covered a record) and computed a single AUROC from the pooled
    scores. That was unsound for two independent reasons, both measured on
    real data:

    1. Averaging UNCALIBRATED raw logits across independently trained CNNs is
       not scale-invariant -- each seed's logits have their own scale and
       offset (measured per-seed logit sd spanning 0.050-0.113, with
       differing means). A record whose only covering seed happens to sit on
       a compressed scale is silently down-weighted relative to one covered
       by a seed on a wider scale.
    2. Records are covered by a varying number of seeds -- 0 to 3 of 5 here,
       because each seed draws its own random 20% ``GroupShuffleSplit``
       holdout. Averaging predictions over a varying seed count shrinks some
       records' scores toward the pooled mean more than others, injecting a
       holdout-membership artifact into the AUROC ranking that has nothing to
       do with the model.

    It also moved the reported number for no principled gain: 0.5322
    (mean-over-seeds) became 0.4467 (logit pooling) on the real baseline, and
    it was avoidable -- mean-over-seeds is equally computable from these same
    cached per-seed prediction matrices, including inside a bootstrap
    replicate, without refitting anything. Do not reintroduce pooling here;
    see ``models.baseline.train_baseline`` and ``stats.bootstrap`` for the
    callers this feeds.
    """
    per_seed_scores = [per_class_auroc(y, pred) for pred in per_seed_pred]
    scores: dict[str, float] = {}
    for name in CLASSES:
        vals = [s[name] for s in per_seed_scores if not np.isnan(s[name])]
        scores[name] = float(np.mean(vals)) if vals else float("nan")
    macro_vals = [s["macro"] for s in per_seed_scores if not np.isnan(s["macro"])]
    scores["macro"] = float(np.mean(macro_vals)) if macro_vals else float("nan")
    return scores
