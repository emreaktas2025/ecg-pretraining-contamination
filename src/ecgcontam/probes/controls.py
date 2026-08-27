"""Negative controls (spec E4). Each rules out an alternative explanation:

  permutation       -- probe scores come from real label structure, not memorization
  random-init       -- the gain comes from PRETRAINING, not architectural capacity
  patient-level     -- the score is not an artifact of records-per-patient

All three are called non-negotiable by the plan; the EEG paper's credibility
rests on them and so does ours.
"""
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from ..labels import CLASSES
from .linear import probe_auroc


def permutation_control(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        seed: int = 0) -> dict[str, float]:
    """Shuffle labels at the PATIENT level, preserving within-patient structure.

    Shuffling at the record level would break within-patient label constancy
    and make this control easier to pass than the real probe -- the exact
    mistake the paper criticises. Instead, each patient's whole label vector
    is reassigned to a (different) patient, so every record still shares its
    patient's label, just the wrong one.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    first = {g: np.flatnonzero(groups == g)[0] for g in unique}
    patient_labels = np.stack([y[first[g]] for g in unique])
    rng.shuffle(patient_labels)
    remapped = {g: patient_labels[i] for i, g in enumerate(unique)}
    y_shuffled = np.stack([remapped[g] for g in groups])
    return probe_auroc(X, y_shuffled, groups, seed=seed)


def aggregate_by_patient(y: np.ndarray, groups: np.ndarray,
                         oof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse per-record predictions and labels to one row per patient.

    Predictions are aggregated by **mean** over each patient's records
    (ignoring records with no out-of-fold prediction). Mean is the documented
    choice: it is the standard patient-level pooling rule, it weights every
    record equally regardless of how many a patient contributed, and unlike
    max/min it is not driven by a single outlying record -- which matters here
    precisely because the long tail of records-per-patient is the artifact this
    control exists to rule out.

    Labels are aggregated by **max**: a patient is positive for a class if any
    of their records is. In this corpus labels are constant within a patient by
    construction, so max is an identity in practice; it is stated explicitly so
    the aggregation is still well-defined if that ever stops holding.

    Returns ``(y_patient, pred_patient)``, both ``(n_patients, n_classes)``,
    with NaN in ``pred_patient`` where a patient had no prediction at all.
    """
    unique = np.unique(groups)
    y_patient = np.empty((len(unique), y.shape[1]))
    pred_patient = np.empty((len(unique), y.shape[1]))
    for i, g in enumerate(unique):
        rows = np.flatnonzero(groups == g)
        y_patient[i] = y[rows].max(axis=0)
        with np.errstate(invalid="ignore"):
            block = oof[rows]
            counts = np.sum(~np.isnan(block), axis=0)
            sums = np.nansum(block, axis=0)
            pred_patient[i] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return y_patient, pred_patient


def per_class_auroc(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Per-class + macro AUROC over rows where a prediction exists. Same dict
    shape as ``probe_auroc``/``train_baseline``, so the E4 table is uniform."""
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


def patient_level_control(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                          seed: int = 0) -> dict[str, float]:
    """Spec E4: "Aggregate predictions per patient, not per record."

    Records-per-patient inflates any record-level metric -- MIMIC-IV-ECG's
    median is 2 with a long tail -- so a probe that looks good per record may
    simply be re-scoring the same patients repeatedly. This control re-scores
    the SAME patient-grouped out-of-fold predictions the real probe produced,
    with one prediction per patient (see ``aggregate_by_patient``). It refits
    nothing: any difference from ``real`` is aggregation alone, never a
    different model.
    """
    _, oof = probe_auroc(X, y, groups, seed=seed, return_oof=True)
    y_patient, pred_patient = aggregate_by_patient(y, np.asarray(groups), oof)
    return per_class_auroc(y_patient, pred_patient)


def run_all_controls(models: list[str], datasets: list[str],
                     loader: Callable[[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
                     seed: int = 0) -> dict:
    """Assemble the E4 appendix table: real vs. permuted vs. random-init vs.
    patient-level macro AUROC for every (model, dataset) pair.

    `loader(tag, dataset) -> (X, y, groups)` is injected rather than reading
    the filesystem directly, so this function stays importable and testable
    on small synthetic arrays with no embeddings on disk. The caller (the
    driver script) owns the actual I/O: it passes a loader that reads
    `results/embeddings/<tag>/<dataset>/*.npy`, and is expected to call this
    loader with both `model` (pretrained) and `f"{model}_randinit"`.
    """
    rows = []
    for model in models:
        for dataset in datasets:
            X, y, g = loader(model, dataset)
            X_randinit, _, _ = loader(f"{model}_randinit", dataset)
            rows.append({
                "model": model,
                "dataset": dataset,
                "real": probe_auroc(X, y, g, seed=seed)["macro"],
                "permuted": permutation_control(X, y, g, seed=seed)["macro"],
                "random_init": probe_auroc(X_randinit, y, g, seed=seed)["macro"],
                "patient_level": patient_level_control(X, y, g, seed=seed)["macro"],
            })
    return {"rows": rows}
