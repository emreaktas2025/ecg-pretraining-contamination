"""Negative controls (spec E4). Each rules out an alternative explanation:

  permutation  -- probe scores come from real label structure, not memorization
  random-init  -- the gain comes from PRETRAINING, not architectural capacity
"""
from typing import Callable
import numpy as np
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


def run_all_controls(models: list[str], datasets: list[str],
                     loader: Callable[[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
                     seed: int = 0) -> dict:
    """Assemble the E4 appendix table: real vs. permuted vs. random-init macro
    AUROC for every (model, dataset) pair.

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
            })
    return {"rows": rows}
