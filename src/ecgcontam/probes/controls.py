"""Negative controls (spec E4). Each rules out an alternative explanation:

  permutation  -- probe scores come from real label structure, not memorization
  random-init  -- the gain comes from PRETRAINING, not architectural capacity
"""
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
