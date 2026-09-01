"""Patient-level subsampling for low-label-fraction experiments.

The full-label estimand is ceiling-limited: across the seven datasets the
foundation model's advantage over the strong comparator tracks the comparator's
remaining headroom at r = +0.98. Where the baseline reaches 0.99 macro-AUROC
the advantage is ~0; the one dataset with real headroom is the one with a real
advantage. Nothing can be detected in a regime where neither arm can move, so
the estimand is also measured under a restricted label budget, which is the
standard SSL protocol for the same reason.

Two properties this module exists to guarantee:

**Whole patients only.** Every split in this project is patient-disjoint.
Subsampling records would leave a patient partly inside and partly outside the
reduced training set, which is precisely the leakage the design prevents
everywhere else.

**Nested across fractions.** At a fixed seed the 1% sample is a subset of the
10% sample. Otherwise each point on the curve draws a different population and
a change between fractions confounds sample identity with sample size — the
curve stops being a curve. Nesting comes from ranking patients once by a
seeded permutation and taking prefixes.
"""
import numpy as np


def subsample_patients(groups: np.ndarray, fraction: float,
                       seed: int = 0) -> np.ndarray:
    """Record indices for a patient-level subsample of ``groups``.

    Returns indices into ``groups`` covering ``fraction`` of its distinct
    patients, every record of each kept patient included. ``fraction=1.0``
    returns ``arange(len(groups))`` unchanged, so a default-valued caller is
    bit-identical to one that never passed the argument.

    At least one patient is always kept: a fraction small enough to round to
    zero patients would produce an empty training set, which is a silently
    meaningless fit rather than an error the caller can see.
    """
    if not 0 < fraction <= 1:
        raise ValueError(
            f"fraction must be in (0, 1], got {fraction!r}. Zero would leave no "
            "training data and >1 is not a subsample.")
    if fraction == 1.0:
        return np.arange(len(groups))

    patients = np.unique(groups)
    # Rank once, then take a prefix: this is what makes smaller fractions
    # nested inside larger ones at the same seed.
    order = np.random.default_rng(seed).permutation(len(patients))
    n_keep = max(1, round(len(patients) * fraction))
    kept = set(patients[order[:n_keep]])
    return np.flatnonzero(np.isin(groups, list(kept)))
