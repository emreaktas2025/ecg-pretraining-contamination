"""Patient-level subsampling for restricted-label-budget experiments.

The full-label estimand is ceiling-limited: the strong comparator reaches
0.98-0.99 macro-AUROC on six of seven datasets, and where neither arm can move
a difference-of-advantages estimand cannot detect anything. So the estimand is
also measured under a restricted supervised budget, which is the standard SSL
protocol for exactly this reason -- a pretrained representation is supposed to
separate from a supervised baseline when labels are scarce.

Two ways to restrict the budget, and the difference between them decides what
the experiment can conclude:

**By fraction** (``fraction``). Each dataset keeps the same PROPORTION of its
patients. Convenient, and wrong for this estimand. The datasets differ in size
by a factor of 30 (CPSC-Extra 3,453 patients, CODE-15% 102,385), so at 1% the
held-out arm trains on 1,024 patients while in-corpus datasets train on 35-349.
The estimand is in-corpus minus held-out, so a fraction budget confounds
contamination with absolute label count in the direction that MANUFACTURES a
negative gap. The first 1% run returned -0.0367 [-0.0501, -0.0233], and that
number is uninterpretable as evidence about contamination.

**By patient count** (``n_patients``). Every dataset trains on the same number
of labelled patients, so the arms are comparable and the gap means what the
pre-registration says it means. This is the primary low-budget design; the
fraction sweep is kept only as a secondary, and only ever read against its own
placebo, which absorbs the size confound because a random-init encoder is
subject to it identically.

Patients, not records, is the unit: it is the unit of independence every split
in this project already respects, and an equal-RECORD budget would have to
admit partial patients. Datasets do differ slightly in records per patient, so
callers that need to audit the realised record counts should record them --
``run_probes.py`` puts them in each artifact's provenance block.

Two properties this module exists to guarantee, under either budget:

**Whole patients only.** Subsampling records would leave a patient partly
inside and partly outside the reduced training set, which is precisely the
leakage the patient-disjoint design prevents everywhere else.

**Nested budgets.** At a fixed seed the smaller budget is a subset of the
larger one -- 50 patients is a prefix of 200, and 1% is a subset of 10%.
Otherwise each point on the curve draws a different population and a change
between points confounds sample identity with sample size; the curve stops
being a curve. Nesting comes from ranking patients once by a seeded
permutation and taking prefixes.
"""
import numpy as np


def subsample_patients(groups: np.ndarray, fraction: float = 1.0,
                       seed: int = 0,
                       n_patients: int | None = None) -> np.ndarray:
    """Record indices for a patient-level subsample of ``groups``.

    Returns indices into ``groups`` covering the requested budget of distinct
    patients, every record of each kept patient included.

    Exactly one budget may be active. ``fraction=1.0`` with ``n_patients=None``
    returns ``arange(len(groups))`` unchanged, so a default-valued caller is
    bit-identical to one that never passed either argument.

    ``n_patients`` larger than the number of distinct patients available is an
    ERROR, not a silent cap. The equal-budget design exists because unequal
    budgets confound the estimand; capping would restore that confound while
    the artifact still claimed a single budget. The caller must choose a budget
    every dataset can meet.
    """
    if n_patients is not None:
        if fraction != 1.0:
            raise ValueError(
                f"pass a fraction or a patient count, not both (got "
                f"fraction={fraction!r}, n_patients={n_patients!r}). Two "
                "budgets have no defined composition and the artifact could "
                "not say which one produced it.")
        if int(n_patients) != n_patients or n_patients < 1:
            raise ValueError(
                f"n_patients must be a positive whole number, got "
                f"{n_patients!r}.")
        n_patients = int(n_patients)
    elif not 0 < fraction <= 1:
        raise ValueError(
            f"fraction must be in (0, 1], got {fraction!r}. Zero would leave no "
            "training data and >1 is not a subsample.")
    elif fraction == 1.0:
        return np.arange(len(groups))

    patients = np.unique(groups)

    if n_patients is None:
        # At least one patient is always kept: a fraction small enough to round
        # to zero would produce an empty training set, which is a silently
        # meaningless fit rather than an error the caller can see.
        n_keep = max(1, round(len(patients) * fraction))
    else:
        if n_patients > len(patients):
            raise ValueError(
                f"budget of {n_patients} patients exceeds the {len(patients)} "
                "available here. Silently using all of them would make this "
                "split's budget differ from every other dataset's, which is "
                "the confound the patient-count budget exists to remove. "
                "Choose a budget the smallest dataset can meet.")
        n_keep = n_patients

    # Rank once, then take a prefix: this is what makes smaller budgets nested
    # inside larger ones at the same seed.
    order = np.random.default_rng(seed).permutation(len(patients))
    kept = set(patients[order[:n_keep]])
    return np.flatnonzero(np.isin(groups, list(kept)))
