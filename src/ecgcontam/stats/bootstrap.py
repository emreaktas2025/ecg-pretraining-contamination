"""Patient-level (cluster) bootstrap, b = 2,000 by default (spec section 6).

Two entry points:

``bootstrap_ci``            the plain cluster bootstrap of a statistic over a
                            1-D array of per-record values.

``contamination_gap_ci``    the CI the pre-registration actually requires: a
                            patient-level interval on the PRIMARY ESTIMAND,
                            which is a difference of means over datasets where
                            each term needs both a probe and a baseline fit.
                            ``bootstrap_ci``'s ``(values, groups, statistic)``
                            signature cannot express that, which is why the
                            pre-committed null rule ("if the gap's CI covers
                            zero, report the null") had no executable path.

``contamination_gap_ci`` resamples PATIENTS over CACHED out-of-fold predictions
and re-scores them. Nothing is refitted: the probe and the baseline are each
fit once per dataset (via their opt-in ``return_oof`` flags), and every one of
the 2,000 replicates is a re-scoring of those stored predictions. That is the
standard cluster bootstrap for a fitted-model metric, and it is cheap enough to
run on the interactive partition.
"""
from dataclasses import dataclass

import numpy as np

from ..scoring import per_class_auroc
from .estimand import contamination_gap, like_for_like_advantage


def _patient_index(groups: np.ndarray) -> tuple[np.ndarray, dict]:
    unique = np.unique(groups)
    return unique, {g: np.flatnonzero(groups == g) for g in unique}


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, statistic,
                 b: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Cluster bootstrap: resample PATIENTS with replacement, not records."""
    rng = np.random.default_rng(seed)
    values, groups = np.asarray(values), np.asarray(groups)
    unique, index = _patient_index(groups)
    replicates = np.empty(b)
    for i in range(b):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        replicates[i] = statistic(values[np.concatenate([index[g] for g in drawn])])
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return float(statistic(values)), float(lo), float(hi)


@dataclass(frozen=True)
class DatasetPredictions:
    """One dataset's cached, patient-grouped predictions from both arms.

    ``y``         ``(n_records, n_classes)`` ground truth.
    ``groups``    ``(n_records,)`` patient ids -- the bootstrap's resampling unit.
    ``fm``        ``(n_records, n_classes)`` probe out-of-fold predictions,
                  NaN where none exists.
    ``baseline``  same shape, the supervised baseline's held-out predictions,
                  NaN outside its holdout.

    Both arms come from ``return_oof=True`` on ``probe_auroc`` and
    ``train_baseline``, so a replicate never refits anything.
    """
    y: np.ndarray
    groups: np.ndarray
    fm: np.ndarray
    baseline: np.ndarray

    def __post_init__(self):
        n = len(self.y)
        for name in ("groups", "fm", "baseline"):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} rows but y has {n}; "
                    "all four arrays must be aligned record-for-record")

    def advantage(self, rows: np.ndarray | None = None) -> float:
        """Like-for-like advantage over the given record rows (all, by default)."""
        sel = slice(None) if rows is None else rows
        return like_for_like_advantage(per_class_auroc(self.y[sel], self.fm[sel]),
                                       per_class_auroc(self.y[sel], self.baseline[sel]))


def gap_from_predictions(in_corpus: dict[str, DatasetPredictions],
                         held_out: dict[str, DatasetPredictions],
                         rows: dict[str, np.ndarray] | None = None) -> float:
    """The primary estimand computed from cached predictions, optionally
    restricted to a per-dataset selection of records (one bootstrap replicate).
    """
    def side(arms):
        return {ds: dp.advantage(None if rows is None else rows[ds])
                for ds, dp in arms.items()}
    return contamination_gap(side(in_corpus), side(held_out))


def contamination_gap_ci(in_corpus: dict[str, DatasetPredictions],
                         held_out: dict[str, DatasetPredictions],
                         b: int = 2000, seed: int = 0,
                         min_valid_fraction: float = 0.5) -> dict:
    """Patient-level bootstrap CI on the primary estimand (spec section 6).

    Each replicate resamples patients WITH REPLACEMENT independently within
    every dataset -- datasets are separate populations, so pooling their
    patients into one draw would be wrong -- then re-scores both arms' cached
    predictions over the resampled records and recomputes the gap.

    Resampling at the patient level, not the record level, is what makes the
    interval honest: records from the same patient are not independent, and a
    record-level bootstrap would understate the width by pretending they are.

    A replicate can be undefined -- a small dataset can resample into a draw
    where some class is single-valued in one arm, leaving no class scorable in
    both. Those replicates are discarded and counted rather than silently
    treated as zero. If fewer than ``min_valid_fraction`` of them survive, the
    interval is not trustworthy and this raises instead of returning it.

    Returns ``{"point", "lo", "hi", "b", "valid_replicates", "level",
    "covers_zero"}``. ``covers_zero`` is the pre-committed null rule made
    explicit: when it is true, the paper reports the null and leads with
    E1 + E3 (spec section 6). ``point`` is computed from the same cached
    predictions as the replicates, so the interval and the point estimate can
    never come from different quantities.
    """
    if not in_corpus or not held_out:
        raise ValueError("both partitions must be non-empty; see spec section 3.1")

    point = gap_from_predictions(in_corpus, held_out)

    arms = {**in_corpus, **held_out}
    index = {ds: _patient_index(np.asarray(dp.groups)) for ds, dp in arms.items()}

    rng = np.random.default_rng(seed)
    replicates = []
    discarded = 0
    for _ in range(b):
        rows = {}
        for ds, (unique, by_patient) in index.items():
            drawn = rng.choice(unique, size=len(unique), replace=True)
            rows[ds] = np.concatenate([by_patient[g] for g in drawn])
        try:
            replicates.append(gap_from_predictions(in_corpus, held_out, rows))
        except ValueError:
            discarded += 1                  # undefined replicate, not a zero

    if len(replicates) < min_valid_fraction * b:
        raise ValueError(
            f"only {len(replicates)} of {b} bootstrap replicates were defined "
            f"({discarded} discarded because some resampled dataset had no "
            "class scorable in both arms). The datasets are too small or too "
            "class-degenerate for a trustworthy patient-level interval; do not "
            "report one.")

    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return {
        "point": float(point),
        "lo": float(lo),
        "hi": float(hi),
        "b": b,
        "valid_replicates": len(replicates),
        "level": 0.95,
        "covers_zero": bool(lo <= 0.0 <= hi),
    }
