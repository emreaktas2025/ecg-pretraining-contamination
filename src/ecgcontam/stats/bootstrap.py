"""Patient-level (cluster) bootstrap, b = 2,000 by default (spec section 6).

Two entry points:

``bootstrap_ci``            the plain cluster bootstrap of a statistic over a
                            1-D array of per-record values.

``paired_gap_ci``           an interval on ``gap - gap_placebo``, formed by
                            differencing two ``contamination_gap_ci`` results
                            REPLICATE BY REPLICATE. That quantity is
                            comparator-free by construction and is what this
                            project's claims turn on, but the two arms are
                            evaluated on the same resampled patients and are
                            therefore strongly correlated -- so it cannot be
                            obtained by subtracting two intervals' endpoints.
                            Pass ``keep_replicates=True`` to both arms to make
                            it available.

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

import hashlib

import numpy as np

from ..scoring import mean_over_seeds_auroc, per_class_auroc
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
    ``baseline``  ``(n_seeds, n_records, n_classes)`` -- EACH seed's own
                  held-out predictions, NaN outside that seed's own 20%
                  ``GroupShuffleSplit`` holdout.

    ``baseline`` is deliberately kept per-seed rather than pooled into one
    ``(n_records, n_classes)`` matrix (R19 ruling): each seed's raw logits sit
    on their own scale, and pooling would average a varying number of seeds
    per record, both of which corrupt the AUROC ranking -- see
    ``ecgcontam.scoring.mean_over_seeds_auroc``, which ``scores("baseline")``
    calls. This is also what makes the aggregation re-derivable inside a
    bootstrap replicate without refitting: each replicate re-scores every
    seed's own cached predictions over the resampled rows and averages the
    resulting AUROCs, exactly as the point estimate does.

    Both arms come from ``return_oof=True`` on ``probe_auroc`` and
    ``train_baseline`` (the baseline stacked across its 5 seeds), so a
    replicate never refits anything.
    """
    y: np.ndarray
    groups: np.ndarray
    fm: np.ndarray
    baseline: np.ndarray

    def __post_init__(self):
        n = len(self.y)
        if len(self.groups) != n:
            raise ValueError(
                f"groups has {len(self.groups)} rows but y has {n}; "
                "all arrays must be aligned record-for-record")
        if len(self.fm) != n:
            raise ValueError(
                f"fm has {len(self.fm)} rows but y has {n}; "
                "all arrays must be aligned record-for-record")
        if self.baseline.ndim != 3 or self.baseline.shape[1] != n:
            raise ValueError(
                "baseline must be shaped (n_seeds, n_records, n_classes) -- "
                f"one row per record per seed -- but has shape "
                f"{self.baseline.shape} against y's {n} records; "
                "all arrays must be aligned record-for-record")

    def scores(self, arm: str, rows: np.ndarray | None = None) -> dict[str, float]:
        """Per-class + macro AUROC for one arm over the given record rows
        (all, by default).

        ``"fm"`` scores the single cached probe prediction matrix directly.
        ``"baseline"`` averages each seed's OWN AUROC over those rows
        (``mean_over_seeds_auroc``) -- R19: never pools raw predictions
        across seeds before scoring.
        """
        sel = slice(None) if rows is None else rows
        if arm == "fm":
            return per_class_auroc(self.y[sel], self.fm[sel])
        if arm == "baseline":
            return mean_over_seeds_auroc(self.y[sel], self.baseline[:, sel])
        raise ValueError(f"unknown arm {arm!r}; expected 'fm' or 'baseline'")

    def advantage(self, rows: np.ndarray | None = None) -> float:
        """Like-for-like advantage over the given record rows (all, by default)."""
        return like_for_like_advantage(self.scores("fm", rows),
                                       self.scores("baseline", rows))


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
                         min_valid_fraction: float = 0.5,
                         keep_replicates: bool = False) -> dict:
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
    per_replicate: list[float | None] = []
    discarded = 0
    for _ in range(b):
        rows = {}
        for ds, (unique, by_patient) in index.items():
            drawn = rng.choice(unique, size=len(unique), replace=True)
            rows[ds] = np.concatenate([by_patient[g] for g in drawn])
        try:
            value = gap_from_predictions(in_corpus, held_out, rows)
        except ValueError:
            discarded += 1                  # undefined replicate, not a zero
            per_replicate.append(None)      # index alignment is the point
        else:
            replicates.append(value)
            per_replicate.append(float(value))

    if len(replicates) < min_valid_fraction * b:
        raise ValueError(
            f"only {len(replicates)} of {b} bootstrap replicates were defined "
            f"({discarded} discarded because some resampled dataset had no "
            "class scorable in both arms). The datasets are too small or too "
            "class-degenerate for a trustworthy patient-level interval; do not "
            "report one.")

    lo, hi = np.percentile(replicates, [2.5, 97.5])
    out = {
        "point": float(point),
        "lo": float(lo),
        "hi": float(hi),
        "b": b,
        "valid_replicates": len(replicates),
        "level": 0.95,
        "covers_zero": bool(lo <= 0.0 <= hi),
    }
    if keep_replicates:
        out["replicates"] = per_replicate
        out["draw_fingerprint"] = _draw_fingerprint(index, seed, b)
    return out


def _draw_fingerprint(index: dict, seed: int, b: int) -> str:
    """Identifies the exact sequence of patient draws this interval used.

    Two arms can only be paired replicate-by-replicate if their bootstraps
    drew the same patients in the same order. That holds when the seed, the
    replicate count, the dataset iteration order and every dataset's unique
    patient array match -- the draws depend on nothing else, and in particular
    not on which encoder produced the predictions being scored. Rather than
    assume it, each interval records a fingerprint of those inputs and
    ``paired_gap_ci`` refuses a pair whose fingerprints differ.
    """
    h = hashlib.sha256()
    h.update(f"seed={seed};b={b};".encode())
    for ds, (unique, _) in index.items():
        h.update(ds.encode())
        h.update(np.asarray(unique).astype("U").tobytes())
    return h.hexdigest()[:16]


def paired_gap_ci(real: dict, placebo: dict, level: float = 0.95) -> dict:
    """Interval for ``gap - gap_placebo`` from two intervals' stored replicates.

    WHY THIS IS NOT THE DIFFERENCE OF TWO INTERVALS. The real arm and its
    placebo are evaluated on the SAME resampled patients in every replicate,
    so their gaps are strongly positively correlated. Subtracting the two
    intervals' endpoints would assume independence and give something far too
    wide; pairing within replicate is what makes the interval on the
    difference correct, and it is why the replicates are stored at all.

    WHY THE QUANTITY DESERVES ONE. ``gap - gap_placebo`` is comparator-free by
    construction (the comparator cancels exactly), which makes it the quantity
    this project's claims are actually about -- and until now it was reported
    everywhere as a point estimate with no uncertainty attached.

    A replicate undefined in EITHER arm is dropped from the pairing, so the
    difference is never formed from a replicate one side could not score.
    """
    for name, node in (("real", real), ("placebo", placebo)):
        if "replicates" not in node:
            raise KeyError(
                f"the {name} interval carries no replicates; recompute it "
                f"with keep_replicates=True. A paired interval cannot be "
                f"reconstructed from endpoints.")
    if real["draw_fingerprint"] != placebo["draw_fingerprint"]:
        raise ValueError(
            f"the two arms bootstrapped different patient draws "
            f"({real['draw_fingerprint']} vs {placebo['draw_fingerprint']}). "
            "Pairing them replicate-by-replicate would difference unrelated "
            "resamples; refusing.")

    a, c = real["replicates"], placebo["replicates"]
    if len(a) != len(c):
        raise ValueError(f"replicate counts differ: {len(a)} vs {len(c)}")
    paired = [x - y for x, y in zip(a, c) if x is not None and y is not None]
    if len(paired) < 0.5 * len(a):
        raise ValueError(
            f"only {len(paired)} of {len(a)} replicates were defined in both "
            "arms; the paired interval is not trustworthy.")

    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(paired, [tail, 100.0 - tail])
    return {
        "point": float(real["point"] - placebo["point"]),
        "lo": float(lo),
        "hi": float(hi),
        "b": len(a),
        "paired_replicates": len(paired),
        "level": level,
        "covers_zero": bool(lo <= 0.0 <= hi),
        "draw_fingerprint": real["draw_fingerprint"],
    }
