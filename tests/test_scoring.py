"""Tests for ``ecgcontam.scoring``, in particular ``mean_over_seeds_auroc`` --
the R19 revert of the supervised baseline's seed aggregation.

R19 background: an earlier fix wave made the baseline pool its 5 seeds' raw
per-record logits into one matrix (elementwise mean across whichever seeds
covered a record) and scored a single AUROC from the pooled values. A
reviewer judged that unsound -- uncalibrated logits from independently
trained models are not on a shared scale, and records are covered by a
varying number of seeds -- and the owner ruled to revert to mean-over-seeds:
each seed's own AUROC, averaged. See ``mean_over_seeds_auroc``'s docstring
for the full reasoning.
"""
import warnings

import numpy as np
import pytest

from ecgcontam.labels import CLASSES
from ecgcontam.scoring import mean_over_seeds_auroc, per_class_auroc

N_CLASSES = len(CLASSES)


def _disjoint_two_seed_fixture():
    """Two seeds with DISJOINT, differently-scaled holdouts, all on class 0.

    Seed A's holdout is records 0, 1 (positive) and 4, 5 (negative), with
    logits {3, 1} vs. {2, 0}: 3 of the 4 cross pairs are concordant, so its
    own AUROC is exactly 0.75.

    Seed B's holdout is records 2, 3 (positive) and 6, 7 (negative), with
    logits two orders of magnitude larger ({100, 90} vs. {-50, -60}) --
    standing in for an independently trained CNN whose raw logits have no
    shared scale with seed A's (measured per-seed logit sd spanning
    0.050-0.113, with differing means). Every one of its cross pairs is
    concordant, so its own AUROC is exactly 1.0.

    Mean-over-seeds is therefore (0.75 + 1.0) / 2 = 0.875 exactly -- the hand
    -computed value the point-estimate test below pins.

    Pooling the raw logits into ONE matrix and scoring a single AUROC over
    all 8 records instead gives 15/16 = 0.9375: seed A's smaller-scale
    positive record (logit 1) is outranked by seed A's own negative record
    (logit 2) once seed B's much larger values dominate the combined
    ordering everywhere else, corrupting exactly 1 of the 16 cross-seed
    pairs relative to what a scale-invariant combination would give.
    """
    y = np.zeros((8, N_CLASSES), dtype=np.float32)
    y[[0, 1, 2, 3], 0] = 1.0

    seed_a = np.full((8, N_CLASSES), np.nan)
    seed_a[0, 0], seed_a[1, 0] = 3.0, 1.0
    seed_a[4, 0], seed_a[5, 0] = 2.0, 0.0

    seed_b = np.full((8, N_CLASSES), np.nan)
    seed_b[2, 0], seed_b[3, 0] = 100.0, 90.0
    seed_b[6, 0], seed_b[7, 0] = -50.0, -60.0

    return y, np.stack([seed_a, seed_b])


def test_mean_over_seeds_matches_the_hand_computed_value():
    """Point-estimate check: mean-over-seeds must equal mean(0.75, 1.0) =
    0.875 exactly on this fixture, computed independently of the production
    code (by construction, from the pairwise concordance counts in the
    fixture's docstring)."""
    y, per_seed = _disjoint_two_seed_fixture()
    out = mean_over_seeds_auroc(y, per_seed)
    assert out["1dAVb"] == pytest.approx(0.875)
    assert out["macro"] == pytest.approx(0.875)  # only class either seed scored


def test_mean_over_seeds_is_not_the_pooled_logit_value():
    """Regression guard for R19. Pooling the two seeds' raw per-record logits
    (elementwise mean, NaN-aware -- exactly what the reverted code did) and
    scoring a single AUROC from the pooled matrix gives 0.9375 on this
    fixture, not 0.875. If logit pooling is ever reintroduced in place of
    mean-over-seeds, ``out["1dAVb"]`` will drift to 0.9375 and this test
    fails.
    """
    y, per_seed = _disjoint_two_seed_fixture()

    # The reverted aggregation. Other classes are all-NaN in both seeds
    # (neither seed ever scored them), which nanmean warns about harmlessly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pooled = np.nanmean(per_seed, axis=0)
    pooled_auroc = per_class_auroc(y, pooled)["1dAVb"]
    assert pooled_auroc == pytest.approx(0.9375)

    out = mean_over_seeds_auroc(y, per_seed)
    assert out["1dAVb"] == pytest.approx(0.875)
    assert out["1dAVb"] != pytest.approx(pooled_auroc)


def test_a_seed_that_scores_none_of_the_rows_contributes_nothing():
    """A seed that never covers any of the given rows (e.g. every one of its
    holdout records got resampled out of a bootstrap replicate) must be
    excluded from the average, not substituted with any value -- 0.5, NaN
    -as-zero, or otherwise."""
    y = np.zeros((4, N_CLASSES), dtype=np.float32)
    y[[0, 1], 0] = 1.0

    scored = np.full((4, N_CLASSES), np.nan)
    scored[0, 0], scored[1, 0] = 0.9, 0.7   # positives
    scored[2, 0], scored[3, 0] = 0.3, 0.1   # negatives -> perfect separation

    unscored = np.full((4, N_CLASSES), np.nan)  # this seed covers nothing

    out = mean_over_seeds_auroc(y, np.stack([scored, unscored]))
    assert out["1dAVb"] == pytest.approx(1.0)


def test_ragged_coverage_averages_only_the_seeds_that_scored_each_class():
    """Different seeds can cover different, non-identical subsets of
    records -- and hence, on a small resample, different subsets of classes.
    A class averaged over only the seeds that actually scored it must not be
    diluted by the seeds that didn't."""
    y = np.zeros((4, N_CLASSES), dtype=np.float32)
    y[[0, 1], 0] = 1.0
    y[[0, 2], 1] = 1.0

    seed_a = np.full((4, N_CLASSES), np.nan)  # scores class 0 only
    seed_a[0, 0], seed_a[1, 0] = 0.9, 0.6
    seed_a[2, 0], seed_a[3, 0] = 0.4, 0.1     # AUROC(class 0) = 1.0

    seed_b = np.full((4, N_CLASSES), np.nan)  # scores class 1 only
    seed_b[0, 1], seed_b[2, 1] = 0.8, 0.5
    seed_b[1, 1], seed_b[3, 1] = 0.3, 0.2     # AUROC(class 1) = 1.0

    out = mean_over_seeds_auroc(y, np.stack([seed_a, seed_b]))
    # Each class was scored by exactly one seed -- no dilution by the other.
    assert out["1dAVb"] == pytest.approx(1.0)
    assert out["RBBB"] == pytest.approx(1.0)
    assert out["macro"] == pytest.approx(1.0)  # mean of the two seed macros


def test_all_seeds_scoring_nothing_gives_nan_not_a_fabricated_value():
    """The extreme of ragged coverage: no seed scored any of the given rows
    at all. That must come back NaN -- an undefined quantity -- never a
    fabricated number (0.5, 0.0, ...). Callers route a NaN class dict into
    "no shared scorable class" (``like_for_like_advantage``) and from there
    into a discarded bootstrap replicate, rather than reporting a value."""
    y = np.zeros((4, N_CLASSES), dtype=np.float32)
    y[[0, 1], 0] = 1.0
    empty = np.full((4, N_CLASSES), np.nan)

    out = mean_over_seeds_auroc(y, np.stack([empty, empty]))
    assert np.isnan(out["1dAVb"])
    assert np.isnan(out["macro"])
