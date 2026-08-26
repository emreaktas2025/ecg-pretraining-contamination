import numpy as np
import pytest
from ecgcontam.stats.bootstrap import bootstrap_ci
from ecgcontam.stats.estimand import contamination_gap

def test_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    values = rng.normal(loc=0.5, scale=0.1, size=500)
    point, lo, hi = bootstrap_ci(values, np.arange(500), np.mean, b=200)
    assert lo < point < hi
    assert abs(point - 0.5) < 0.05

def test_resampling_is_by_patient_not_record():
    """Ten patients x 50 identical records must give a wider CI than 500 distinct ones."""
    rng = np.random.default_rng(1)
    per_patient = rng.normal(size=10)
    clustered = np.repeat(per_patient, 50)
    groups = np.repeat(np.arange(10), 50)
    _, lo_c, hi_c = bootstrap_ci(clustered, groups, np.mean, b=500)
    _, lo_i, hi_i = bootstrap_ci(clustered, np.arange(500), np.mean, b=500)
    assert (hi_c - lo_c) > (hi_i - lo_i)

def test_seed_makes_it_reproducible():
    v = np.random.default_rng(2).normal(size=100)
    assert bootstrap_ci(v, np.arange(100), np.mean, b=100, seed=7) == \
           bootstrap_ci(v, np.arange(100), np.mean, b=100, seed=7)

def test_gap_is_positive_when_in_corpus_advantage_is_larger():
    # Advantage over baseline: +0.10 in-corpus, +0.02 held-out -> gap +0.08
    assert abs(contamination_gap({"ptbxl": 0.10}, {"code15": 0.02}) - 0.08) < 1e-9

def test_gap_is_zero_when_advantages_match():
    assert abs(contamination_gap({"a": 0.05, "b": 0.05}, {"c": 0.05})) < 1e-9


def test_bootstrap_draws_whole_groups_not_individual_indices(monkeypatch):
    """Mutation guard: catches resampling records instead of patients.

    Spies on the RNG's ``choice`` call to confirm it is drawn from the unique
    group ids (size == number of patients), not from record-level indices
    (size == number of rows). If the implementation is changed to resample
    records directly, this call either disappears or is invoked with the
    wrong population size, and the assertion below fails.
    """
    import ecgcontam.stats.bootstrap as bootstrap_module

    calls = []
    real_default_rng = np.random.default_rng

    class SpyGenerator:
        def __init__(self, seed):
            self._inner = real_default_rng(seed)

        def choice(self, a, size=None, replace=True):
            calls.append((np.asarray(a).copy(), size))
            return self._inner.choice(a, size=size, replace=replace)

        def __getattr__(self, item):
            return getattr(self._inner, item)

    monkeypatch.setattr(
        bootstrap_module.np.random, "default_rng",
        lambda seed=None: SpyGenerator(seed),
    )

    groups = np.repeat(np.arange(7), 5)                 # 7 patients, 35 records
    values = np.random.default_rng(3).normal(size=35)
    bootstrap_ci(values, groups, np.mean, b=10, seed=1)

    assert calls, "rng.choice was never called"
    unique_groups = set(np.unique(groups).tolist())
    for drawn_from, size in calls:
        assert set(drawn_from.tolist()) == unique_groups, (
            "rng.choice was drawn from something other than the unique "
            "patient/group ids -- resampling is not patient-level"
        )
        assert size == len(unique_groups), (
            "rng.choice size did not match the patient count -- looks like "
            "record-level resampling"
        )


def test_gap_sign_is_not_flipped_on_asymmetric_inputs():
    """Mutation guard: catches contamination_gap operands being swapped."""
    gap = contamination_gap({"a": 0.30}, {"b": 0.05})
    assert gap > 0
    assert abs(gap - 0.25) < 1e-9


def test_gap_raises_on_empty_in_corpus():
    with pytest.raises(ValueError):
        contamination_gap({}, {"code15": 0.02})


def test_gap_raises_on_empty_held_out():
    with pytest.raises(ValueError):
        contamination_gap({"ptbxl": 0.10}, {})
