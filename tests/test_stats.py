import pathlib

import numpy as np
import pytest

from ecgcontam.labels import CLASSES
from ecgcontam.scoring import mean_over_seeds_auroc, per_class_auroc
from ecgcontam.stats.bootstrap import (
    DatasetPredictions,
    bootstrap_ci,
    contamination_gap_ci,
    gap_from_predictions,
    paired_gap_ci,
)
from ecgcontam.stats.estimand import contamination_gap, like_for_like_advantage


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


# --- estimand-level patient bootstrap (the plan's publication variable) ------

N_CLASSES = len(CLASSES)


def _predictions(n_patients=30, records_per_patient=2, advantage=0.0, seed=0,
                 n_classes=N_CLASSES):
    """A DatasetPredictions whose probe arm beats its baseline arm by roughly
    `advantage` in AUROC.

    The prediction noise is drawn PER PATIENT and shared by that patient's
    records (plus negligible jitter), which is what real records-per-patient
    looks like: extra records from the same patient carry almost no extra
    information. A record-level bootstrap treats them as independent anyway --
    the error this design makes visible.

    ``baseline`` carries a single, fully-dense "seed" (shape
    ``(1, n, n_classes)``): with exactly one seed covering every record,
    ``scores("baseline")``'s mean-over-seeds reduces to that seed's own
    ``per_class_auroc`` exactly, so this fixture behaves identically to the
    pre-R19 single-matrix fixture for every test that does not care about
    seed aggregation specifically. Tests that DO care (mean-over-seeds vs.
    pooling, ragged coverage) build their own multi-seed baseline explicitly.
    """
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_patients), records_per_patient)
    n = len(groups)
    y = np.zeros((n, n_classes), np.float32)
    y[groups < n_patients // 2, 0] = 1.0
    signal = y[:, 0]
    per_patient_noise = rng.normal(scale=1.0, size=(2, n_patients))
    jitter = rng.normal(scale=1e-3, size=(2, n))
    baseline = signal * 1.0 + per_patient_noise[0][groups] + jitter[0]
    fm = signal * (1.0 + 6.0 * advantage) + per_patient_noise[1][groups] + jitter[1]

    def to_matrix(v):
        return np.column_stack([v] + [np.full(n, np.nan)] * (n_classes - 1))

    return DatasetPredictions(y=y, groups=groups,
                              fm=to_matrix(fm),
                              baseline=to_matrix(baseline)[np.newaxis])


def test_gap_ci_brackets_the_point_estimate():
    in_corpus = {"ptbxl": _predictions(advantage=0.15, seed=1)}
    held_out = {"code15": _predictions(advantage=0.0, seed=2)}

    out = contamination_gap_ci(in_corpus, held_out, b=200, seed=0)

    assert out["lo"] < out["point"] < out["hi"]
    assert out["point"] == pytest.approx(
        gap_from_predictions(in_corpus, held_out))


def test_gap_ci_point_equals_the_reported_gap_exactly():
    """The interval must be an interval on the number the paper reports, not on
    a differently-computed quantity."""
    in_corpus = {"ptbxl": _predictions(advantage=0.2, seed=3)}
    held_out = {"code15": _predictions(advantage=0.0, seed=4)}

    fm = {ds: per_class_auroc(dp.y, dp.fm) for ds, dp in
          {**in_corpus, **held_out}.items()}
    base = {ds: mean_over_seeds_auroc(dp.y, dp.baseline) for ds, dp in
            {**in_corpus, **held_out}.items()}
    expected = contamination_gap(
        {"ptbxl": like_for_like_advantage(fm["ptbxl"], base["ptbxl"])},
        {"code15": like_for_like_advantage(fm["code15"], base["code15"])})

    out = contamination_gap_ci(in_corpus, held_out, b=50, seed=0)
    assert out["point"] == pytest.approx(expected)


def test_gap_ci_resamples_patients_not_records():
    """Ten patients x 20 near-identical records must give a WIDER interval than
    200 one-record patients carrying the same information. A record-level
    bootstrap would give the narrow one in both cases, understating the width
    by pretending correlated records are independent.
    """
    clustered_in = _predictions(n_patients=10, records_per_patient=20,
                                advantage=0.15, seed=5)
    clustered_out = _predictions(n_patients=10, records_per_patient=20,
                                 advantage=0.0, seed=6)
    # Same records, but every record is now its own patient.
    def unclustered(dp):
        return DatasetPredictions(y=dp.y, groups=np.arange(len(dp.y)),
                                  fm=dp.fm, baseline=dp.baseline)

    wide = contamination_gap_ci({"a": clustered_in}, {"b": clustered_out},
                                b=300, seed=0)
    narrow = contamination_gap_ci({"a": unclustered(clustered_in)},
                                  {"b": unclustered(clustered_out)},
                                  b=300, seed=0)

    assert (wide["hi"] - wide["lo"]) > (narrow["hi"] - narrow["lo"])


def test_gap_ci_draws_whole_patients(monkeypatch):
    """Mutation guard: every draw must come from the unique patient ids, at the
    patient count -- not from record indices."""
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

    monkeypatch.setattr(bootstrap_module.np.random, "default_rng",
                        lambda seed=None: SpyGenerator(seed))

    dp_in = _predictions(n_patients=12, records_per_patient=4, advantage=0.2, seed=7)
    dp_out = _predictions(n_patients=12, records_per_patient=4, advantage=0.0, seed=8)
    contamination_gap_ci({"a": dp_in}, {"b": dp_out}, b=5, seed=0)

    assert calls, "rng.choice was never called"
    for drawn_from, size in calls:
        assert set(drawn_from.tolist()) == set(range(12)), (
            "resampled from something other than the unique patient ids")
        assert size == 12, "draw size is not the patient count -- record-level resampling"


def test_gap_ci_resamples_each_dataset_independently():
    """Datasets are separate populations; one pooled draw across them would be
    wrong. With different patient counts per dataset, each draw must match its
    own dataset's count."""
    import ecgcontam.stats.bootstrap as bootstrap_module

    sizes = []
    real_default_rng = np.random.default_rng

    class SpyGenerator:
        def __init__(self, seed):
            self._inner = real_default_rng(seed)

        def choice(self, a, size=None, replace=True):
            sizes.append(size)
            return self._inner.choice(a, size=size, replace=replace)

        def __getattr__(self, item):
            return getattr(self._inner, item)

    import pytest as _pytest
    monkeypatch = _pytest.MonkeyPatch()
    monkeypatch.setattr(bootstrap_module.np.random, "default_rng",
                        lambda seed=None: SpyGenerator(seed))
    try:
        contamination_gap_ci(
            {"a": _predictions(n_patients=10, advantage=0.2, seed=9)},
            {"b": _predictions(n_patients=16, advantage=0.0, seed=10)},
            b=3, seed=0)
    finally:
        monkeypatch.undo()

    assert sorted(set(sizes)) == [10, 16], sizes


def test_gap_ci_reports_the_pre_registered_null_rule():
    """Spec section 6: if the CI covers zero, the paper reports the null."""
    same = {"a": _predictions(advantage=0.0, seed=11)}
    other = {"b": _predictions(advantage=0.0, seed=12)}

    out = contamination_gap_ci(same, other, b=300, seed=0)

    assert out["covers_zero"] is (out["lo"] <= 0.0 <= out["hi"])
    assert out["covers_zero"], "two equivalent arms should not exclude zero"


def test_gap_ci_reports_b_and_the_replicate_count():
    out = contamination_gap_ci({"a": _predictions(advantage=0.1, seed=13)},
                               {"b": _predictions(advantage=0.0, seed=14)},
                               b=100, seed=0)
    assert out["b"] == 100
    assert out["valid_replicates"] <= 100
    assert out["level"] == 0.95


def test_gap_ci_is_reproducible_under_a_fixed_seed():
    args = ({"a": _predictions(advantage=0.1, seed=15)},
            {"b": _predictions(advantage=0.0, seed=16)})
    assert contamination_gap_ci(*args, b=50, seed=3) == \
           contamination_gap_ci(*args, b=50, seed=3)


def test_gap_ci_raises_rather_than_report_a_mostly_undefined_interval():
    """A dataset so small that most resamples leave no class scorable in both
    arms cannot support an honest interval."""
    tiny = _predictions(n_patients=4, records_per_patient=1, advantage=0.0, seed=17)
    with pytest.raises(ValueError, match="replicates"):
        contamination_gap_ci({"a": tiny}, {"b": tiny}, b=50, seed=0,
                             min_valid_fraction=1.01)


def test_gap_ci_refuses_an_empty_partition():
    with pytest.raises(ValueError, match="non-empty"):
        contamination_gap_ci({}, {"b": _predictions(seed=18)}, b=10)


def test_dataset_predictions_rejects_misaligned_arrays():
    dp = _predictions(n_patients=5, records_per_patient=2, seed=19)
    with pytest.raises(ValueError, match="aligned"):
        DatasetPredictions(y=dp.y, groups=dp.groups[:-1], fm=dp.fm,
                           baseline=dp.baseline)


def test_bootstrap_module_imports_no_estimator():
    """The controller ruling's whole point: resample cached predictions, never
    refit. 2,000 replicates x 7 datasets x 2 arms of refitting would be
    unaffordable, so the bootstrap path must not be able to fit anything --
    checked on its import lines, which is what would have to change first."""
    import ecgcontam.stats.bootstrap as bootstrap_module
    imports = [line for line in pathlib.Path(bootstrap_module.__file__)
               .read_text().splitlines()
               if line.startswith(("import ", "from "))]
    joined = "\n".join(imports)
    for forbidden in ("train_baseline", "probe_auroc", "sklearn.linear_model",
                      "torch"):
        assert forbidden not in joined, (
            f"the bootstrap module imports {forbidden} -- replicates must "
            f"re-score cached predictions, not refit.\n{joined}")


# --- R19: mean-over-seeds baseline aggregation, re-verified at the CI level --

def test_contamination_gap_ci_never_calls_logistic_regression_fit(monkeypatch):
    """Dynamic no-refit guard (reviewer requirement): instrument
    ``LogisticRegression.fit`` directly and confirm it is never called across
    every bootstrap replicate -- a stronger check than the static import scan
    above, since it would also catch a refit reached through some import
    ``test_bootstrap_module_imports_no_estimator`` doesn't scan for. b=2000
    matches the reviewer's own instrumentation run, which found zero calls."""
    from sklearn.linear_model import LogisticRegression

    calls = []
    original_fit = LogisticRegression.fit

    def spy_fit(self, *args, **kwargs):
        calls.append(1)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", spy_fit)

    in_corpus = {"a": _predictions(advantage=0.15, seed=33)}
    held_out = {"b": _predictions(advantage=0.0, seed=34)}
    contamination_gap_ci(in_corpus, held_out, b=2000, seed=0)

    assert calls == [], (
        f"LogisticRegression.fit was called {len(calls)} times across 2000 "
        "bootstrap replicates -- the bootstrap must re-score cached "
        "predictions, never refit")


def _ragged_predictions(n_patients=12, records_per_patient=3, advantage=0.15, seed=30):
    """A DatasetPredictions whose baseline has 3 seeds, each covering only a
    DIFFERENT third of the patients -- ragged like real ``train_baseline``
    seeds, each of which holds out its own independent 20%
    ``GroupShuffleSplit`` slice, so a record can be covered by 0 to (nearly)
    all seeds. Exaggerated to one-third-each so that a bootstrap draw of this
    small a patient pool is very likely to miss at least one seed entirely.
    """
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_patients), records_per_patient)
    n = len(groups)
    y = np.zeros((n, N_CLASSES), np.float32)
    y[groups < n_patients // 2, 0] = 1.0
    signal = y[:, 0]
    per_patient_noise = rng.normal(scale=1.0, size=(2, n_patients))
    jitter = rng.normal(scale=1e-3, size=(2, n))
    fm_v = signal * (1.0 + 6.0 * advantage) + per_patient_noise[1][groups] + jitter[1]
    base_v = signal * 1.0 + per_patient_noise[0][groups] + jitter[0]

    def to_matrix(v):
        return np.column_stack([v] + [np.full(n, np.nan)] * (N_CLASSES - 1))

    n_seeds = 3
    baseline = np.full((n_seeds, n, N_CLASSES), np.nan)
    patient_seed = np.arange(n_patients) % n_seeds
    for s in range(n_seeds):
        rows = np.isin(groups, np.flatnonzero(patient_seed == s))
        baseline[s, rows, 0] = base_v[rows]

    return DatasetPredictions(y=y, groups=groups, fm=to_matrix(fm_v), baseline=baseline)


def test_gap_ci_handles_ragged_seed_coverage_without_crashing_or_faking_a_value():
    """Some seeds contribute to some bootstrap replicates and not others (a
    replicate can easily draw only patients a given seed never held out).
    That must not crash, and the point estimate -- which uses every patient,
    so every seed contributes -- must still equal mean-over-seeds computed
    directly from the cached predictions, never a value quietly built from
    whichever seed happened to be non-empty."""
    in_corpus = {"a": _ragged_predictions(advantage=0.2, seed=31)}
    held_out = {"b": _ragged_predictions(advantage=0.0, seed=32)}

    out = contamination_gap_ci(in_corpus, held_out, b=300, seed=0)

    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["valid_replicates"] > 0
    assert out["point"] == pytest.approx(gap_from_predictions(in_corpus, held_out))


# --------------------------------------------------------------------------
# The paired interval on gap - gap_placebo.
#
# That difference is the comparator-free quantity this project's claims are
# about, and it was reported everywhere as a bare point estimate. Putting an
# interval on it is only sound if the two arms are differenced WITHIN each
# replicate; the tests below are about the two ways that could go wrong --
# pairing arms that drew different patients, and pretending the arms are
# independent.
# --------------------------------------------------------------------------

def _arms(advantage_real, advantage_placebo):
    """One real arm and one placebo, sharing datasets, patients and seed.

    Only the ``fm`` matrix differs between them, which is exactly how the real
    pipeline differs: the placebo swaps the encoder and reuses its partner's
    comparator predictions.
    """
    in_real = {"ptbxl": _predictions(advantage=advantage_real, seed=1),
               "chapman": _predictions(advantage=advantage_real, seed=3)}
    out_real = {"code15": _predictions(advantage=0.0, seed=2)}
    in_plac = {"ptbxl": _predictions(advantage=advantage_placebo, seed=1),
               "chapman": _predictions(advantage=advantage_placebo, seed=3)}
    out_plac = {"code15": _predictions(advantage=0.0, seed=2)}
    return (in_real, out_real), (in_plac, out_plac)


def test_paired_interval_is_far_tighter_than_subtracting_endpoints():
    """The reason this function exists rather than a subtraction.

    Both arms are scored on the same resampled patients, so their gaps move
    together. Differencing the intervals' endpoints assumes independence and
    inflates the width; pairing within replicate does not.
    """
    (ir, orr), (ip, op) = _arms(0.15, 0.12)
    real = contamination_gap_ci(ir, orr, b=300, seed=0, keep_replicates=True)
    plac = contamination_gap_ci(ip, op, b=300, seed=0, keep_replicates=True)

    paired = paired_gap_ci(real, plac)
    naive = (real["hi"] - plac["lo"]) - (real["lo"] - plac["hi"])
    assert paired["hi"] - paired["lo"] < 0.5 * naive, (
        f"paired width {paired['hi'] - paired['lo']:.4f} is not meaningfully "
        f"tighter than the independence-assuming {naive:.4f}; if that ever "
        f"becomes true the correlation this method relies on has gone")
    assert paired["point"] == pytest.approx(real["point"] - plac["point"])
    assert paired["lo"] < paired["point"] < paired["hi"]


def test_arms_that_drew_different_patients_are_refused():
    """The silent corruption: two arms over different dataset sets, or
    different patients, whose replicate k has nothing to do with each other.
    Differencing them would produce a confident interval around noise."""
    (ir, orr), _ = _arms(0.15, 0.12)
    real = contamination_gap_ci(ir, orr, b=120, seed=0, keep_replicates=True)
    other = contamination_gap_ci({"ptbxl": ir["ptbxl"]}, orr,
                                 b=120, seed=0, keep_replicates=True)
    assert real["draw_fingerprint"] != other["draw_fingerprint"]
    with pytest.raises(ValueError, match="different patient draws"):
        paired_gap_ci(real, other)


def test_a_different_seed_is_refused_even_at_the_same_datasets():
    (ir, orr), _ = _arms(0.15, 0.12)
    a = contamination_gap_ci(ir, orr, b=120, seed=0, keep_replicates=True)
    b = contamination_gap_ci(ir, orr, b=120, seed=7, keep_replicates=True)
    with pytest.raises(ValueError, match="different patient draws"):
        paired_gap_ci(a, b)


def test_an_interval_without_replicates_cannot_be_paired():
    (ir, orr), (ip, op) = _arms(0.15, 0.12)
    real = contamination_gap_ci(ir, orr, b=120, seed=0)
    plac = contamination_gap_ci(ip, op, b=120, seed=0, keep_replicates=True)
    assert "replicates" not in real, "replicates must stay opt-in"
    with pytest.raises(KeyError, match="carries no replicates"):
        paired_gap_ci(real, plac)


def test_keeping_replicates_changes_nothing_about_the_interval():
    """The option must be observationally inert -- an artifact recomputed with
    it on has to report the same numbers as the one already committed."""
    (ir, orr), _ = _arms(0.15, 0.12)
    plain = contamination_gap_ci(ir, orr, b=200, seed=0)
    kept = contamination_gap_ci(ir, orr, b=200, seed=0, keep_replicates=True)
    for key in ("point", "lo", "hi", "b", "valid_replicates", "covers_zero"):
        assert plain[key] == kept[key], key


def test_replicate_indices_stay_aligned_across_discards():
    """A discarded replicate is stored as None rather than dropped, so index k
    means the same draw in both arms. Dropping it instead would shift every
    later replicate and pair arm A's draw k against arm B's draw k+1."""
    (ir, orr), _ = _arms(0.15, 0.12)
    out = contamination_gap_ci(ir, orr, b=150, seed=0, keep_replicates=True)
    assert len(out["replicates"]) == 150
    assert sum(1 for v in out["replicates"] if v is not None) == \
        out["valid_replicates"]


def test_the_paired_point_estimate_is_the_algebraic_difference():
    """gap - gap_placebo must be exactly the two points' difference, not a
    bootstrap mean -- the identity the paper derives is about the estimates,
    and a resampled centre would quietly break it."""
    (ir, orr), (ip, op) = _arms(0.20, 0.05)
    real = contamination_gap_ci(ir, orr, b=200, seed=0, keep_replicates=True)
    plac = contamination_gap_ci(ip, op, b=200, seed=0, keep_replicates=True)
    paired = paired_gap_ci(real, plac)
    assert paired["point"] == real["point"] - plac["point"]
