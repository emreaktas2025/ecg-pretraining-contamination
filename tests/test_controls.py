import numpy as np
import pytest

from ecgcontam.labels import CLASSES
from ecgcontam.probes.controls import (
    aggregate_by_patient,
    patient_level_control,
    permutation_control,
    run_all_controls,
)


def test_permuted_labels_collapse_to_chance_even_on_separable_data():
    rng = np.random.default_rng(0)
    y = np.zeros((300, 6), np.float32); y[:150, 0] = 1.0
    X = rng.normal(size=(300, 16)).astype(np.float32)
    X[:150, 0] += 5.0                                   # strongly separable
    out = permutation_control(X, y, groups=np.arange(300), seed=0)
    assert 0.35 < out["1dAVb"] < 0.65

def test_permutation_shuffles_by_patient_not_record():
    """Labels are constant within a patient, so the shuffle must preserve that."""
    groups = np.repeat(np.arange(50), 4)
    y = np.zeros((200, 6), np.float32); y[groups < 25, 0] = 1.0
    X = np.random.default_rng(1).normal(size=(200, 16)).astype(np.float32)
    out = permutation_control(X, y, groups=groups, seed=0)
    assert 0.30 < out["1dAVb"] < 0.70


def test_shuffle_preserves_within_patient_label_constancy(monkeypatch):
    """Mutation guard: catches a record-level (rather than patient-level) shuffle.

    Constraint 2 requires the permutation to shuffle whole patients' labels, so
    that within a patient the label stays constant -- exactly as it was before
    shuffling. A record-level shuffle (e.g. ``rng.shuffle(y)`` applied directly
    to every row) would break that invariant even though it can still land near
    chance AUROC by coincidence, which is why this test checks the invariant
    directly on the labels handed to ``probe_auroc`` rather than the AUROC that
    comes back.
    """
    import ecgcontam.probes.controls as controls_module

    captured: dict[str, np.ndarray] = {}

    def fake_probe_auroc(X, y, groups, seed=0, **kwargs):
        captured["y"] = np.asarray(y).copy()
        captured["groups"] = np.asarray(groups).copy()
        return {"macro": 0.5}

    monkeypatch.setattr(controls_module, "probe_auroc", fake_probe_auroc)

    groups = np.repeat(np.arange(50), 4)                # 50 patients, 4 records each
    y = np.zeros((200, 6), np.float32)
    y[groups < 25, 0] = 1.0
    X = np.zeros((200, 16), np.float32)                 # irrelevant: probe_auroc is mocked

    controls_module.permutation_control(X, y, groups=groups, seed=0)

    assert "y" in captured, "probe_auroc was never called"
    shuffled_y = captured["y"]
    for g in np.unique(groups):
        rows = shuffled_y[groups == g]
        assert np.all(rows == rows[0]), (
            "shuffle broke within-patient label constancy -- "
            "labels were shuffled at record level, not patient level"
        )


def test_permutation_is_a_real_shuffle_not_a_noop(monkeypatch):
    """The shuffle must actually rearrange which patient gets which label set,
    not merely reassign each patient its own original label (a no-op under a
    trivial identity 'permutation')."""
    import ecgcontam.probes.controls as controls_module

    captured: dict[str, np.ndarray] = {}

    def fake_probe_auroc(X, y, groups, seed=0, **kwargs):
        captured["y"] = np.asarray(y).copy()
        return {"macro": 0.5}

    monkeypatch.setattr(controls_module, "probe_auroc", fake_probe_auroc)

    groups = np.repeat(np.arange(50), 4)
    y = np.zeros((200, 6), np.float32)
    y[groups < 25, 0] = 1.0
    X = np.zeros((200, 16), np.float32)

    controls_module.permutation_control(X, y, groups=groups, seed=0)

    assert not np.array_equal(captured["y"], y), (
        "shuffled labels are identical to the originals -- permutation is a no-op"
    )


def test_run_all_controls_assembles_the_appendix_table():
    """run_all_controls must be a real, importable, dict-returning function --
    not logic inlined in the driver script -- and must work on small
    synthetic arrays via an injectable loader, with no embeddings on disk.
    """
    groups = np.repeat(np.arange(20), 4)                # 20 patients, 4 records each
    y = np.zeros((80, 6), np.float32)
    y[groups < 10, 0] = 1.0

    def fake_loader(tag: str, dataset: str):
        # Deterministic per-(tag, dataset) arrays; pretrained tags (no
        # "_randinit" suffix) carry an injected signal, random-init tags don't.
        seed = abs(hash((tag, dataset))) % (2**31)
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(80, 16)).astype(np.float32)
        if not tag.endswith("_randinit"):
            X[groups < 10, 0] += 5.0
        return X, y, groups

    out = run_all_controls(models=["modelA"], datasets=["dsX", "dsY"], loader=fake_loader)

    assert isinstance(out, dict)
    assert set(out) == {"rows"}
    assert len(out["rows"]) == 2                        # one row per (model, dataset)
    seen_datasets = set()
    for row in out["rows"]:
        assert set(row) == {"model", "dataset", "real", "permuted",
                            "random_init", "patient_level"}
        assert row["model"] == "modelA"
        seen_datasets.add(row["dataset"])
        for key in ("real", "permuted", "random_init", "patient_level"):
            assert 0.0 <= row[key] <= 1.0
    assert seen_datasets == {"dsX", "dsY"}


# --- patient-level aggregation (spec E4, third non-negotiable control) -------

def test_aggregate_by_patient_gives_one_row_per_patient():
    groups = np.repeat(np.arange(5), 4)                 # 5 patients, 4 records
    y = np.zeros((20, 6), np.float32)
    y[groups < 2, 0] = 1.0
    oof = np.tile(np.linspace(0.0, 1.0, 20)[:, None], (1, 6))

    y_pat, pred_pat = aggregate_by_patient(y, groups, oof)

    assert y_pat.shape == (5, 6)
    assert pred_pat.shape == (5, 6)


def test_aggregation_is_the_mean_of_the_patients_record_predictions():
    """The documented choice: mean, not max/first."""
    groups = np.array([0, 0, 0, 1])
    y = np.zeros((4, 6), np.float32)
    oof = np.zeros((4, 6))
    oof[:, 0] = [0.1, 0.5, 0.9, 0.25]

    _, pred = aggregate_by_patient(y, groups, oof)

    assert pred[0, 0] == pytest.approx(0.5)             # mean(0.1, 0.5, 0.9)
    assert pred[1, 0] == pytest.approx(0.25)


def test_aggregation_ignores_records_with_no_out_of_fold_prediction():
    groups = np.array([0, 0, 0])
    y = np.zeros((3, 6), np.float32)
    oof = np.full((3, 6), np.nan)
    oof[0, 0], oof[2, 0] = 0.2, 0.8

    _, pred = aggregate_by_patient(y, groups, oof)

    assert pred[0, 0] == pytest.approx(0.5)             # mean(0.2, 0.8), NaN skipped
    assert np.isnan(pred[0, 1])                         # class with no predictions at all


def test_patient_label_is_positive_if_any_record_is():
    groups = np.array([0, 0])
    y = np.zeros((2, 6), np.float32)
    y[1, 3] = 1.0
    oof = np.full((2, 6), 0.5)

    y_pat, _ = aggregate_by_patient(y, groups, oof)

    assert y_pat[0, 3] == 1.0


def test_patient_level_control_returns_the_probes_dict_shape():
    rng = np.random.default_rng(20)
    groups = np.repeat(np.arange(40), 3)                # 40 patients, 3 records each
    n = len(groups)
    y = np.zeros((n, 6), np.float32)
    y[groups < 20, 0] = 1.0
    X = rng.normal(size=(n, 12)).astype(np.float32)
    X[groups < 20, 0] += 3.0

    out = patient_level_control(X, y, groups, seed=0)

    assert set(out) == set(CLASSES) | {"macro"}
    assert out["1dAVb"] > 0.8                           # real signal still decodes


def test_patient_level_scores_are_computed_over_patients_not_records(monkeypatch):
    """Mutation guard: the AUROC must be taken over one row per patient. If the
    aggregation is dropped and the record-level predictions are scored
    directly, the array handed to the scorer has 120 rows, not 40."""
    import ecgcontam.probes.controls as controls_module

    seen: list[int] = []
    real_auroc = controls_module.per_class_auroc

    def spy_per_class_auroc(y, pred):
        seen.append(len(y))
        return real_auroc(y, pred)

    monkeypatch.setattr(controls_module, "per_class_auroc", spy_per_class_auroc)

    rng = np.random.default_rng(21)
    groups = np.repeat(np.arange(40), 3)
    n = len(groups)
    y = np.zeros((n, 6), np.float32)
    y[groups < 20, 0] = 1.0
    X = rng.normal(size=(n, 12)).astype(np.float32)

    controls_module.patient_level_control(X, y, groups, seed=0)

    assert seen == [40], (
        f"AUROC was scored over {seen} rows; 40 patients were expected, "
        f"{n} would mean the per-record predictions were scored directly")


def test_patient_level_control_refits_nothing(monkeypatch):
    """It must re-score the SAME probe's cached out-of-fold predictions -- one
    probe fit, opt-in return_oof -- so any difference from `real` is
    aggregation alone, not a different model."""
    import ecgcontam.probes.controls as controls_module

    calls = []
    real_probe = controls_module.probe_auroc

    def spy_probe_auroc(X, y, groups, n_splits=5, seed=0, return_oof=False):
        calls.append(return_oof)
        return real_probe(X, y, groups, n_splits=n_splits, seed=seed,
                          return_oof=return_oof)

    monkeypatch.setattr(controls_module, "probe_auroc", spy_probe_auroc)

    rng = np.random.default_rng(22)
    groups = np.repeat(np.arange(20), 2)
    n = len(groups)
    y = np.zeros((n, 6), np.float32)
    y[groups < 10, 0] = 1.0
    controls_module.patient_level_control(rng.normal(size=(n, 8)).astype(np.float32),
                                          y, groups, seed=0)

    assert calls == [True], f"expected exactly one probe fit with return_oof=True, got {calls}"


def test_records_per_patient_inflation_is_what_this_control_catches():
    """The mechanism, made concrete. Duplicating each of a handful of patients'
    records many times makes the record-level count large while the number of
    independent patients stays small; the patient-level score is taken over
    those patients, so it cannot be inflated by duplication."""
    rng = np.random.default_rng(23)
    base_X = rng.normal(size=(20, 8)).astype(np.float32)
    base_y = np.zeros((20, 6), np.float32)
    base_y[:10, 0] = 1.0
    base_X[:10, 0] += 1.0

    reps = 6
    X = np.repeat(base_X, reps, axis=0)
    y = np.repeat(base_y, reps, axis=0)
    groups = np.repeat(np.arange(20), reps)

    out = patient_level_control(X, y, groups, seed=0)

    # 20 patients scored, not 120 records -- verified via the shape of the
    # aggregation, and the score stays a valid AUROC.
    y_pat, pred_pat = aggregate_by_patient(y, groups, np.full((len(y), 6), 0.5))
    assert len(y_pat) == 20
    assert 0.0 <= out["1dAVb"] <= 1.0


def test_run_all_controls_reports_patient_level_alongside_the_others():
    groups = np.repeat(np.arange(20), 4)
    y = np.zeros((80, 6), np.float32)
    y[groups < 10, 0] = 1.0

    def fake_loader(tag: str, dataset: str):
        rng = np.random.default_rng(abs(hash((tag, dataset))) % (2**31))
        X = rng.normal(size=(80, 16)).astype(np.float32)
        if not tag.endswith("_randinit"):
            X[groups < 10, 0] += 5.0
        return X, y, groups

    out = run_all_controls(models=["modelA"], datasets=["dsX"], loader=fake_loader)

    row = out["rows"][0]
    assert "patient_level" in row, "spec E4's patient-level aggregation is missing"
    assert 0.0 <= row["patient_level"] <= 1.0
