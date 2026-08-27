import numpy as np
from ecgcontam.probes.controls import permutation_control, run_all_controls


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
        assert set(row) == {"model", "dataset", "real", "permuted", "random_init"}
        assert row["model"] == "modelA"
        seen_datasets.add(row["dataset"])
        for key in ("real", "permuted", "random_init"):
            assert 0.0 <= row[key] <= 1.0
    assert seen_datasets == {"dsX", "dsY"}
