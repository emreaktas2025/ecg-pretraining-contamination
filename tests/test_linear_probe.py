import numpy as np, pytest
from ecgcontam.labels import CLASSES
from ecgcontam.probes.linear import probe_auroc


def test_learnable_signal_scores_above_chance():
    rng = np.random.default_rng(0)
    y = np.zeros((400, 6), np.float32); y[:200, 0] = 1.0
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X[:200, 0] += 3.0                                   # class 0 is linearly separable
    out = probe_auroc(X, y, groups=np.arange(400))
    assert out["1dAVb"] > 0.9
    assert set(out) == set(CLASSES) | {"macro"}

def test_pure_noise_scores_near_chance():
    rng = np.random.default_rng(1)
    y = (rng.random((300, 6)) > 0.5).astype(np.float32)
    X = rng.normal(size=(300, 16)).astype(np.float32)
    assert 0.35 < probe_auroc(X, y, groups=np.arange(300))["macro"] < 0.65

def test_no_patient_spans_train_and_test():
    """A patient duplicated with a memorizable feature must not score high."""
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(100), 4)               # 4 records per patient
    y = np.zeros((400, 6), np.float32)
    y[groups % 2 == 0, 0] = 1.0
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X[:, 5] = groups                                    # patient id leaked as a feature
    out = probe_auroc(X, y, groups=groups)
    assert out["1dAVb"] < 0.99                          # grouping blunts the leak

def test_single_class_column_is_skipped_not_crashed():
    rng = np.random.default_rng(3)
    y = np.zeros((100, 6), np.float32)                  # every class all-negative
    out = probe_auroc(rng.normal(size=(100, 16)).astype(np.float32), y,
                      groups=np.arange(100))
    assert np.isnan(out["macro"])


def test_folds_never_split_a_patient_between_train_and_test(monkeypatch):
    """Mutation guard: catches GroupKFold -> KFold (patient grouping lost).

    Wraps whatever class ``linear.py`` actually binds as ``GroupKFold`` and
    records every (train, test) split it produces, keyed against the group
    array passed in. If the module still uses a real GroupKFold, no group id
    can appear on both sides of any fold. If it has been swapped for a plain
    KFold, group ids will straddle folds and this assertion fails -- unlike
    an AUROC-threshold test, this checks the splitting mechanism directly and
    can't pass by statistical accident.
    """
    import ecgcontam.probes.linear as linear_module

    original_splitter_cls = linear_module.GroupKFold
    captured = []

    class SpySplitter:
        def __init__(self, n_splits):
            self._inner = original_splitter_cls(n_splits=n_splits)

        def split(self, X, y=None, groups=None):
            groups_arr = np.asarray(groups)
            for train, test in self._inner.split(X, y, groups):
                captured.append((train, test, groups_arr))
                yield train, test

    monkeypatch.setattr(linear_module, "GroupKFold", SpySplitter)

    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(30), 5)                # 30 patients, 5 records each
    n = len(groups)
    y = np.zeros((n, 6), np.float32)
    y[groups % 2 == 0, 0] = 1.0
    X = rng.normal(size=(n, 16)).astype(np.float32)

    probe_auroc(X, y, groups=groups, n_splits=5)

    assert captured, "the splitter's .split() was never invoked"
    for train_idx, test_idx, g in captured:
        train_groups = set(g[train_idx].tolist())
        test_groups = set(g[test_idx].tolist())
        assert train_groups.isdisjoint(test_groups), (
            "a patient's records appeared in both train and test -- "
            "grouping is not being respected"
        )
