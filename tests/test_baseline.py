import numpy as np

from ecgcontam.labels import CLASSES
from ecgcontam.models.baseline import train_baseline
from ecgcontam.probes.linear import probe_auroc


def test_returns_the_same_keys_as_the_probe():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(64, 12, 1000)).astype(np.float32)
    y = np.zeros((64, 6), np.float32); y[:32, 0] = 1.0
    out = train_baseline(sig, y, groups=np.arange(64), epochs=1, device="cpu")
    assert set(out) == set(CLASSES) | {"macro"}


def test_learns_an_injected_signal():
    rng = np.random.default_rng(1)
    sig = rng.normal(size=(128, 12, 1000)).astype(np.float32)
    y = np.zeros((128, 6), np.float32); y[:64, 0] = 1.0
    sig[:64] += 2.0                                     # trivially separable
    out = train_baseline(sig, y, groups=np.arange(128), epochs=5, device="cpu")
    assert out["1dAVb"] > 0.8


def test_key_set_matches_probe_auroc_exactly():
    """The paper's estimand subtracts probe_auroc's output from train_baseline's
    output elementwise, so the two dicts must be keyed identically -- not just
    each individually matching CLASSES + 'macro'."""
    rng = np.random.default_rng(2)
    n = 48
    sig = rng.normal(size=(n, 12, 200)).astype(np.float32)
    y = np.zeros((n, 6), np.float32); y[:n // 2, 0] = 1.0
    groups = np.arange(n)

    baseline_out = train_baseline(sig, y, groups=groups, epochs=1, device="cpu")
    probe_out = probe_auroc(rng.normal(size=(n, 8)).astype(np.float32), y, groups=groups)

    assert set(baseline_out) == set(probe_out)


def test_degenerate_column_returns_nan_not_crash_or_chance():
    """A label column that is all-negative has no AUROC. It must come back as
    nan (and be dropped from the macro mean), never crash and never silently
    read as 0.5."""
    rng = np.random.default_rng(3)
    n = 40
    sig = rng.normal(size=(n, 12, 200)).astype(np.float32)
    y = np.zeros((n, 6), np.float32)
    y[:n // 2, 0] = 1.0                                 # only class 0 is non-degenerate
    out = train_baseline(sig, y, groups=np.arange(n), epochs=1, device="cpu")

    for name in CLASSES[1:]:
        assert np.isnan(out[name])
        assert out[name] != 0.5
    assert not np.isnan(out["1dAVb"])
    assert not np.isnan(out["macro"])                   # macro excludes the nan columns


def test_split_never_places_a_patient_in_both_train_and_test(monkeypatch):
    """Mutation guard: catches GroupShuffleSplit -> (plain) ShuffleSplit, i.e.
    patient grouping silently lost.

    Wraps whatever class ``baseline.py`` actually binds as ``GroupShuffleSplit``
    and records the (train, test) split it produces, keyed against the group
    array passed in. With 20 patients contributing 5 records each, a splitter
    that ignores ``groups`` is all but certain to place some patient's records
    on both sides of the split; a true group split never does. This checks the
    splitting mechanism directly and can't pass by statistical accident.
    """
    import ecgcontam.models.baseline as baseline_module

    original_splitter_cls = baseline_module.GroupShuffleSplit
    captured = []

    class SpySplitter:
        def __init__(self, n_splits, test_size, random_state):
            self._inner = original_splitter_cls(
                n_splits=n_splits, test_size=test_size, random_state=random_state)

        def split(self, X, y=None, groups=None):
            groups_arr = np.asarray(groups)
            for train, test in self._inner.split(X, y, groups):
                captured.append((train, test, groups_arr))
                yield train, test

    monkeypatch.setattr(baseline_module, "GroupShuffleSplit", SpySplitter)

    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(20), 5)                # 20 patients, 5 records each
    n = len(groups)
    sig = rng.normal(size=(n, 12, 200)).astype(np.float32)
    y = np.zeros((n, 6), np.float32)
    y[groups % 2 == 0, 0] = 1.0

    train_baseline(sig, y, groups=groups, epochs=1, device="cpu")

    assert captured, "the splitter's .split() was never invoked"
    train_idx, test_idx, g = captured[0]
    train_groups = set(g[train_idx].tolist())
    test_groups = set(g[test_idx].tolist())
    assert train_groups.isdisjoint(test_groups), (
        "a patient's records appeared in both train and test -- "
        "grouping is not being respected"
    )
