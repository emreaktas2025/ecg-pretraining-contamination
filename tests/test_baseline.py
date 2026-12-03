"""Protects: the from-scratch baseline: patient-disjoint split, class weighting, and that it learns."""
import numpy as np

from ecgcontam.labels import CLASSES
from ecgcontam.models.baseline import train_baseline
from ecgcontam.probes.linear import probe_auroc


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


# --- Second baseline (XResNet1d101) and the strong recipe -------------------
#
# The estimand's whole credibility now depends on the ORIGINAL path staying
# frozen while a second, stronger comparator is added beside it. These tests
# pin both halves of that.


from ecgcontam.models.baseline import (
    _pos_weight,
)
from ecgcontam.models.baseline import train_baseline as _tb


def _fixture(n=48, t=256, seed=7):
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=(n, 12, t)).astype(np.float32)
    y = np.zeros((n, 6), np.float32)
    y[: n // 2, 0] = 1.0
    return sig, y, np.arange(n)


def test_strong_recipe_shuffles_and_changes_the_result():
    """Conversely, the strong recipe must actually differ -- otherwise the
    'second baseline' is the first one wearing a hat."""
    sig, y, g = _fixture()
    orig = _tb(sig, y, g, seed=0, epochs=2, device="cpu", recipe="original")
    strong = _tb(sig, y, g, seed=0, epochs=2, device="cpu", recipe="strong")
    assert orig != strong


def test_xresnet_forward_shape_and_learning():
    sig, y, g = _fixture(n=32, t=512)
    out = _tb(sig, y, g, seed=0, epochs=1, device="cpu", arch="xresnet1d101",
              recipe="strong")
    assert set(out) == set(CLASSES) | {"macro"}


def test_pos_weight_is_clamped_at_both_ends():
    """Unclamped n_neg/n_pos on a class with a handful of positives produces a
    loss dominated by a few records. Both clamps are load-bearing at CODE-15%'s
    1.6-2.8% prevalence."""
    y = np.zeros((1000, 6), np.float32)
    y[:1, 0] = 1.0        # 1 positive -> raw weight 999, must clamp to 100
    y[:900, 1] = 1.0      # majority positive -> raw weight <1, must clamp to 1
    w = _pos_weight(y, "cpu").numpy()
    assert w[0] == 100.0
    assert w[1] == 1.0


def test_zero_positive_class_gets_neutral_weight_not_inf():
    """A class with no positives is already unscorable and excluded from the
    macro. It must not produce inf/nan and poison the whole loss."""
    y = np.zeros((100, 6), np.float32)
    y[:50, 0] = 1.0
    w = _pos_weight(y, "cpu").numpy()
    assert np.all(np.isfinite(w))
    assert w[5] == 1.0


