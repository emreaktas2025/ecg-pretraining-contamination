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


# --- Second baseline (XResNet1d101) and the strong recipe -------------------
#
# The estimand's whole credibility now depends on the ORIGINAL path staying
# frozen while a second, stronger comparator is added beside it. These tests
# pin both halves of that.

import pytest
import torch

from ecgcontam.models.baseline import (
    ARCHITECTURES,
    SmallResNet1d,
    XResNet1d101,
    _pos_weight,
)
from ecgcontam.models.baseline import train_baseline as _tb


def _fixture(n=48, t=256, seed=7):
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=(n, 12, t)).astype(np.float32)
    y = np.zeros((n, 6), np.float32)
    y[: n // 2, 0] = 1.0
    return sig, y, np.arange(n)


def test_original_path_is_bit_identical_to_the_pre_change_defaults():
    """THE regression guard. results/e2/probes.json was produced by the old
    two-argument loop; if adding arch/recipe perturbed the default path by so
    much as a shuffle, every committed number would silently stop being
    reproducible. Two calls with the same seed must agree exactly, and the
    defaults must still be (small, original)."""
    sig, y, g = _fixture()
    a, oof_a = _tb(sig, y, g, seed=0, epochs=2, device="cpu", return_oof=True)
    b, oof_b = _tb(sig, y, g, seed=0, epochs=2, device="cpu", return_oof=True,
                   arch="small", recipe="original")
    # nan == nan is False, and a degenerate class legitimately scores nan here,
    # so compare nan-aware rather than with dict ==.
    assert set(a) == set(b)
    for k in a:
        assert (a[k] == b[k]) or (np.isnan(a[k]) and np.isnan(b[k])), k
    np.testing.assert_array_equal(np.nan_to_num(oof_a, nan=-999.0),
                                  np.nan_to_num(oof_b, nan=-999.0))


def test_original_recipe_really_does_not_shuffle():
    """The unshuffled fixed order is a DEFECT we are deliberately preserving on
    the original path (so the committed numbers stay reproducible), not an
    oversight. If someone 'fixes' it in place, the original path silently stops
    reproducing probes.json -- so pin it: patching randperm to explode must not
    affect recipe='original'."""
    sig, y, g = _fixture()

    def boom(*a, **k):
        raise AssertionError("recipe='original' must not shuffle")

    real = torch.randperm
    torch.randperm = boom
    try:
        _tb(sig, y, g, seed=0, epochs=2, device="cpu", recipe="original")
    finally:
        torch.randperm = real


def test_strong_recipe_shuffles_and_changes_the_result():
    """Conversely, the strong recipe must actually differ -- otherwise the
    'second baseline' is the first one wearing a hat."""
    sig, y, g = _fixture()
    orig = _tb(sig, y, g, seed=0, epochs=2, device="cpu", recipe="original")
    strong = _tb(sig, y, g, seed=0, epochs=2, device="cpu", recipe="strong")
    assert orig != strong


def test_xresnet1d101_has_the_resnet101_block_count():
    """[3, 4, 23, 3] bottleneck blocks = 33 blocks x 3 convs + 3 stem convs +
    1 classifier = the 101 the name claims. A silent typo in the layer list
    would produce a differently-sized net that still trains and still reports
    a plausible AUROC, so count it."""
    from ecgcontam.models.baseline import _Bottleneck1d
    m = XResNet1d101()
    blocks = [b for b in m.body if isinstance(b, _Bottleneck1d)]
    assert len(blocks) == 33
    conv_layers = sum(1 for mod in m.modules() if isinstance(mod, torch.nn.Conv1d))
    # 33 blocks x 3 convs + 3 stem + shortcut projections (one per stage)
    assert conv_layers == 33 * 3 + 3 + 4


def test_xresnet_residual_branches_start_as_identity():
    """Zero-init of each block's final BatchNorm gamma is what makes a
    101-layer stack trainable from scratch. Without it deep XResNets diverge
    early -- the exact failure this baseline exists to avoid."""
    from ecgcontam.models.baseline import _Bottleneck1d
    for b in XResNet1d101().body:
        if isinstance(b, _Bottleneck1d):
            assert torch.all(b.conv[-1].weight == 0)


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


def test_unknown_arch_and_recipe_fail_loudly():
    """A typo'd arch must not silently fall back to the small net and be
    reported in the paper as xresnet1d101."""
    sig, y, g = _fixture(n=16, t=128)
    with pytest.raises(ValueError, match="unknown arch"):
        _tb(sig, y, g, epochs=1, device="cpu", arch="xresnet1d100")
    with pytest.raises(ValueError, match="unknown recipe"):
        _tb(sig, y, g, epochs=1, device="cpu", recipe="stronk")
    assert set(ARCHITECTURES) == {"small", "xresnet1d101"}
    assert ARCHITECTURES["small"] is SmallResNet1d
