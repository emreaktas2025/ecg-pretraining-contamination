"""Low-label-fraction probing: shrink the TRAINING labels, never the holdout.

Why this exists
---------------
The full-label estimand is ceiling-limited. Across the seven datasets the
foundation model's advantage over the strong comparator correlates with the
comparator's remaining headroom at r = +0.98: where the baseline reaches
0.99 macro-AUROC the advantage is ~0, and the single dataset with real
headroom (cpsc_extra, baseline 0.883) is the only one with a real advantage
(+0.037). A difference-of-advantages estimand cannot detect contamination in a
regime where neither arm can move.

Restricting the label budget is the standard SSL protocol for exactly this
reason: a pretrained representation is supposed to separate from a supervised
baseline when labels are scarce, and a supervised CNN trained on 1% of the data
cannot saturate. If a contamination effect exists, this is where it is visible.

The two invariants
------------------
1. **Only training data shrinks.** The holdout is untouched at every fraction,
   or AUROCs are not comparable across fractions and the whole curve is
   meaningless.
2. **Subsampling is by PATIENT, not by record.** Every split in this project is
   patient-disjoint; dropping records instead would leave a patient partly in
   and partly out of the reduced training set, reintroducing the leakage the
   design exists to prevent.

`fraction=1.0` must be bit-identical to the current behaviour, because every
committed result was produced without this parameter.
"""
import numpy as np
import pytest

from ecgcontam.probes.linear import probe_auroc
from ecgcontam.sampling import subsample_patients

N, N_CLASSES = 400, 6


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, 8)).astype(np.float32)
    y = (rng.random((N, N_CLASSES)) < 0.3).astype(np.float32)
    groups = np.repeat(np.arange(N // 4), 4)     # 4 records per patient
    return X, y, groups


def test_subsample_keeps_whole_patients_never_partial_ones():
    _, _, groups = _data()
    idx = subsample_patients(groups, fraction=0.5, seed=0)
    kept = set(groups[idx])
    for g in kept:
        # every record of a kept patient must be present
        assert set(np.flatnonzero(groups == g)) <= set(idx), (
            f"patient {g} is only partly present; subsampling must be by patient")


def test_subsample_fraction_applies_to_patients_not_records():
    _, _, groups = _data()
    n_patients = len(np.unique(groups))
    idx = subsample_patients(groups, fraction=0.25, seed=0)
    assert len(np.unique(groups[idx])) == pytest.approx(n_patients * 0.25, abs=1)


def test_subsample_is_deterministic_for_a_seed_and_varies_across_seeds():
    _, _, groups = _data()
    a = subsample_patients(groups, fraction=0.3, seed=1)
    b = subsample_patients(groups, fraction=0.3, seed=1)
    c = subsample_patients(groups, fraction=0.3, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_subsample_is_nested_across_fractions_for_a_fixed_seed():
    """A 1% sample must be a subset of the 10% sample at the same seed.

    Without nesting, each point on the label-fraction curve draws a different
    population and differences between fractions confound sample identity with
    sample size — the curve would not be a curve.
    """
    _, _, groups = _data()
    small = set(np.unique(groups[subsample_patients(groups, fraction=0.1, seed=0)]))
    large = set(np.unique(groups[subsample_patients(groups, fraction=0.5, seed=0)]))
    assert small <= large


def test_fraction_one_returns_everything_in_original_order():
    _, _, groups = _data()
    idx = subsample_patients(groups, fraction=1.0, seed=0)
    assert np.array_equal(idx, np.arange(len(groups)))


def test_fraction_zero_or_negative_is_refused():
    _, _, groups = _data()
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            subsample_patients(groups, fraction=bad, seed=0)


def test_probe_default_is_bit_identical_to_no_fraction_argument():
    """Every committed number was produced before this parameter existed."""
    X, y, groups = _data()
    assert probe_auroc(X, y, groups) == probe_auroc(X, y, groups, label_fraction=1.0)


def test_probe_holdout_is_unchanged_by_the_label_fraction():
    """The out-of-fold prediction matrix must cover the same records at every
    fraction — only the data used to FIT each fold shrinks."""
    X, y, groups = _data()
    _, oof_full = probe_auroc(X, y, groups, return_oof=True, label_fraction=1.0)
    _, oof_small = probe_auroc(X, y, groups, return_oof=True, label_fraction=0.25)
    covered_full = ~np.isnan(oof_full)
    covered_small = ~np.isnan(oof_small)
    assert covered_full.sum() > 0
    assert np.array_equal(covered_full, covered_small), (
        "a record scored at fraction 1.0 must still be scored at 0.25; "
        "shrinking the holdout would make AUROCs incomparable across fractions")


# ---------------------------------------------------------------------------
# The baseline arm must get the SAME label budget as the probe.
#
# The estimand is an advantage of the probe OVER the baseline. Restricting the
# probe's labels while leaving the baseline at full data would manufacture a
# collapse in advantage that has nothing to do with pretraining -- the mirror
# image of the comparator failure that produced the +0.0737 artifact.
# ---------------------------------------------------------------------------

def test_baseline_accepts_the_same_label_fraction_and_defaults_to_full():
    import inspect

    from ecgcontam.models.baseline import train_baseline
    sig = inspect.signature(train_baseline)
    assert "label_fraction" in sig.parameters
    assert sig.parameters["label_fraction"].default == 1.0


def test_baseline_label_fraction_shrinks_training_but_not_the_holdout(monkeypatch):
    """Pins the invariant on the supervised arm: the 20% patient-disjoint
    holdout is identical at every fraction; only the fitted set shrinks."""
    import numpy as np

    from ecgcontam.models import baseline as bl

    seen = {}
    real_split = bl.GroupShuffleSplit

    class RecordingSplit(real_split):
        def split(self, X, y=None, groups=None):
            for tr, te in super().split(X, y, groups):
                seen.setdefault("test", []).append(np.array(te))
                yield tr, te

    monkeypatch.setattr(bl, "GroupShuffleSplit", RecordingSplit)

    rng = np.random.default_rng(0)
    sig = rng.standard_normal((200, 12, 64)).astype(np.float32)
    lab = (rng.random((200, 6)) < 0.4).astype(np.float32)
    grp = np.repeat(np.arange(50), 4)

    for frac in (1.0, 0.25):
        bl.train_baseline(sig, lab, grp, seed=0, epochs=1, device="cpu",
                          label_fraction=frac)

    assert len(seen["test"]) == 2
    assert np.array_equal(seen["test"][0], seen["test"][1]), (
        "the holdout must not move when the label fraction changes")
