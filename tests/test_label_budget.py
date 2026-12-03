"""Protects: equal patient budgets across datasets, and the baseline's minimum-steps floor."""
import numpy as np
import pytest

from ecgcontam.probes.linear import probe_auroc
from ecgcontam.sampling import subsample_patients

N_CLASSES = 6


def _groups(n_patients: int, per_patient: int = 4) -> np.ndarray:
    return np.repeat(np.arange(n_patients), per_patient)


def test_a_count_budget_is_equal_across_datasets_of_very_different_size():
    """THE regression test for the fraction confound.

    Two datasets 30x apart in size, standing in for CPSC-Extra and CODE-15%.
    Under a count budget they train on the same number of patients; under a
    fraction budget the larger one gets 30x more, which is the asymmetry that
    made the 1% fraction result uninterpretable.
    """
    small, large = _groups(3_453), _groups(102_385)

    n_small = len(np.unique(small[subsample_patients(small, n_patients=200)]))
    n_large = len(np.unique(large[subsample_patients(large, n_patients=200)]))
    assert n_small == n_large == 200

    f_small = len(np.unique(small[subsample_patients(small, fraction=0.01)]))
    f_large = len(np.unique(large[subsample_patients(large, fraction=0.01)]))
    assert f_large > 25 * f_small, (
        "this asserts the CONFOUND still exists in the fraction path, so that "
        "the count path is demonstrably solving a real problem rather than "
        "duplicating it")


def test_a_budget_the_dataset_cannot_meet_is_an_error_not_a_silent_cap():
    """A cap would leave this split with a smaller budget than every other
    dataset while the artifact still recorded a single number -- the fraction
    confound, reintroduced invisibly."""
    with pytest.raises(ValueError) as exc:
        subsample_patients(_groups(120), n_patients=500)
    assert "500" in str(exc.value) and "120" in str(exc.value)


def test_count_budget_keeps_whole_patients_never_partial_ones():
    groups = _groups(100)
    idx = subsample_patients(groups, n_patients=30, seed=0)
    kept = np.unique(groups[idx])
    assert len(kept) == 30
    for p in kept:
        assert (groups[idx] == p).sum() == (groups == p).sum(), (
            "every record of a kept patient must be present; a partial patient "
            "is the leakage every split in this project prevents")


def test_count_budgets_are_nested_at_a_fixed_seed():
    """Without nesting each point on the curve draws a different population and
    a change between budgets confounds sample identity with sample size."""
    groups = _groups(500)
    small = set(np.unique(groups[subsample_patients(groups, n_patients=50,
                                                    seed=7)]))
    large = set(np.unique(groups[subsample_patients(groups, n_patients=200,
                                                    seed=7)]))
    assert small < large


def _probe_data(seed=0, n_patients=100):
    rng = np.random.default_rng(seed)
    groups = _groups(n_patients)
    X = rng.standard_normal((len(groups), 8)).astype(np.float32)
    y = (rng.random((len(groups), N_CLASSES)) < 0.3).astype(np.float32)
    return X, y, groups


def test_probe_holdout_is_unchanged_by_the_patient_budget():
    """Only the fit shrinks. If the holdout shrank too, AUROCs at different
    budgets would be measured on different populations and the curve would
    compare nothing."""
    X, y, groups = _probe_data()
    full = probe_auroc(X, y, groups, return_oof=True)[1]
    small = probe_auroc(X, y, groups, label_patients=20, return_oof=True)[1]
    assert np.array_equal(np.isnan(full), np.isnan(small)), (
        "the set of records receiving an out-of-fold prediction must not "
        "change with the budget")


def test_the_probe_is_fitted_on_exactly_the_budgeted_number_of_patients(monkeypatch):
    """The equal-budget result means nothing if the budget is not applied to
    the fit. Records which rows every fold is fitted on."""
    import ecgcontam.probes.linear as linear_module

    X, y, groups = _probe_data()
    fitted_patients = []
    real_fit = linear_module._fit_predict_fold

    def spy(X_, target, train, test, seed, n_components):
        fitted_patients.append(len(np.unique(groups[train])))
        return real_fit(X_, target, train, test, seed, n_components)

    monkeypatch.setattr(linear_module, "_fit_predict_fold", spy)
    probe_auroc(X, y, groups, label_patients=20)

    assert fitted_patients, "no fold was fitted"
    assert set(fitted_patients) == {20}


def test_baseline_patient_budget_shrinks_training_but_not_the_holdout(
        monkeypatch):
    from ecgcontam.models import baseline as bl

    seen = {"test": [], "train": []}
    real_split = bl.GroupShuffleSplit

    class RecordingSplit(real_split):
        def split(self, X, y=None, groups=None):
            for tr, te in super().split(X, y, groups):
                seen["test"].append(np.array(te))
                seen["train"].append(np.array(tr))
                yield tr, te

    monkeypatch.setattr(bl, "GroupShuffleSplit", RecordingSplit)

    rng = np.random.default_rng(0)
    grp = _groups(50)
    sig = rng.standard_normal((len(grp), 12, 64)).astype(np.float32)
    lab = (rng.random((len(grp), N_CLASSES)) < 0.4).astype(np.float32)

    for budget in (None, 10):
        bl.train_baseline(sig, lab, grp, seed=0, epochs=1, device="cpu",
                          label_patients=budget)

    assert np.array_equal(seen["test"][0], seen["test"][1]), (
        "the holdout must not move when the patient budget changes")


def _count_optimiser_steps(monkeypatch, *, epochs, min_steps, label_patients,
                           n_patients=50, per_patient=4, batch_size=32):
    import torch

    from ecgcontam.models import baseline as bl

    calls = {"n": 0}

    class CountingAdamW(torch.optim.AdamW):
        def step(self, *a, **k):
            calls["n"] += 1
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", CountingAdamW)

    rng = np.random.default_rng(0)
    grp = _groups(n_patients, per_patient)
    sig = rng.standard_normal((len(grp), 12, 64)).astype(np.float32)
    lab = (rng.random((len(grp), N_CLASSES)) < 0.4).astype(np.float32)
    bl.train_baseline(sig, lab, grp, seed=0, epochs=epochs, device="cpu",
                      recipe="strong", batch_size=batch_size,
                      label_patients=label_patients, min_steps=min_steps)
    return calls["n"]


def test_a_small_budget_starves_the_comparator_without_min_steps(monkeypatch):
    """The failure mode, pinned. Ten patients at batch 32 is one optimiser step
    per epoch, so the comparator gets `epochs` steps in total -- while the
    probe, a logistic regression on frozen embeddings, converges regardless.
    Any 'advantage' measured here is an untrained comparator."""
    steps = _count_optimiser_steps(monkeypatch, epochs=3, min_steps=None,
                                   label_patients=10, per_patient=1)
    assert steps == 3, ("10 patients at one record each is under one batch, so "
                        "the comparator sees exactly `epochs` optimiser steps")


def test_min_steps_floors_the_comparator_training_at_a_small_budget(
        monkeypatch):
    steps = _count_optimiser_steps(monkeypatch, epochs=3, min_steps=40,
                                   label_patients=10, per_patient=1)
    assert steps >= 40


def test_min_steps_is_a_floor_and_never_shortens_a_well_fed_run(monkeypatch):
    """A target rather than a floor would CUT training on the large budgets,
    which is the same bias pointing the other way."""
    plenty = _count_optimiser_steps(monkeypatch, epochs=4, min_steps=None,
                                    label_patients=None)
    floored = _count_optimiser_steps(monkeypatch, epochs=4, min_steps=5,
                                     label_patients=None)
    assert floored == plenty > 5


def test_one_cycle_schedule_uses_the_realised_step_count(monkeypatch):
    """The strong recipe anneals the learning rate over `total_steps`. If that
    were still computed from the ORIGINAL epoch count while training ran for
    the floored count, the schedule would finish early and the remaining steps
    would run at whatever lr OneCycleLR raises on -- or raise outright."""
    import torch

    from ecgcontam.models import baseline as bl

    seen = {}
    real = torch.optim.lr_scheduler.OneCycleLR

    def recording(opt, max_lr, total_steps):
        seen["total_steps"] = total_steps
        return real(opt, max_lr=max_lr, total_steps=total_steps)

    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", recording)

    rng = np.random.default_rng(0)
    grp = _groups(50)
    sig = rng.standard_normal((len(grp), 12, 64)).astype(np.float32)
    lab = (rng.random((len(grp), N_CLASSES)) < 0.4).astype(np.float32)
    bl.train_baseline(sig, lab, grp, seed=0, epochs=3, device="cpu",
                      recipe="strong", batch_size=32, label_patients=10,
                      min_steps=40)

    assert seen["total_steps"] >= 40
