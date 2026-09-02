"""The equal-patient label budget, and the two ways the low-label experiment
silently produces a wrong answer without it.

WHY THIS FILE EXISTS. The first low-label sweep was budgeted by FRACTION. The
estimand is ``mean(advantage | in-corpus) - mean(advantage | held-out)``, the
held-out arm is CODE-15% at 102,385 patients, and the smallest in-corpus
dataset is CPSC-Extra at 3,453. So at 1% the held-out arm trained on 1,024
patients and in-corpus arms on 35-349, and the run returned -0.0367
[-0.0501, -0.0233] with every leave-one-out value negative. That is exactly
what a 30-fold label advantage on the subtracted side predicts with no
contamination story at all, and it would have been reported as a finding.

Two invariants keep that from recurring, and each has a test here that fails
if the invariant is removed:

1. **Equal budgets are equal in absolute terms.** ``n_patients`` gives every
   dataset the same number of labelled patients regardless of its size, and a
   budget a dataset cannot meet is an ERROR rather than a silent cap -- a cap
   would restore the confound while the artifact still claimed one budget.

2. **The comparator is still trained.** ``epochs`` fixes passes over the data,
   so shrinking the data shrinks the optimiser steps: 100 patients at batch 128
   is one step per epoch, 30 steps total for a 101-layer network. The probe arm
   is logistic regression on frozen embeddings and converges regardless. Every
   low-budget point would then show a large "advantage" that is an untrained
   comparator, which is the precise failure that produced this study's
   retracted +0.0737 headline. ``min_steps`` floors the optimiser steps.

The holdout invariant (never shrinks with the budget) is shared with the
fraction design and tested in ``test_label_fraction.py``; it is re-pinned here
for the absolute budget because it is what keeps AUROCs comparable across the
curve.
"""
import numpy as np
import pytest

from ecgcontam.probes.linear import probe_auroc
from ecgcontam.sampling import subsample_patients

N_CLASSES = 6


def _groups(n_patients: int, per_patient: int = 4) -> np.ndarray:
    return np.repeat(np.arange(n_patients), per_patient)


# ---------------------------------------------------------------------------
# The confound this design exists to remove
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# subsample_patients under a count budget
# ---------------------------------------------------------------------------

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


def test_count_and_fraction_ladders_share_one_ranking():
    """Both budgets take a prefix of the same seeded permutation, so a count
    point and a fraction point at the same seed are nested too. The secondary
    fraction sweep is therefore drawn from the same patients as the primary
    count sweep rather than an unrelated population."""
    groups = _groups(1_000)
    by_count = set(np.unique(groups[subsample_patients(groups, n_patients=100,
                                                       seed=3)]))
    by_frac = set(np.unique(groups[subsample_patients(groups, fraction=0.25,
                                                      seed=3)]))
    assert by_count < by_frac


def test_two_budgets_at_once_are_refused():
    with pytest.raises(ValueError, match="not both"):
        subsample_patients(_groups(100), fraction=0.5, n_patients=10)


@pytest.mark.parametrize("bad", [0, -5, 2.5])
def test_non_positive_or_fractional_counts_are_refused(bad):
    with pytest.raises(ValueError, match="positive whole number"):
        subsample_patients(_groups(100), n_patients=bad)


def test_defaults_are_bit_identical_to_never_passing_a_budget():
    groups = _groups(50)
    assert np.array_equal(subsample_patients(groups),
                          np.arange(len(groups)))


# ---------------------------------------------------------------------------
# The budget reaches both arms, and the holdout never moves
# ---------------------------------------------------------------------------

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


def test_probe_default_is_bit_identical_to_no_budget_argument():
    X, y, groups = _probe_data()
    assert (probe_auroc(X, y, groups)
            == probe_auroc(X, y, groups, label_patients=None))


def test_baseline_accepts_a_patient_budget_and_defaults_to_none():
    import inspect

    from ecgcontam.models.baseline import train_baseline
    sig = inspect.signature(train_baseline)
    assert sig.parameters["label_patients"].default is None
    assert sig.parameters["min_steps"].default is None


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


# ---------------------------------------------------------------------------
# min_steps: the comparator must still be trained at a small budget
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# The sweep script itself
#
# The pairing invariant is trivial to break by hand-editing the script -- drop
# a --min-steps from one arm, or let the budgets drift apart -- and the run
# would still complete and still write plausible numbers. Nothing downstream
# would notice, because a real arm and its placebo are separate files.
# ---------------------------------------------------------------------------

import pathlib
import re

SWEEP = (pathlib.Path(__file__).resolve().parent.parent
         / "scripts" / "slurm" / "label_budget_sweep.sh")


def _sweep_invocations() -> dict[str, list[str]]:
    calls = {"probes": [], "placebo": []}
    text = SWEEP.read_text()
    # Join backslash continuations so each invocation is one string.
    text = re.sub(r"\\\n\s*", " ", text)
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        for script in calls:
            if f"run_{script}.py" in line:
                calls[script].append(line)
    return calls


def test_the_sweep_uses_a_patient_budget_and_never_a_fraction():
    calls = _sweep_invocations()
    assert calls["probes"] and calls["placebo"]
    for arm in calls.values():
        for line in arm:
            assert "--label-patients" in line
            assert "--label-fraction" not in line, (
                "the fraction budget confounds the estimand with dataset size; "
                "the primary sweep must not use it")


def test_every_real_arm_has_a_placebo_at_identical_settings():
    """A low-budget real arm without its own random-init control repeats the
    error the placebo exists to catch, and the two files are otherwise
    indistinguishable on inspection."""
    def settings(line: str) -> dict[str, str]:
        toks = line.split()
        return {toks[i]: toks[i + 1] for i, t in enumerate(toks)
                if t.startswith("--") and t != "--out"
                and i + 1 < len(toks) and not toks[i + 1].startswith("--")}

    calls = _sweep_invocations()
    real = [settings(line) for line in calls["probes"]]
    plac = [settings(line) for line in calls["placebo"]]
    assert len(real) == len(plac), "one placebo per real arm"
    for r, p in zip(real, plac):
        for key in ("--label-patients", "--min-steps", "--arch", "--recipe",
                    "--batch-size"):
            assert r.get(key) == p.get(key), (
                f"{key} differs between the real arm ({r.get(key)}) and its "
                f"placebo ({p.get(key)}); the pair would not be comparable")


def test_the_sweep_floors_the_comparator_training():
    for arm in _sweep_invocations().values():
        for line in arm:
            assert "--min-steps" in line, (
                "without a step floor a small budget leaves the comparator "
                "untrained and the probe wins on optimisation")


def test_every_budget_is_one_the_smallest_dataset_can_meet():
    """CPSC-Extra has 3,453 patients and each arm fits on ~80% of them. A
    budget above that would raise mid-run, hours in."""
    smallest_train_patients = int(3_453 * 0.8)
    budgets = [int(n) for n in re.search(r"for N in ([\d ]+); do",
                                         SWEEP.read_text()).group(1).split()]
    assert budgets == sorted(budgets), (
        "ascending, so the cheapest and most informative points land first if "
        "the job is cut short")
    assert max(budgets) <= smallest_train_patients
