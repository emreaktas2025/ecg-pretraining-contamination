"""Protects: the fine-tuning arm: recipe values, fold reuse, step floor, the stability gate, the E13 tolerance."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

from ecgcontam.labels import CLASSES  # noqa: E402
from ecgcontam.models import finetune  # noqa: E402


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


run_probes = _load("run_probes")


def test_the_finetune_key_moves_with_every_setting_that_reaches_it(monkeypatch, tmp_path):
    """Unlike the probe, fine-tuning DOES depend on its training settings, so
    each one must be in the key. A key that ignored them would serve a 10-epoch
    run's predictions to a 30-epoch request."""
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")
    base = dict(fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="ptbxl",
                epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)
    ref = run_probes._cache_path(run_probes.finetune_cache_key(**base))
    for field, other in (("epochs", 30), ("batch_size", 64), ("lr", 3e-4),
                         ("n_splits", 10), ("seed", 1), ("fm_tag", "ecg_fm_randinit")):
        key = run_probes.finetune_cache_key(**{**base, field: other})
        assert run_probes._cache_path(key) != ref, field


def test_the_finetune_arm_uses_the_probes_own_folds():
    """GroupKFold takes no seed and no shuffle: its split is a function of
    ``groups`` and n_splits alone, and does not depend on the labels. So the
    two regimes can share folds exactly -- and this asserts they do, because
    if they ever diverged the two arms would be scored on different records
    while every downstream artifact claimed otherwise."""
    groups = np.repeat(np.arange(40), 3)
    X = np.zeros((len(groups), 4))
    y_a = np.zeros(len(groups)); y_a[groups < 20] = 1
    y_b = np.zeros(len(groups)); y_b[groups % 2 == 0] = 1

    folds_a = [tuple(map(tuple, f)) for f in GroupKFold(5).split(X, y_a, groups)]
    folds_b = [tuple(map(tuple, f)) for f in GroupKFold(5).split(X, y_b, groups)]
    assert folds_a == folds_b, (
        "GroupKFold's split depends on the labels, so the fine-tuned arm "
        "cannot reuse the probe's folds by construction and must be given "
        "them explicitly")
    assert finetune.N_SPLITS == 5


def test_a_degenerate_class_yields_no_predictions_and_costs_no_gpu():
    """A class with one value everywhere is unscorable in both regimes. The
    probe returns NaN for it; so must this, and it must decide that BEFORE
    training rather than by discarding output afterwards."""
    n = 30
    groups = np.repeat(np.arange(10), 3)
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)   # every class degenerate
    signals = np.zeros((n, 12, 100), dtype=np.float32)

    calls = []

    def factory():
        calls.append(1)
        raise AssertionError("no encoder should be built when nothing is scorable")

    out = finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=factory, spec=_DummySpec(),
        device="cpu")
    assert out.shape == (n, len(CLASSES))
    assert np.isnan(out).all()
    assert not calls, "a fully degenerate dataset must not build an encoder"


class _DummySpec:
    name = "dummy"
    embed_dim = 4
    flatten_leads = False
    forward_kwarg = None
    forward_kwargs = ()
    native_fs = 100
    seconds = 1


def test_the_recipe_is_pinned():
    """The fine-tuning recipe is pre-committed. Changing it after an E8
    artifact exists is a new experiment, not a better one; this makes that a
    deliberate act rather than a drift."""
    assert (finetune.EPOCHS, finetune.BATCH_SIZE, finetune.HEAD_LR,
            finetune.ENCODER_LR_DIVISOR, finetune.N_SPLITS) == (10, 32, 1e-3, 10.0, 5)


run_finetune = _load("run_finetune")


class _TinyEncoder(torch.nn.Module):
    """(b, 12, t) -> (b, 4). Trainable, tiny, and seeded by the loop's own
    torch.manual_seed, so two runs are comparable by construction."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(12, _DummySpec.embed_dim)

    def forward(self, x):
        return self.lin(x.mean(dim=2))


def _trainable_fixture():
    groups = np.repeat(np.arange(20), 2)
    n = len(groups)
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(n, 12, 16)).astype(np.float32)
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)
    y[groups < 10, 0] = 1.0                       # one scorable class
    return signals, y, groups


def test_clipping_is_off_unless_asked_for_and_on_when_asked(monkeypatch):
    """None is the pre-committed recipe. A default of CLIP_GRAD_NORM here would
    silently re-specify the recipe results/e8/finetune.json was produced under,
    from underneath the artifact."""
    signals, y, groups = _trainable_fixture()
    kw = dict(encoder_factory=_TinyEncoder, spec=_DummySpec(), device="cpu",
              epochs=1, batch_size=8, n_splits=3)

    seen = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        seen.append(max_norm)
        return real_clip(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)

    finetune.finetune_oof_predictions(signals, y, groups, **kw)
    assert not seen, "the unamended recipe must not clip"

    finetune.finetune_oof_predictions(signals, y, groups,
                                      clip_grad_norm=finetune.CLIP_GRAD_NORM,
                                      **kw)
    assert seen and set(seen) == {finetune.CLIP_GRAD_NORM}, \
        "A1 must clip every step at exactly the pre-registered norm"


def test_the_amended_recipe_is_pinned():
    """A1's value is pre-registered in docs/PREREGISTRATION.md. Changing it
    after the amended artifact exists is a third experiment, not a better
    second one."""
    assert finetune.CLIP_GRAD_NORM == 1.0
    plan = (pathlib.Path(__file__).resolve().parent.parent
            / "docs" / "PREREGISTRATION.md").read_text()
    assert "Amendment A1" in plan, "A1 must be pre-registered in the plan"
    assert "gradient clipping at total norm **1.0**" in plan


def test_the_a1_gate_classifies_every_unamended_curve_correctly():
    """The gate decides whether ~14 GPU-hours go out. It is pinned against all
    eight curves the unamended run produced, whose healthy/diverged labels are
    not in dispute -- three divergences (code15 both arms, ningbo placebo) and
    five healthy runs. An earlier version of criterion 1 compared against the
    GLOBAL minimum and failed cpsc, because a monotone run's global minimum is
    its last epoch."""
    diag = _load("diag_finetune_collapse")
    curves = {
        "cpsc real": ([0.885, 0.244, 0.214, 0.230, 0.127, 0.092, 0.062, 0.035,
                       0.024, 0.019], True),
        "chapman real": ([1.020, 0.448, 0.398, 0.274, 0.223, 0.141, 0.097,
                          0.054, 0.034, 0.027], True),
        "ningbo real": ([0.451, 0.282, 0.301, 0.201, 0.157, 0.165, 0.100,
                         0.079, 0.052, 0.039], True),
        "code15 real": ([0.404, 0.369, 0.426, 1.479, 1.441, 1.419, 1.398,
                         1.378, 1.368, 1.360], False),
        "cpsc placebo": ([0.589, 0.515, 0.490, 0.360, 0.261, 0.206, 0.139,
                          0.090, 0.062, 0.050], True),
        "chapman placebo": ([0.895, 0.725, 0.668, 0.542, 0.428, 0.299, 0.192,
                             0.133, 0.077, 0.061], True),
        "ningbo placebo": ([0.587, 0.461, 0.360, 0.509, 0.917, 0.886, 0.887,
                            0.876, 0.875, 0.873], False),
        "code15 placebo": ([0.839, 0.540, 0.679, 1.364, 1.369, 1.365, 1.363,
                            1.361, 1.359, 1.359], False),
    }
    for name, (curve, healthy) in curves.items():
        assert diag.gate_a1(curve, 10)["passes"] is healthy, name

    # The threshold is not a knife edge: healthy runs stay far below it and
    # divergent ones far above. If this margin ever narrows, the gate has
    # stopped measuring divergence and started measuring noise.
    rises = {n: diag.gate_a1(c, 10)["worst_rise_ratio"]
             for n, (c, h) in curves.items()}
    healthy_max = max(r for n, r in rises.items() if curves[n][1])
    diverged_min = min(r for n, r in rises.items() if not curves[n][1])
    assert healthy_max < 1.25 < diverged_min
    assert diverged_min / healthy_max > 2.0


def test_the_encoder_divisor_reaches_the_optimiser(monkeypatch):
    """A2's whole content is the peak the long schedule sits near. If the loop
    kept reading the module constant, A2 would be A1 under a different name and
    would fail the gate for a reason no artifact recorded."""
    signals, y, groups = _trainable_fixture()
    seen = []
    real_adamw = torch.optim.AdamW

    def spy(groups_arg, *a, **k):
        seen.append([g["lr"] for g in groups_arg])
        return real_adamw(groups_arg, *a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=_TinyEncoder, spec=_DummySpec(),
        device="cpu", epochs=1, batch_size=8, n_splits=2,
        lr=finetune.A2_HEAD_LR,
        encoder_lr_divisor=finetune.A2_ENCODER_LR_DIVISOR)

    assert seen, "the optimiser was never built"
    for encoder_lr, head_lr in seen:
        assert head_lr == finetune.A2_HEAD_LR
        assert encoder_lr == finetune.A2_HEAD_LR / finetune.A2_ENCODER_LR_DIVISOR


def test_the_budget_applies_to_training_only_and_the_holdout_is_untouched():
    """baseline.py subsamples train_idx and deliberately leaves test_idx alone.
    The fine-tuned arm must do the same or the two arms stop measuring the same
    records, and a budget would change WHAT is measured as well as how much
    data measures it."""
    groups = np.repeat(np.arange(40), 2)
    n = len(groups)
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(n, 12, 16)).astype(np.float32)
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)
    y[groups < 20, 0] = 1.0
    kw = dict(encoder_factory=_TinyEncoder, spec=_DummySpec(), device="cpu",
              epochs=1, batch_size=8, n_splits=4)

    full = finetune.finetune_oof_predictions(signals, y, groups, **kw)
    budgeted = finetune.finetune_oof_predictions(
        signals, y, groups, label_patients=5, min_steps=None, **kw)

    scored_full = np.isfinite(full).any(axis=1)
    scored_budget = np.isfinite(budgeted).any(axis=1)
    np.testing.assert_array_equal(scored_full, scored_budget)
    assert scored_budget.sum() == n, "every record must still be predicted once"


def test_fine_tuning_trains_on_exactly_the_budgeted_number_of_patients(monkeypatch):
    """The holdout test above passes even if the budget is never applied.
    ``_pos_weight`` is handed the training labels of each fold, so its input
    length is the number of records actually trained on."""
    signals, y, groups = _trainable_fixture()            # 20 patients, 2 records each
    trained_records = []
    real = finetune._pos_weight

    def spy(target, device):
        trained_records.append(len(target))
        return real(target, device)

    monkeypatch.setattr(finetune, "_pos_weight", spy)
    finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=_TinyEncoder, spec=_DummySpec(),
        device="cpu", epochs=1, batch_size=8, n_splits=4,
        label_patients=5, min_steps=None)

    assert trained_records == [10, 10, 10, 10]           # 5 patients x 2 records, per fold


def test_fine_tuning_folds_never_split_a_patient(monkeypatch):
    """Same guard the linear probe has. A patient on both sides of a fold
    leaks their test records into training."""
    signals, y, groups = _trainable_fixture()
    captured = []
    real_splitter = finetune.GroupKFold

    class Spy:
        def __init__(self, n_splits):
            self._inner = real_splitter(n_splits=n_splits)

        def split(self, X, y=None, groups=None):
            for train, test in self._inner.split(X, y, groups):
                captured.append((train, test, np.asarray(groups)))
                yield train, test

    monkeypatch.setattr(finetune, "GroupKFold", Spy)
    oof = finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=_TinyEncoder, spec=_DummySpec(),
        device="cpu", epochs=1, batch_size=8, n_splits=4)

    assert len(captured) == 4, "the fold splitter was bypassed"
    for train, test, g in captured:
        assert set(g[train]).isdisjoint(set(g[test]))
    assert np.isfinite(oof[:, 0]).all()


def test_the_fm_step_floor_raises_epochs_and_is_not_the_comparators():
    """At 100 patients and batch 32 a fixed 10 epochs is ~40 steps. Without a
    floor the FM arm would be starved and the comparator -- floored at 1,000 --
    would look better for a reason that is not the encoder."""
    assert finetune.FT_MIN_STEPS == 870
    assert finetune.FT_MIN_STEPS != 1000, \
        "the comparator's floor is for a model trained at batch 128 for 30 " \
        "epochs; borrowing it is how 884a2d0 happened"

    groups = np.repeat(np.arange(12), 2)
    n = len(groups)
    signals = np.zeros((n, 12, 16), dtype=np.float32)
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)
    y[groups < 6, 0] = 1.0

    seen = []
    finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=_TinyEncoder, spec=_DummySpec(),
        device="cpu", epochs=1, batch_size=8, n_splits=2, min_steps=40,
        on_epoch=lambda f, e, l: seen.append((f, e)))
    epochs_run = max(e for _, e in seen) + 1
    assert epochs_run > 1, "the floor must raise the epoch count"


def test_the_budget_and_the_fm_floor_are_both_in_the_key(monkeypatch, tmp_path):
    """Two floors exist -- 870 for the FM arm, 1,000 for the comparator -- and a
    key recording only one of them would serve one arm's predictions for the
    other's request."""
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")
    base = dict(fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="cpsc_extra",
                epochs=10, batch_size=32, lr=5e-4, n_splits=5, seed=0)

    full = run_probes.finetune_cache_key(**base)
    assert "label_patients" not in full and "ft_min_steps" not in full

    paths = {run_probes._cache_path(run_probes.finetune_cache_key(
        **base, label_patients=n, ft_min_steps=finetune.FT_MIN_STEPS))
        for n in (100, 300, 1000)}
    paths.add(run_probes._cache_path(full))
    assert len(paths) == 4, "each budget must be its own cache entry"


def test_e13_refuses_two_repeats_and_weights_the_held_out_arm_undivided():
    """A spread of two points is a range. And the held-out arm is ONE dataset:
    a move in code15 moves the estimand by the whole spread, six times as far
    as the same move in-corpus, so a tolerance measured only in-corpus would
    understate the estimand's sensitivity by 6x."""
    diag = _load("diag_finetune_determinism")
    assert diag.ESTIMAND_WEIGHT["code15"] == 1.0
    assert diag.ESTIMAND_WEIGHT["cpsc_extra"] == 1 / 6
    assert set(diag.ESTIMAND_WEIGHT) == {"code15", "ptbxl", "cpsc",
                                         "cpsc_extra", "chapman", "ningbo",
                                         "georgia"}
    src = (pathlib.Path(__file__).resolve().parent.parent
           / "scripts" / "diag_finetune_determinism.py").read_text()
    assert "--repeats must be at least 3" in src
    assert "cached_dataset_predictions(" not in src, \
        "a repeated refit must never be able to write the prediction cache"


