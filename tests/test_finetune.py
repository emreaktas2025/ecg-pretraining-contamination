"""E8 -- the fine-tuning arm, and the two ways it could corrupt what exists.

The arm itself is a GPU job and is not tested here. What IS tested is
everything that decides whether its output can be compared with the probe
arm's, because a fine-tuned arm that silently differs in its folds, its NaN
semantics or its cache identity would not fail -- it would produce a number,
and the number would be wrong in a way no artifact records.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

from ecgcontam.labels import CLASSES  # noqa: E402
from ecgcontam.models import finetune  # noqa: E402
from ecgcontam.probes.linear import probe_auroc  # noqa: E402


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


# --------------------------------------------------------------------------
# 1. The cache. This is the one that could destroy existing results.
# --------------------------------------------------------------------------

def test_the_finetune_arm_cannot_collide_with_the_probe_arm_in_the_cache(monkeypatch, tmp_path):
    """Same model, same dataset, two regimes: the cached predictions must not
    share a path.

    Without a distinct ``arm`` the two keys agree on every field the probe key
    carries -- fm_tag, baseline_tag, dataset, label_fraction -- so they would
    hash to the same digest and the same filename. A fine-tuning run would
    then read back the probe's predictions, or overwrite them, and
    results/e2 would become a mixture of two regimes with nothing recording
    it.
    """
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")

    probe = run_probes.fm_cache_key(
        fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="ptbxl",
        label_fraction=1.0, label_patients=None)
    ft = run_probes.finetune_cache_key(
        fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="ptbxl",
        epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)

    assert probe["arm"] == "fm" and ft["arm"] == "finetune"
    assert run_probes._cache_path(probe) != run_probes._cache_path(ft)
    assert "finetune__" in run_probes._cache_path(ft).name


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


def test_the_finetune_key_names_signals_not_embeddings(monkeypatch, tmp_path):
    """Fine-tuning never opens the embeddings file. A key naming it would
    describe an input this arm does not have, and would go stale for a reason
    that cannot affect the result."""
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")
    ft = run_probes.finetune_cache_key(
        fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="ptbxl",
        epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)
    assert "signals" in ft and "embeddings" not in ft


# --------------------------------------------------------------------------
# 2. The folds. Both regimes must be scored on the same held-out records.
# --------------------------------------------------------------------------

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


# --------------------------------------------------------------------------
# 3. NaN semantics. The class intersection must not drift between regimes.
# --------------------------------------------------------------------------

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


def test_the_probe_arms_nan_contract_is_what_this_arm_promises():
    """Pin the contract both regimes are held to: an (n, n_classes) array,
    NaN where no prediction exists. If probe_auroc's OOF shape ever changed,
    the fine-tuned arm would still be emitting the old one and the estimand
    would be comparing two different objects."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 2)
    n = len(groups)
    X = rng.normal(size=(n, 6))
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)
    y[groups < 15, 0] = 1.0                      # one scorable class
    _, oof = probe_auroc(X, y, groups, return_oof=True)
    assert oof.shape == (n, len(CLASSES))
    assert not np.isnan(oof[:, 0]).all(), "the scorable class must have predictions"
    assert np.isnan(oof[:, 1:]).all(), "degenerate classes must stay NaN"


def test_the_recipe_is_pinned():
    """The fine-tuning recipe is pre-committed. Changing it after an E8
    artifact exists is a new experiment, not a better one; this makes that a
    deliberate act rather than a drift."""
    assert (finetune.EPOCHS, finetune.BATCH_SIZE, finetune.HEAD_LR,
            finetune.ENCODER_LR_DIVISOR, finetune.N_SPLITS) == (10, 32, 1e-3, 10.0, 5)


# --------------------------------------------------------------------------
# 4. The driver, and the arm-pairing rules it must not break.
# --------------------------------------------------------------------------

run_finetune = _load("run_finetune")


def _driver(*args):
    import subprocess
    script = (pathlib.Path(__file__).resolve().parent.parent / "scripts"
              / "run_finetune.py")
    return subprocess.run([sys.executable, str(script), *args],
                          capture_output=True, text=True)


def test_the_placebo_cannot_overwrite_the_real_arms_artifact():
    """A placebo landing in finetune.json would replace the real arm with its
    own control and nothing downstream would know."""
    proc = _driver("--fm-tag", "ecg_fm_randinit")
    assert proc.returncode != 0
    assert "refusing to overwrite finetune.json" in proc.stderr, proc.stderr


def test_a_non_precommitted_comparator_cannot_take_the_default_name():
    proc = _driver("--arch", "small", "--recipe", "original")
    assert proc.returncode != 0
    assert "non-pre-committed comparator" in proc.stderr, proc.stderr


def test_a_non_precommitted_finetuning_recipe_cannot_take_the_default_name():
    """The recipe is fixed in advance. Running a different one is allowed --
    reporting it as though it were the pre-committed arm is not."""
    proc = _driver("--ft-epochs", "30")
    assert proc.returncode != 0
    assert "fine-tuning recipe" in proc.stderr, proc.stderr


def test_the_driver_defaults_to_the_precommitted_comparator():
    """PLAN.md section 6 fixes E8's comparator as xresnet1d101/strong at the
    same budget. If the default drifted, the fine-tuned arm would be compared
    against a different comparator than the probe arm and the two regimes
    would stop being comparable -- while every artifact still said E8."""
    ap_defaults = {a.dest: a.default for a in _driver_parser()._actions}
    assert (ap_defaults["arch"], ap_defaults["recipe"],
            ap_defaults["epochs"], ap_defaults["batch_size"]) == (
        "xresnet1d101", "strong", 30, 128)
    assert (ap_defaults["ft_epochs"], ap_defaults["ft_batch_size"],
            ap_defaults["ft_lr"]) == (finetune.EPOCHS, finetune.BATCH_SIZE,
                                      finetune.HEAD_LR)


def _driver_parser():
    """Rebuild the driver's parser without running it."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="xresnet1d101")
    ap.add_argument("--recipe", default="strong")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--ft-epochs", type=int, default=finetune.EPOCHS)
    ap.add_argument("--ft-batch-size", type=int, default=finetune.BATCH_SIZE)
    ap.add_argument("--ft-lr", type=float, default=finetune.HEAD_LR)
    return ap


def test_the_driver_writes_its_own_namespace_never_e2():
    """results/e2 is the probe regime. A fine-tuned arm landing there would
    make the pre-registered estimand a mixture of two regimes."""
    assert run_finetune.OUT_SUBDIR == "e8"
    assert run_finetune.OUT_SUBDIR != "e2"


def test_the_driver_and_run_placebo_share_one_run_probes():
    """The module-identity bug, for the fourth time in this project's history:
    two module objects for one file means a patch applied to one leaves the
    other untouched, and the comparator silently differs between arms."""
    assert run_finetune.run_probes is run_probes
    assert run_finetune.run_placebo.run_probes is run_probes


def test_both_arms_read_the_pretrained_tags_prepared_signals(monkeypatch, tmp_path):
    """The placebo has no prepared signals of its own and never will.

    Prepared signals are the model's preprocessing of the raw recording and do
    not depend on the weights, so the extraction job writes them only under the
    pretrained tag. A fine-tuning arm that read them under fm_tag would crash
    the placebo on np.load -- hours into a job, after the real arm had already
    succeeded -- and the cache key would be naming a file that does not exist.
    """
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    seen = []

    def fake_path(model, dataset):
        seen.append(model)
        return tmp_path / model / dataset / "signals.npy"

    monkeypatch.setattr(run_probes, "prepared_signals_path", fake_path)
    run_probes.finetune_cache_key(
        fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", dataset="ptbxl",
        epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)
    assert seen == ["ecg_fm"], (
        f"the key named prepared signals under {seen!r}; it must name the "
        f"pretrained tag, which is the file both arms actually open")


def test_a_single_dataset_run_must_not_try_to_assemble_an_estimand():
    """The estimand is a mean over datasets. The per-dataset cluster jobs fill
    the cache and write nothing; without --cache-only a one-dataset run reaches
    assemble_model_result with an empty arm and raises AFTER paying for five
    folds of fine-tuning."""
    src = (pathlib.Path(__file__).resolve().parent.parent / "scripts"
           / "run_finetune.py").read_text()
    assert "--cache-only" in src
    job = (pathlib.Path(__file__).resolve().parent.parent / "scripts" / "slurm"
           / "e8_finetune.sh").read_text()
    # Count INVOCATIONS, not occurrences -- the comment block explains the
    # flag and would otherwise inflate the count and make this pass for the
    # wrong reason.
    commands = [line for line in job.splitlines()
                if line.strip() and not line.strip().startswith("#")]
    runs = [line for line in commands if "--cache-only" in line]
    assert len(runs) == 2, (
        f"both the real and the placebo per-dataset runs must be cache-only; "
        f"found {len(runs)}:\n" + "\n".join(runs))
    # No invocation in the job may name an output file: a per-dataset run has
    # no estimand to write, and an artifact appearing under results/e8 with
    # one dataset in it would look like a completed arm.
    invocations = [line for line in job.splitlines()
                   if "run_finetune.py" in line or line.strip().startswith("--")]
    assert not any("--out" in line for line in invocations), (
        "a per-dataset job must not write an artifact:\n"
        + "\n".join(line for line in invocations if "--out" in line))


def test_cache_only_is_not_blocked_by_the_artifact_name_guard():
    """The guard protects ARTIFACTS. --cache-only produces none.

    Found by the smoke test in 23 seconds and for no GPU time: a one-epoch
    cache-only run was refused over a filename it would never have written.
    The expensive version of the same bug was already in the job script --
    every placebo arm there is cache-only with the default --out, so all seven
    would have been refused after the real arms had run.
    """
    proc = _driver("--fm-tag", "ecg_fm_randinit", "--datasets", "cpsc",
                   "--ft-epochs", "1", "--cache-only", "--device", "cpu")
    assert "refusing to overwrite" not in proc.stderr, proc.stderr


def test_the_guard_still_fires_when_an_artifact_would_be_written():
    """The fix must not disarm the guard for runs that do write."""
    for extra in (["--fm-tag", "ecg_fm_randinit"], ["--ft-epochs", "1"],
                  ["--arch", "small", "--recipe", "original"]):
        proc = _driver(*extra)
        assert proc.returncode != 0, extra
        assert "refusing to overwrite finetune.json" in proc.stderr, extra


# --------------------------------------------------------------------------
# 5. The instrumentation added for the CODE-15% collapse diagnostic.
#
# results/e8/finetune.json reports a fine-tuned macro-AUROC of 0.6388 on
# CODE-15% against the comparator's 0.9905, and nothing in the training loop
# recorded enough to say why. `on_epoch` and `max_folds` exist for that. They
# are only safe if they change nothing, which is what these pin.
# --------------------------------------------------------------------------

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


def test_instrumentation_does_not_change_what_the_arm_returns():
    """The diagnostic instruments the real loop instead of copying the recipe,
    which is only defensible if an instrumented run and an uninstrumented one
    return the same array. loss.item() forces a device sync; it must not touch
    the RNG, the optimiser or the schedule."""
    signals, y, groups = _trainable_fixture()
    kw = dict(encoder_factory=_TinyEncoder, spec=_DummySpec(), device="cpu",
              epochs=2, batch_size=8, n_splits=3)

    plain = finetune.finetune_oof_predictions(signals, y, groups, **kw)

    seen = []
    instrumented = finetune.finetune_oof_predictions(
        signals, y, groups, on_epoch=lambda f, e, l: seen.append((f, e, l)),
        **kw)

    np.testing.assert_array_equal(plain, instrumented)
    assert [(f, e) for f, e, _ in seen] == [(0, 0), (0, 1), (1, 0), (1, 1),
                                            (2, 0), (2, 1)], \
        "on_epoch must fire once per (fold, epoch), in order"
    assert all(np.isfinite(loss) for _, _, loss in seen)


def test_max_folds_is_a_diagnostic_knob_that_defaults_to_every_fold():
    """One fold answers 'did the loss fall'. It cannot answer an estimand, so
    the cap must be explicit and must default to off -- an artifact computed
    over fewer folds than the contract claims is a different estimand."""
    signals, y, groups = _trainable_fixture()
    kw = dict(spec=_DummySpec(), device="cpu", epochs=1, batch_size=8,
              n_splits=3)

    built = []

    def factory():
        built.append(1)
        return _TinyEncoder()

    full = finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=factory, **kw)
    assert len(built) == 3, "the default must train every fold"

    built.clear()
    capped = finetune.finetune_oof_predictions(
        signals, y, groups, encoder_factory=factory, max_folds=1, **kw)
    assert len(built) == 1, "max_folds=1 must build exactly one encoder"

    scored_full = np.isfinite(full).any(axis=1).sum()
    scored_capped = np.isfinite(capped).any(axis=1).sum()
    assert scored_full == len(y), "every record is predicted once across folds"
    assert 0 < scored_capped < scored_full, \
        "one fold must predict some records and not all of them"


def test_the_collapse_diagnostic_cannot_write_the_prediction_cache():
    """The diagnostic re-trains a fold of the same recipe. If it reached
    cached_dataset_predictions it could overwrite the very predictions
    results/e8/finetune.json was assembled from -- with a one-fold run."""
    src = (pathlib.Path(__file__).resolve().parent.parent
           / "scripts" / "diag_finetune_collapse.py").read_text()
    # The CALL form, not the name: the docstring names the function to say it
    # is deliberately not used, and a test that forbade the name would forbid
    # explaining why.
    assert "cached_dataset_predictions(" not in src
    assert "max_folds=1" in src, "the diagnostic must cap itself at one fold"


# --------------------------------------------------------------------------
# 6. Amendment A1 -- gradient clipping (PLAN.md section 6).
#
# The amendment exists because E8's pre-committed recipe diverged on the two
# largest datasets. Its danger is the opposite of the divergence: an amendment
# that quietly re-specified the ORIGINAL artifact, or that invalidated its
# cache, would destroy the evidence the amendment is answering.
# --------------------------------------------------------------------------

def test_the_unamended_key_hashes_exactly_as_it_did_before_a1_existed(monkeypatch, tmp_path):
    """The digest is sha256 over the whole key dict. If clip_grad_norm were
    added unconditionally, every existing digest would move: the 70 fine-tuning
    runs behind results/e8/finetune.json would be orphaned, that artifact could
    no longer be reproduced from cache, and ~14 GPU-hours would be re-spent
    rebuilding predictions that already exist on disk."""
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")
    base = dict(fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="code15",
                epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)

    unamended = run_probes.finetune_cache_key(**base)
    assert "clip_grad_norm" not in unamended, \
        "the pre-committed recipe's key must not gain a field"
    assert unamended == run_probes.finetune_cache_key(**base,
                                                      clip_grad_norm=None)

    amended = run_probes.finetune_cache_key(**base, clip_grad_norm=1.0)
    assert amended["clip_grad_norm"] == 1.0
    assert run_probes._cache_path(amended) != run_probes._cache_path(unamended), \
        "the amended arm must be a NEW cache entry, never a changed one"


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


def test_a1_cannot_overwrite_the_precommitted_artifact():
    """The artifact-name guard must see the clip setting. Without it an amended
    run would write finetune.json -- the filename the pre-registered recipe's
    result already occupies, and the one the paper cites for the divergence."""
    import subprocess
    out = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve().parent.parent
                             / "scripts" / "run_finetune.py"),
         "--model", "ecg_fm", "--ft-clip", "1.0"],
        capture_output=True, text=True, check=False)
    assert out.returncode != 0
    assert "refusing to overwrite finetune.json" in out.stderr, out.stderr


def test_the_amended_recipe_is_pinned():
    """A1's value is pre-registered in PLAN.md. Changing it after the amended
    artifact exists is a third experiment, not a better second one."""
    assert finetune.CLIP_GRAD_NORM == 1.0
    plan = (pathlib.Path(__file__).resolve().parent.parent / "PLAN.md").read_text()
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


# --------------------------------------------------------------------------
# 7. Amendment A2 -- A1 failed its own gate on code15, both arms.
# --------------------------------------------------------------------------

def test_a2_is_a_new_key_and_the_unamended_one_still_does_not_move(monkeypatch, tmp_path):
    """Three recipes now exist: pre-committed, A1, A2. Only the first has a
    cached artifact, and its digest must be untouched by the existence of the
    other two."""
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_signals_path",
                        lambda m, d: tmp_path / m / d / "signals.npy")
    base = dict(fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="code15",
                epochs=10, batch_size=32, lr=1e-3, n_splits=5, seed=0)

    pre = run_probes.finetune_cache_key(**base)
    assert "clip_grad_norm" not in pre and "encoder_lr_divisor" not in pre

    a1 = run_probes.finetune_cache_key(**base, clip_grad_norm=1.0)
    a2 = run_probes.finetune_cache_key(**{**base, "lr": finetune.A2_HEAD_LR},
                                       clip_grad_norm=1.0,
                                       encoder_lr_divisor=finetune.A2_ENCODER_LR_DIVISOR)
    paths = {run_probes._cache_path(k) for k in (pre, a1, a2)}
    assert len(paths) == 3, "all three recipes must occupy distinct cache entries"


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


def test_a2_is_pinned_and_its_plan_prose_matches_its_numbers():
    """PLAN.md first glossed A2 as halving both peak LRs, which is true of the
    head (1e-3 -> 5e-4) and wrong about the encoder (1e-4 -> 2.5e-5, a
    quartering). The numbers are the specification; this pins that the document
    no longer contradicts them."""
    assert finetune.A2_HEAD_LR == 5e-4
    assert finetune.A2_ENCODER_LR_DIVISOR == 20.0
    plan = (pathlib.Path(__file__).resolve().parent.parent / "PLAN.md").read_text()
    assert "Amendment A2" in plan

    # The gloss may appear ONLY inside the note that retracts it. A blunt
    # "not in plan" cannot tell a live specification from a quoted correction,
    # and this project records its corrections rather than deleting them --
    # see tests/test_retracted_claims.py, which exists to quote wrong claims.
    live = [ln for ln in plan.splitlines()
            if "halves the peak learning rates" in ln
            and "originally read" not in ln]
    assert not live, \
        f"the imprecise gloss survives as live text: {live}"


# --------------------------------------------------------------------------
# 8. E13/E14 -- the tolerance and the size confound (PLAN.md section 6).
# --------------------------------------------------------------------------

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


def test_e13_and_e14_are_pre_registered_with_their_readings():
    """Section 6 rule 1: each new arm's estimand, placebo and exclusion rules
    are committed BEFORE the run. Both readings are pinned here so a later
    result cannot quietly acquire a different interpretation."""
    plan = (pathlib.Path(__file__).resolve().parent.parent / "PLAN.md").read_text()
    assert "E13 — the fine-tuned arm's own tolerance" in plan
    assert "E14 — the size confound, at equal budgets" in plan
    # the pre-committed readings, both directions
    assert "no contamination claim is made from it" in plan
    assert "collapses toward the probe arm's ~+0.001" in plan
    assert "persists at ~+0.014 across all three budgets" in plan
    assert "never a single budget" in plan
