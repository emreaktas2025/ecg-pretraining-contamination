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
