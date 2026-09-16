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
