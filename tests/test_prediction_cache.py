"""The on-disk prediction cache, and the ways a cache can be worse than none.

Three runs died after hours of H100 with nothing kept -- 1874850 (72 min),
1878116 (23 min) and 1880231 (4h28) -- in every case with the fits themselves
fine and thrown away because the step after them raised. That is what the cache
is for.

But these arrays ARE the estimand: everything downstream re-scores them and
nothing refits. An entry returned for the wrong comparator would not fail, it
would produce a plausible wrong number under a settings block claiming
otherwise. So the tests that matter here are the ones about NOT returning
something.
"""
from __future__ import annotations

import importlib
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
run_probes = importlib.import_module("run_probes")


BASE = dict(fm_tag="ecg_fm", baseline_tag="ecg_fm", dataset="ptbxl",
            arch="small", recipe="original", epochs=30, batch_size=32,
            label_fraction=1.0, label_patients=None, min_steps=None, seeds=5)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(run_probes, "results_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path / "embeddings")
    monkeypatch.setattr(run_probes, "prepared_root", lambda: tmp_path / "prepared")
    monkeypatch.delenv(run_probes.CACHE_ENV, raising=False)
    for sub, name in (("embeddings/ecg_fm/ptbxl", "embeddings.npy"),
                      ("prepared/ecg_fm/ptbxl", "signals.npy")):
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / name).write_bytes(b"x" * 64)
    return tmp_path


def _dp(fill: float) -> run_probes.DatasetPredictions:
    return run_probes.DatasetPredictions(
        y=np.zeros((4, 2), np.float32),
        groups=np.array(["a", "a", "b", "b"]),
        fm=np.full((4, 2), fill, np.float32),
        baseline=np.full((5, 4, 2), fill, np.float32))


def _counting(fill=1.0):
    calls = []

    def build():
        calls.append(1)
        return _dp(fill)
    return build, calls


def test_a_second_call_with_the_same_key_does_not_refit(tree):
    key = run_probes.prediction_cache_key(**BASE)
    build, calls = _counting()
    a = run_probes.cached_dataset_predictions(key, build)
    b = run_probes.cached_dataset_predictions(key, build)
    assert len(calls) == 1
    assert np.array_equal(a.fm, b.fm)
    assert np.array_equal(a.groups, b.groups)


@pytest.mark.parametrize("field,value", [
    ("arch", "xresnet1d101"),
    ("recipe", "strong"),
    ("epochs", 40),
    ("batch_size", 128),
    ("label_fraction", 0.5),
    ("label_patients", 300),
    ("min_steps", 1000),
    ("seeds", 10),
    ("dataset", "ningbo"),
])
def test_every_setting_that_changes_the_arrays_changes_the_key(tree, field, value):
    """A settings field absent from the key is a silent wrong-number bug: the
    run completes, the artifact records the settings it was asked for, and the
    arrays came from a different fit."""
    build, calls = _counting()
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**BASE), build)
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**{**BASE, field: value}), build)
    assert len(calls) == 2, f"{field} does not participate in the cache key"


def test_the_two_arm_tags_are_distinguished(tree):
    """run_placebo reads the two arms from DIFFERENT directories -- that is the
    whole point of it. A key naming only one tag would serve a placebo entry to
    a real arm, or the reverse."""
    (tree / "embeddings/ecg_fm_randinit/ptbxl").mkdir(parents=True)
    (tree / "embeddings/ecg_fm_randinit/ptbxl/embeddings.npy").write_bytes(b"y" * 64)
    build, calls = _counting()
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**BASE), build)
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**{**BASE, "fm_tag": "ecg_fm_randinit"}),
        build)
    assert len(calls) == 2


def test_re_extracted_inputs_invalidate_the_entry(tree):
    """Re-running extraction rewrites embeddings.npy. An entry keyed only on
    settings would then be served against inputs it was not computed from."""
    build, calls = _counting()
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**BASE), build)
    emb = tree / "embeddings/ecg_fm/ptbxl/embeddings.npy"
    emb.write_bytes(b"z" * 128)          # different size, and a new mtime
    run_probes.cached_dataset_predictions(
        run_probes.prediction_cache_key(**BASE), build)
    assert len(calls) == 2


def test_a_missing_input_does_not_make_the_key_raise(tree):
    """Building the key happens BEFORE the fit, so a stat() failure here would
    replace the builder's specific, actionable error with a bare OSError from a
    layer the caller never asked for."""
    (tree / "embeddings/ecg_fm/ptbxl/embeddings.npy").unlink()
    key = run_probes.prediction_cache_key(**BASE)
    assert key["embeddings"][1] is None

    def build():
        raise FileNotFoundError("no embeddings for tag 'ecg_fm' on 'ptbxl'")
    with pytest.raises(FileNotFoundError, match="no embeddings for tag"):
        run_probes.cached_dataset_predictions(key, build)


def test_a_truncated_entry_is_refit_rather_than_read(tree):
    """A job killed mid-write leaves a partial file. Reading it partially would
    be the worst outcome; failing the whole run over a cache would be the
    second worst."""
    key = run_probes.prediction_cache_key(**BASE)
    build, calls = _counting()
    run_probes.cached_dataset_predictions(key, build)
    path = run_probes._cache_path(key)
    path.write_bytes(path.read_bytes()[:40])
    run_probes.cached_dataset_predictions(key, build)
    assert len(calls) == 2


def test_the_cache_can_be_turned_off(tree, monkeypatch):
    monkeypatch.setenv(run_probes.CACHE_ENV, "1")
    key = run_probes.prediction_cache_key(**BASE)
    build, calls = _counting()
    run_probes.cached_dataset_predictions(key, build)
    run_probes.cached_dataset_predictions(key, build)
    assert len(calls) == 2
    assert not (tree / "cache").exists()


def test_no_partial_file_survives_a_write(tree):
    key = run_probes.prediction_cache_key(**BASE)
    build, _ = _counting()
    run_probes.cached_dataset_predictions(key, build)
    assert not list((tree / "cache" / "predictions").glob("*.tmp"))


def test_no_test_in_this_suite_writes_into_the_repository(tmp_path):
    """A standing guard, not a unit test.

    The cache writes under results_root(), and the first version of the
    run_placebo fixture patched embeddings_root but not results_root -- so the
    suite quietly wrote real .npz files into the repository's own
    results/cache/ while claiming to run against a tmp tree. Those files then
    got committed. A test that writes into the tree it is testing can corrupt
    the thing it is checking, and nothing else would have noticed.
    """
    repo = pathlib.Path(__file__).resolve().parent.parent
    stray = sorted((repo / "results" / "cache").rglob("*.npz"))
    assert not stray, (
        "the test suite wrote prediction-cache entries into the repository:\n  "
        + "\n  ".join(str(s.relative_to(repo)) for s in stray)
        + "\nA fixture is patching embeddings_root without also patching "
          "results_root and prepared_root.")
