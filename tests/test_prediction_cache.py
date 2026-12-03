"""Protects: the prediction cache key: a placebo shares its real arm's baseline, and changed settings never reuse stale predictions."""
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
            label_fraction=1.0, label_patients=None, min_steps=None)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(run_probes, "results_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: tmp_path / "embeddings")
    monkeypatch.setattr(run_probes, "prepared_root", lambda: tmp_path / "prepared")
    monkeypatch.delenv(run_probes.CACHE_ENV, raising=False)
    for tag in ("ecg_fm", "ecg_fm_randinit"):
        for sub, names in ((f"embeddings/{tag}/ptbxl", ("embeddings.npy", "labels.npy")),
                           (f"prepared/{tag}/ptbxl", ("signals.npy",))):
            d = tmp_path / sub
            d.mkdir(parents=True, exist_ok=True)
            for n in names:
                (d / n).write_bytes(b"x" * 64)
    return tmp_path


def _arrays():
    return (np.zeros((4, 2), np.float32),
            np.array(["a", "a", "b", "b"]),
            np.full((4, 2), 1.0, np.float32),
            np.full((5, 4, 2), 1.0, np.float32))


def _spy():
    """A builder set that records which arms were actually computed."""
    calls = {"labels": 0, "fm": 0, "baseline": 0}
    y, g, fm, bl = _arrays()

    def load_labels():
        calls["labels"] += 1
        return y, g

    def build_fm(_y, _g):
        calls["fm"] += 1
        return fm

    def build_baseline(_y, _g):
        calls["baseline"] += 1
        return bl
    return calls, load_labels, build_fm, build_baseline


def _run(**over):
    calls, load_labels, build_fm, build_baseline = _spy()
    kw = {**BASE, **over}
    dp = run_probes.cached_dataset_predictions(
        load_labels=load_labels, build_fm=build_fm,
        build_baseline=build_baseline, **kw)
    return calls, dp


def test_a_placebo_reuses_its_real_arms_comparator(tree):
    """THE POINT OF THE SPLIT.

    A real arm and its placebo differ in exactly one thing -- the directory the
    embeddings are read from -- and everything else is held identical because
    that is what makes the placebo a control. So the comparator computation is
    bit-for-bit shared, and it is the expensive half: five seeds of CNN
    training against a logistic regression on frozen embeddings. The first
    version of this cache keyed one entry per DatasetPredictions and paid for
    it twice in every paired job.
    """
    real, _ = _run()
    placebo, _ = _run(fm_tag="ecg_fm_randinit")
    assert real["baseline"] == 1 and real["fm"] == 1
    assert placebo["baseline"] == 0, (
        "the placebo retrained the comparator; the split is not working and "
        "every paired job costs twice what it should")
    assert placebo["fm"] == 1, (
        "the placebo reused the real arm's PROBE, which would mean the "
        "random-init embeddings were never read -- far worse than the waste "
        "this split removes")


@pytest.mark.parametrize("field,value", [
    ("arch", "xresnet1d101"),
    ("recipe", "strong"),
    ("epochs", 40),
    ("batch_size", 128),
    ("min_steps", 1000),
    ("label_fraction", 0.5),
    ("label_patients", 300),
    ("baseline_tag", "ecg_fm_randinit"),
    ("dataset", "ningbo"),
])
def test_every_setting_the_comparator_depends_on_changes_its_key(tree, field, value):
    """A settings field absent from the key is a silent wrong-number bug: the
    run completes, the artifact records the settings it was asked for, and the
    arrays came from a different fit."""
    if field == "dataset":
        d = tree / "prepared" / "ecg_fm" / "ningbo"
        d.mkdir(parents=True, exist_ok=True)
        (d / "signals.npy").write_bytes(b"x" * 64)
        e = tree / "embeddings" / "ecg_fm" / "ningbo"
        e.mkdir(parents=True, exist_ok=True)
        for n in ("embeddings.npy", "labels.npy"):
            (e / n).write_bytes(b"x" * 64)
    _run()
    second, _ = _run(**{field: value})
    assert second["baseline"] == 1, f"{field} does not reach the baseline key"


def test_re_extracted_inputs_invalidate_the_entry(tree):
    _run()
    (tree / "prepared/ecg_fm/ptbxl/signals.npy").write_bytes(b"z" * 128)
    second, _ = _run()
    assert second["baseline"] == 1


