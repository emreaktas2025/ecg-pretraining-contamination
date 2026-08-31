"""Unit tests for ``extract_embeddings.py --labels-only``.

Why this mode exists
--------------------
Labels are written by the embedding extractor, so a correction to the SNOMED
mapping (``labels.SNOMED_TO_CLASS``) invalidates every ``labels.npy`` on
/scratch even though not one embedding changed -- the encoder never sees a
label. Re-running the H100 array to fix a label column is hours of GPU for a
transformation that touches no GPU.

``--labels-only`` re-derives labels and patient ids through the SAME loader,
skips the model entirely, and rewrites the two label arrays in place.

The mode is only safe if the rewritten labels stay row-aligned with the
embeddings already on disk, and that alignment is invisible if it breaks: a
shorter or longer label array silently re-pairs every record with some other
record's diagnosis, and the probes downstream would report a plausible,
entirely meaningless AUROC. So the row-count guard, and the refusal to write
where no embeddings exist, are the two properties this file actually pins.
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "extract_embeddings", _SCRIPTS / "extract_embeddings.py")
extract_embeddings_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(extract_embeddings_script)

from ecgcontam.datasets.registry import Batch

N_RECORDS, N_CLASSES, N_DIM = 6, 6, 4
TAG = "ecg_fm/ningbo"


def _stub_batch(n: int = N_RECORDS, label_fill: float = 1.0) -> Batch:
    return Batch(
        signals=np.zeros((n, 12, 32), dtype=np.float32),
        labels=np.full((n, N_CLASSES), label_fill, dtype=np.float32),
        patient_ids=np.array([f"p{i}" for i in range(n)]),
        dataset="ningbo",
    )


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ECGCONTAM_RESULTS", str(tmp_path))
    # DATASETS resolves its roots eagerly from $ECGCONTAM_DATA; nothing here
    # reads a raw record (the loader is stubbed), so any path satisfies it.
    monkeypatch.setenv("ECGCONTAM_DATA", str(tmp_path / "data"))
    return tmp_path


def _seed_existing_pair(results_dir: pathlib.Path, n: int = N_RECORDS) -> pathlib.Path:
    """The state --labels-only expects to find: an extraction that already ran."""
    d = results_dir / "embeddings" / TAG
    d.mkdir(parents=True)
    np.save(d / "embeddings.npy", np.arange(n * N_DIM, dtype=np.float32).reshape(n, N_DIM))
    np.save(d / "labels.npy", np.zeros((n, N_CLASSES), dtype=np.float32))
    np.save(d / "patient_ids.npy", np.array(["stale"] * n))
    return d


def _run(monkeypatch, batch: Batch, argv: list[str]) -> None:
    monkeypatch.setattr(extract_embeddings_script, "_load_batch",
                        lambda dspec, spec, limit: batch)

    def _no_model(*a, **k):
        raise AssertionError("--labels-only must not load a checkpoint")

    monkeypatch.setattr(extract_embeddings_script, "load_model", _no_model)
    monkeypatch.setattr(extract_embeddings_script, "extract_embeddings", _no_model)
    monkeypatch.setattr(sys, "argv", ["extract_embeddings.py", *argv])
    extract_embeddings_script.main()


BASE_ARGV = ["--model", "ecg_fm", "--dataset", "ningbo", "--labels-only"]


def test_rewrites_labels_and_patient_ids_without_touching_the_model(
        results_dir, monkeypatch):
    d = _seed_existing_pair(results_dir)
    before = np.load(d / "embeddings.npy")

    _run(monkeypatch, _stub_batch(), BASE_ARGV)

    assert np.array_equal(np.load(d / "labels.npy"),
                          np.ones((N_RECORDS, N_CLASSES), dtype=np.float32))
    assert list(np.load(d / "patient_ids.npy")) == [f"p{i}" for i in range(N_RECORDS)]
    # The embeddings are the thing we are refusing to recompute; they must be
    # byte-identical afterwards, not merely present.
    assert np.array_equal(np.load(d / "embeddings.npy"), before)


def test_refuses_when_the_reloaded_batch_has_a_different_row_count(
        results_dir, monkeypatch):
    d = _seed_existing_pair(results_dir, n=N_RECORDS)
    stale = np.load(d / "labels.npy")

    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, _stub_batch(n=N_RECORDS - 1), BASE_ARGV)
    assert "row" in str(excinfo.value).lower()

    # Refusing means leaving disk exactly as it was -- a half-written pair is
    # worse than no rewrite, because nothing downstream would detect it.
    assert np.array_equal(np.load(d / "labels.npy"), stale)
    assert list(np.load(d / "patient_ids.npy")) == ["stale"] * N_RECORDS


def test_refuses_when_no_extraction_exists_to_realign_against(results_dir, monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, _stub_batch(), BASE_ARGV)
    assert "embeddings.npy" in str(excinfo.value)
    assert not (results_dir / "embeddings" / TAG / "labels.npy").exists()


def test_random_init_tag_is_rewritten_separately_from_the_pretrained_one(
        results_dir, monkeypatch):
    """``ecg_fm`` and ``ecg_fm_randinit`` are different directories and the
    placebo estimand reads the second one, so a label fix that only reached the
    pretrained tag would leave the placebo comparing against stale labels."""
    pretrained = _seed_existing_pair(results_dir)
    randinit = results_dir / "embeddings" / "ecg_fm_randinit" / "ningbo"
    randinit.mkdir(parents=True)
    np.save(randinit / "embeddings.npy", np.zeros((N_RECORDS, N_DIM), dtype=np.float32))
    np.save(randinit / "labels.npy", np.zeros((N_RECORDS, N_CLASSES), dtype=np.float32))
    np.save(randinit / "patient_ids.npy", np.array(["stale"] * N_RECORDS))

    _run(monkeypatch, _stub_batch(), [*BASE_ARGV, "--random-init"])

    assert np.array_equal(np.load(randinit / "labels.npy"),
                          np.ones((N_RECORDS, N_CLASSES), dtype=np.float32))
    # The pretrained tag is a separate run and must not have been touched.
    assert np.array_equal(np.load(pretrained / "labels.npy"),
                          np.zeros((N_RECORDS, N_CLASSES), dtype=np.float32))


def test_save_prepared_is_rejected_because_it_would_rewrite_signals(
        results_dir, monkeypatch):
    _seed_existing_pair(results_dir)
    with pytest.raises(SystemExit):
        _run(monkeypatch, _stub_batch(), [*BASE_ARGV, "--save-prepared"])


def test_labels_only_flag_is_actually_wired_up(capsys, results_dir, monkeypatch):
    """Guards the other tests: every refusal above raises SystemExit, which an
    unrecognised argparse flag also raises. This one fails loudly if the flag
    stops existing."""
    _seed_existing_pair(results_dir)
    _run(monkeypatch, _stub_batch(), BASE_ARGV)
    assert "labels rewritten" in capsys.readouterr().out
