"""Unit tests for the E2 driver's pure estimand-assembly logic.

results/embeddings and results/prepared do not exist on this machine (no
datasets, no cluster-built ecg_fm), so scripts/run_probes.py cannot be run
end-to-end here. What CAN be tested without any files on disk is
``assemble_model_result`` -- the exact partition-and-subtract logic that
turns per-dataset scores into the paper's headline number. A mutation that
inverts the in-corpus/held-out partition (e.g. swaps the ternary branches)
would silently flip the sign of the reported contamination gap; the tests
below pin exact dict membership and an exact gap value so that mutation
fails loudly instead.
"""
import importlib.util
import pathlib

import numpy as np
import pytest

from ecgcontam.corpora import CORPORA

# scripts/ is not an importable package (no __init__.py, and pyproject.toml
# is out of scope to touch to add a pythonpath entry for it), so load
# run_probes.py directly from its file path instead of relying on sys.path.
_SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "run_probes.py"
_spec = importlib.util.spec_from_file_location("run_probes", _SCRIPT_PATH)
run_probes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_probes)

_first_available = run_probes._first_available
assemble_model_result = run_probes.assemble_model_result


def test_partition_puts_each_dataset_on_the_correct_side_for_ecg_fm():
    # ecg_fm (from corpora.CORPORA) pretrains on ptbxl and holds out code15.
    fm_scores = {"ptbxl": 0.90, "code15": 0.70}
    baselines = {"ptbxl": 0.80, "code15": 0.75}

    result = assemble_model_result("ecg_fm", ["ptbxl", "code15"], fm_scores, baselines)

    assert result["in_corpus"] == pytest.approx({"ptbxl": 0.10})
    assert result["held_out"] == pytest.approx({"code15": -0.05})
    assert "code15" not in result["in_corpus"]
    assert "ptbxl" not in result["held_out"]


def test_gap_is_mean_in_corpus_minus_mean_held_out_not_the_reverse():
    """Pins the exact estimand value and sign. If the in-corpus/held-out
    partition were inverted (a plausible single-token mutation: swapping
    which dict receives which value), this would compute
    mean(held_out) - mean(in_corpus) == -0.15 instead of +0.15 -- an exact
    assertion here, not just a sign check, so the mutant fails visibly."""
    fm_scores = {"ptbxl": 0.90, "code15": 0.70}
    baselines = {"ptbxl": 0.80, "code15": 0.75}

    result = assemble_model_result("ecg_fm", ["ptbxl", "code15"], fm_scores, baselines)

    assert result["gap"] == pytest.approx(0.15)


def test_partition_covers_multiple_in_corpus_and_held_out_datasets():
    datasets = ["ptbxl", "cpsc", "chapman", "code15"]
    fm_scores = {ds: 0.8 for ds in datasets}
    baselines = {"ptbxl": 0.7, "cpsc": 0.75, "chapman": 0.6, "code15": 0.79}

    result = assemble_model_result("ecg_fm", datasets, fm_scores, baselines)

    assert set(result["in_corpus"]) == {"ptbxl", "cpsc", "chapman"}
    assert set(result["held_out"]) == {"code15"}
    expected_gap = np.mean([0.1, 0.05, 0.2]) - np.mean([0.01])
    assert result["gap"] == pytest.approx(expected_gap)


def test_ecg_fm_and_hubert_ecg_agree_on_corpora_module_for_sanity():
    # Not a run_probes test per se -- just confirms the fixture models used
    # above actually exist in the E1 map this module partitions against.
    assert "ecg_fm" in CORPORA
    assert "ptbxl" in CORPORA["ecg_fm"]
    assert "code15" in CORPORA["ecg_fm"]


def test_first_available_raises_clear_error_when_no_model_directory_has_the_file(tmp_path):
    root = tmp_path / "embeddings"
    root.mkdir()
    (root / "some_model" / "ptbxl").mkdir(parents=True)
    # some_model/ptbxl exists but has no labels.npy in it.

    with pytest.raises(FileNotFoundError, match="ptbxl"):
        _first_available(root, "ptbxl", "labels.npy")


def test_first_available_finds_file_under_any_model_directory(tmp_path):
    root = tmp_path / "embeddings"
    model_dir = root / "hubert_ecg" / "ptbxl"
    model_dir.mkdir(parents=True)
    (model_dir / "labels.npy").write_bytes(b"not really an npy but presence is enough")

    found = _first_available(root, "ptbxl", "labels.npy")

    assert found == model_dir / "labels.npy"
