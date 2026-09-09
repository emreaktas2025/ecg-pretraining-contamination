"""Tests for scripts/verify_staging.py's checking logic.

scripts/ is not an importable package (no __init__.py, and pyproject.toml is
out of scope to touch), so this loads verify_staging.py directly from its
file path -- the same pattern tests/test_run_probes.py uses for
scripts/run_probes.py.

These build small synthetic "staged" directories with tmp_path, exactly like
tests/test_datasets.py's fixtures for the real loaders, so `check_dataset`
runs its real DatasetCheckFailed / loader / label-prevalence logic rather
than anything mocked out.
"""
import importlib.util
import pathlib
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import wfdb

from ecgcontam.datasets.registry import DatasetSpec
from ecgcontam.preprocess import STANDARD_LEADS

_SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "verify_staging.py"
_spec = importlib.util.spec_from_file_location("verify_staging", _SCRIPT_PATH)
verify_staging = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_staging)

check_dataset = verify_staging.check_dataset
DatasetCheckFailed = verify_staging.DatasetCheckFailed


def _write_wfdb_record(write_dir, record_name, dx="164889003,426177001"):
    sig = np.random.randn(5000, 12).astype(np.float32)
    wfdb.wrsamp(record_name, fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(write_dir), fmt=["16"] * 12,
                comments=["Age: 61", "Sex: Male", f"Dx: {dx}"])


# --- missing-dataset failures: must be loud and specific --------------------

def test_challenge_dataset_missing_root_fails_with_specific_message(tmp_path):
    spec = DatasetSpec("cpsc", tmp_path / "does_not_exist", patient_ids_available=False,
                       native_fs=500)
    with pytest.raises(DatasetCheckFailed, match="stage_challenge2021.sh"):
        check_dataset("cpsc", spec, limit=4)


def test_challenge_dataset_empty_root_fails_with_specific_message(tmp_path):
    spec = DatasetSpec("cpsc", tmp_path, patient_ids_available=False, native_fs=500)
    with pytest.raises(DatasetCheckFailed, match="no .hea files"):
        check_dataset("cpsc", spec, limit=4)


def test_code15_missing_exams_csv_fails_with_specific_message(tmp_path):
    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    with pytest.raises(DatasetCheckFailed, match="stage_code15.sh"):
        check_dataset("code15", spec, limit=4)


def test_ptbxl_missing_native_csv_fails_naming_r9_and_the_env_var(tmp_path):
    _write_wfdb_record(tmp_path, "HR00001")
    spec = DatasetSpec("ptbxl", tmp_path, patient_ids_available=True, native_fs=500)
    with pytest.raises(DatasetCheckFailed, match="PTBXL_NATIVE_CSV"):
        check_dataset("ptbxl", spec, limit=4)


# --- happy paths: real loader, real prevalence, real patient counts --------

def test_challenge_dataset_without_real_patient_ids_reports_record_eq_patient(tmp_path):
    _write_wfdb_record(tmp_path, "A0001", dx="164889003,426177001")   # AF + SB
    _write_wfdb_record(tmp_path, "A0002", dx="")
    spec = DatasetSpec("cpsc", tmp_path, patient_ids_available=False, native_fs=500)

    report = check_dataset("cpsc", spec, limit=10)

    assert report["record_count"] == 2
    assert report["patient_count"] == 2   # no real patient ids -> record == patient
    assert report["sample_size"] == 2
    assert report["signal_shape"] == (12, 1000)   # fs_out=100 * seconds=10
    assert report["sample_patient_count"] == 2
    assert report["label_prevalence_sample"]["AF"] == pytest.approx(0.5)
    assert report["label_prevalence_sample"]["SB"] == pytest.approx(0.5)
    assert report["label_prevalence_sample"]["ST"] == pytest.approx(0.0)


def test_challenge_dataset_limit_bounds_the_smoke_test_sample(tmp_path):
    for i in range(5):
        _write_wfdb_record(tmp_path, f"A000{i}")
    spec = DatasetSpec("cpsc", tmp_path, patient_ids_available=False, native_fs=500)

    report = check_dataset("cpsc", spec, limit=2)

    assert report["record_count"] == 5     # full inventory, unaffected by --limit
    assert report["sample_size"] == 2      # smoke test respects --limit


def test_ptbxl_reports_real_patient_counts_from_native_csv(tmp_path):
    """Records are named the way the Challenge redistribution actually names
    them ('HR#####'), and mapped by ecg_id -- NOT by any filename_hr/
    filename_lr stem (Controller Ruling R25)."""
    _write_wfdb_record(tmp_path, "HR00001")
    _write_wfdb_record(tmp_path, "HR00002")
    pd.DataFrame({
        "ecg_id": [1, 2], "patient_id": [1000, 1000],
        "filename_lr": ["records100/00000/00001_lr", "records100/00000/00002_lr"],
        "filename_hr": ["records500/00000/00001_hr", "records500/00000/00002_hr"],
    }).to_csv(tmp_path / "ptbxl_database.csv", index=False)
    spec = DatasetSpec("ptbxl", tmp_path, patient_ids_available=True, native_fs=500)

    report = check_dataset("ptbxl", spec, limit=10)

    assert report["record_count"] == 2
    assert report["patient_count"] == 1   # two records, one real patient
    assert report["sample_patient_count"] == 1


def test_ptbxl_drops_unmappable_ecg_ids_within_threshold(tmp_path, monkeypatch):
    """Regression test for Controller Ruling R25's motivating bug: a Challenge
    ecg_id absent from ptbxl_database.csv (e.g. one of the 38 real
    PTB-XL records the Challenge redistribution ships that canonical PTB-XL
    v1.0.3 dropped) is excluded from the loader smoke test's sample rather
    than raising, as long as it's within the drop threshold. This fixture's
    drop fraction (1/3) is well above the real 1% threshold, so the
    threshold is patched up here -- the real 1% cutoff's RAISE behaviour is
    covered directly in tests/test_datasets.py."""
    import ecgcontam.datasets.challenge as challenge_mod
    monkeypatch.setattr(challenge_mod, "_UNMAPPABLE_DROP_THRESHOLD", 0.5)

    _write_wfdb_record(tmp_path, "HR00001")
    _write_wfdb_record(tmp_path, "HR00002")
    _write_wfdb_record(tmp_path, "HR00003")   # ecg_id 3 has no CSV entry -> dropped
    pd.DataFrame({
        "ecg_id": [1, 2], "patient_id": [1000, 2000],
        "filename_lr": ["records100/00000/00001_lr", "records100/00000/00002_lr"],
        "filename_hr": ["records500/00000/00001_hr", "records500/00000/00002_hr"],
    }).to_csv(tmp_path / "ptbxl_database.csv", index=False)
    spec = DatasetSpec("ptbxl", tmp_path, patient_ids_available=True, native_fs=500)

    report = check_dataset("ptbxl", spec, limit=10)

    assert report["record_count"] == 3        # full inventory includes the unmappable record
    assert report["sample_size"] == 2          # but the smoke-test batch dropped it
    assert report["sample_patient_count"] == 2


def _write_code15_fixture(tmp_path, n_shards_hdf5):
    """Two exams per shard, alternating labels, real repeated patient id."""
    rows = []
    exam_id = 0
    for shard in n_shards_hdf5:
        with h5py.File(tmp_path / shard, "w") as fh:
            ids = [exam_id, exam_id + 1]
            fh.create_dataset("exam_id", data=np.array(ids))
            fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
        rows.append({"exam_id": exam_id, "patient_id": 500, "trace_file": shard,
                    "1dAVb": 1, "RBBB": 0, "LBBB": 0, "SB": 0, "AF": 0, "ST": 0})
        rows.append({"exam_id": exam_id + 1, "patient_id": 501, "trace_file": shard,
                    "1dAVb": 0, "RBBB": 0, "LBBB": 0, "SB": 0, "AF": 1, "ST": 0})
        exam_id += 2
    pd.DataFrame(rows).to_csv(tmp_path / "exams.csv", index=False)


def test_code15_happy_path_reports_real_patient_counts_and_prevalence(tmp_path):
    _write_code15_fixture(tmp_path, ["exams_part0.hdf5"])
    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)

    report = check_dataset("code15", spec, limit=10)

    assert report["record_count"] == 2
    assert report["patient_count"] == 2   # two exams, two distinct patients here
    assert report["sample_size"] == 2
    assert report["label_prevalence_sample"]["1dAVb"] == pytest.approx(0.5)
    assert report["label_prevalence_sample"]["AF"] == pytest.approx(0.5)


def test_code15_zero_limit_does_not_spuriously_fail(tmp_path):
    """--limit 0 is a legitimate (if unusual) request, not a staging bug --
    only a NONZERO limit returning an empty sample counts as a failure."""
    _write_code15_fixture(tmp_path, ["exams_part0.hdf5"])
    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)

    report = check_dataset("code15", spec, limit=0)
    assert report["sample_size"] == 0
    assert report["record_count"] == 2   # inventory still reflects the full staged corpus


# --- CLI-level: run against the REAL registry (nothing staged on this box) -

def test_main_against_the_real_registry_fails_loudly_for_every_dataset(capsys, monkeypatch, tmp_path):
    """ECGCONTAM_DATA points at a real, empty directory (Controller Ruling
    R24 made the variable required -- nothing staged there yet) -- main()
    must report all seven datasets as explicit failures (never silently
    skip any) and exit non-zero. This is also a live check of exactly the
    state this task starts from."""
    monkeypatch.setenv("ECGCONTAM_DATA", str(tmp_path))
    old_argv = sys.argv
    try:
        sys.argv = ["verify_staging.py", "--limit", "1"]
        with pytest.raises(SystemExit) as exc:
            verify_staging.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code == 1
    out = capsys.readouterr().out
    for name in ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]:
        assert f"FAILED: {name}" in out, f"{name} was not reported as an explicit failure"
    assert "summary: 0/8 datasets OK" in out


def test_main_reports_a_named_ecgcontam_data_error_for_every_dataset_when_unset(
        capsys, monkeypatch):
    """Controller Ruling R24: DATASETS[name] raises RuntimeError (naming
    ECGCONTAM_DATA) when the variable is unset. main() must catch that
    per-dataset -- not crash on the first dataset with an uncaught
    traceback -- so a human still gets a full, specific report for all
    seven datasets telling them exactly what to set."""
    monkeypatch.delenv("ECGCONTAM_DATA", raising=False)
    old_argv = sys.argv
    try:
        sys.argv = ["verify_staging.py", "--limit", "1"]
        with pytest.raises(SystemExit) as exc:
            verify_staging.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code == 1
    out = capsys.readouterr().out
    for name in ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]:
        assert f"FAILED: {name}" in out
    assert out.count("ECGCONTAM_DATA") >= 7, (
        "every one of the 7 datasets should name ECGCONTAM_DATA specifically "
        "in its failure message, not a generic/opaque error"
    )
    assert "summary: 0/8 datasets OK" in out
