"""Pure-Python tests for scripts/verify_code15_shard.py and
scripts/verify_code15_exams_csv.py -- the standalone verifiers
scripts/slurm/lib_code15.sh's verify_and_mark_* functions call. Testing
`verify_shard`/`verify_exams_csv` directly (rather than only through the
shell wrapper, which tests/test_lib_code15.py covers) pins the exact
conditions each one accepts/rejects.
"""
import importlib.util
import pathlib

import h5py
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_code15_shard = _load("verify_code15_shard", "verify_code15_shard.py")
verify_code15_exams_csv = _load("verify_code15_exams_csv", "verify_code15_exams_csv.py")


# --- verify_code15_shard.verify_shard ---------------------------------------

def test_verify_shard_accepts_a_correct_shard(tmp_path):
    path = tmp_path / "s.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        fh.create_dataset("tracings", data=np.random.randn(3, 4096, 12).astype("f4"))
    verify_code15_shard.verify_shard(str(path), 3)   # must not raise


def test_verify_shard_rejects_wrong_exam_count(tmp_path):
    path = tmp_path / "s.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2]))
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
    with pytest.raises(ValueError, match="expected exactly 3"):
        verify_code15_shard.verify_shard(str(path), 3)


def test_verify_shard_rejects_missing_datasets(tmp_path):
    path = tmp_path / "s.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        # no "tracings" dataset
    with pytest.raises(ValueError, match="exam_id/tracings"):
        verify_code15_shard.verify_shard(str(path), 3)


def test_verify_shard_rejects_a_non_hdf5_file(tmp_path):
    path = tmp_path / "s.hdf5"
    path.write_bytes(b"not hdf5 at all")
    with pytest.raises(OSError):
        verify_code15_shard.verify_shard(str(path), 3)


def test_verify_shard_cli_exits_nonzero_on_corruption(tmp_path, capsys):
    path = tmp_path / "s.hdf5"
    path.write_bytes(b"not hdf5 at all")
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["verify_code15_shard.py", str(path), "3"]
        with pytest.raises(SystemExit) as exc:
            verify_code15_shard.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code != 0


# --- verify_code15_exams_csv.verify_exams_csv -------------------------------

REQUIRED_COLUMNS = ["exam_id", "age", "is_male", "patient_id", "trace_file",
                    "1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]


def _csv(tmp_path, n_rows, shards):
    rows = [{
        "exam_id": i, "age": 50, "is_male": 1, "patient_id": 1000 + i,
        "trace_file": shards[i % len(shards)], "1dAVb": 0, "RBBB": 0,
        "LBBB": 0, "SB": 0, "AF": 0, "ST": 0,
    } for i in range(n_rows)]
    path = tmp_path / "exams.csv"
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(path, index=False)
    return path


def test_verify_exams_csv_accepts_a_correct_file(tmp_path):
    path = _csv(tmp_path, 4, ["exams_part0.hdf5", "exams_part1.hdf5"])
    n = verify_code15_exams_csv.verify_exams_csv(
        str(path), 4, ["exams_part0.hdf5", "exams_part1.hdf5"])
    assert n == 4


def test_verify_exams_csv_rejects_wrong_row_count(tmp_path):
    path = _csv(tmp_path, 2, ["exams_part0.hdf5"])
    with pytest.raises(ValueError, match="expected exactly 4"):
        verify_code15_exams_csv.verify_exams_csv(str(path), 4, ["exams_part0.hdf5"])


def test_verify_exams_csv_rejects_missing_shard_coverage(tmp_path):
    path = _csv(tmp_path, 2, ["exams_part0.hdf5"])
    with pytest.raises(ValueError, match="exams_part1.hdf5"):
        verify_code15_exams_csv.verify_exams_csv(
            str(path), 2, ["exams_part0.hdf5", "exams_part1.hdf5"])


def test_verify_exams_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "exams.csv"
    pd.DataFrame({"exam_id": [1, 2], "trace_file": ["exams_part0.hdf5"] * 2}).to_csv(
        path, index=False)
    with pytest.raises(ValueError, match="missing expected column"):
        verify_code15_exams_csv.verify_exams_csv(str(path), 2, ["exams_part0.hdf5"])


def test_verify_exams_csv_cli_exits_nonzero_on_truncation(tmp_path):
    path = _csv(tmp_path, 2, ["exams_part0.hdf5"])
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["verify_code15_exams_csv.py", str(path), "999", "exams_part0.hdf5"]
        with pytest.raises(SystemExit) as exc:
            verify_code15_exams_csv.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code != 0
