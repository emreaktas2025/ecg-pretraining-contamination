"""Pure-Python tests for scripts/verify_code15_shard.py and
scripts/verify_code15_exams_csv.py -- the standalone verifiers
scripts/slurm/lib_code15.sh's verify_and_mark_* functions call. Testing
`verify_shard`/`verify_exams_csv` directly (rather than only through the
shell wrapper, which tests/test_lib_code15.py covers) pins the exact
conditions each one accepts/rejects.
"""
import importlib.util
import pathlib
import zipfile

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
code15_zip_ops = _load("code15_zip_ops", "code15_zip_ops.py")


# --- verify_code15_shard.verify_shard ---------------------------------------
#
# The invariant this checks against is subset-coverage (every exam_id
# exams.csv references for a shard is present in that shard's HDF5), NOT
# equality of counts -- live staging (job 1778038) showed the real shards
# ship a handful of exam_id entries exams.csv never references, which is
# harmless (load_code15 only ever looks up ids it finds in exams.csv). See
# scripts/verify_code15_shard.py's module docstring for the full story.

SHARD_NAME = "exams_part0.hdf5"


def _shard_csv(tmp_path, exam_ids, shard_name=SHARD_NAME, filename="exams.csv"):
    path = tmp_path / filename
    pd.DataFrame({
        "exam_id": exam_ids,
        "trace_file": [shard_name] * len(exam_ids),
    }).to_csv(path, index=False)
    return path


def _shard_hdf5(tmp_path, exam_ids, n_tracings=None, filename="s.hdf5"):
    path = tmp_path / filename
    n_tracings = len(exam_ids) if n_tracings is None else n_tracings
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array(exam_ids))
        fh.create_dataset("tracings", data=np.random.randn(n_tracings, 4096, 12).astype("f4"))
    return path


def test_verify_shard_accepts_exact_match(tmp_path):
    hdf5 = _shard_hdf5(tmp_path, [1, 2, 3])
    csv_path = _shard_csv(tmp_path, [1, 2, 3])
    n_hdf5, n_extra = verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)
    assert (n_hdf5, n_extra) == (3, 0)


def test_verify_shard_accepts_a_strict_superset_of_csv_rows(tmp_path):
    """The exact regression this fix targets: 11 HDF5 exam_id entries for
    only 10 exams.csv rows referencing this shard (job 1778038's real shape,
    scaled down) must VERIFY SUCCESSFULLY, reporting the extra entry as
    informational, not as a failure."""
    hdf5 = _shard_hdf5(tmp_path, list(range(11)))          # 11 in the HDF5
    csv_path = _shard_csv(tmp_path, list(range(10)))       # only 10 referenced
    n_hdf5, n_extra = verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)
    assert (n_hdf5, n_extra) == (11, 1)


def test_verify_shard_rejects_a_missing_csv_referenced_exam_id(tmp_path):
    hdf5 = _shard_hdf5(tmp_path, [1, 2])
    csv_path = _shard_csv(tmp_path, [1, 2, 3])   # csv references 3, hdf5 doesn't have it
    with pytest.raises(ValueError, match=r"missing 1 exam_id"):
        verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)


def test_verify_shard_rejects_duplicate_exam_id(tmp_path):
    hdf5 = _shard_hdf5(tmp_path, [1, 2, 2])   # duplicate 2
    csv_path = _shard_csv(tmp_path, [1, 2])
    with pytest.raises(ValueError, match="duplicate exam_id"):
        verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)


def test_verify_shard_rejects_exam_id_tracings_length_mismatch(tmp_path):
    hdf5 = _shard_hdf5(tmp_path, [1, 2, 3], n_tracings=2)   # 3 exam_ids, 2 tracings
    csv_path = _shard_csv(tmp_path, [1, 2])
    with pytest.raises(ValueError, match="lengths must agree"):
        verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)


def test_verify_shard_rejects_missing_datasets(tmp_path):
    path = tmp_path / "s.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        # no "tracings" dataset
    csv_path = _shard_csv(tmp_path, [1, 2, 3])
    with pytest.raises(ValueError, match="exam_id/tracings"):
        verify_code15_shard.verify_shard(str(path), str(csv_path), SHARD_NAME)


def test_verify_shard_rejects_a_non_hdf5_file(tmp_path):
    path = tmp_path / "s.hdf5"
    path.write_bytes(b"not hdf5 at all")
    csv_path = _shard_csv(tmp_path, [1, 2, 3])
    with pytest.raises(OSError):
        verify_code15_shard.verify_shard(str(path), str(csv_path), SHARD_NAME)


def test_verify_shard_ignores_rows_for_other_shards(tmp_path):
    """Only rows whose trace_file matches this shard should be required --
    rows for other shards must not be treated as missing."""
    hdf5 = _shard_hdf5(tmp_path, [1, 2])
    csv_path = tmp_path / "exams.csv"
    pd.DataFrame({
        "exam_id": [1, 2, 99],
        "trace_file": [SHARD_NAME, SHARD_NAME, "exams_part1.hdf5"],
    }).to_csv(csv_path, index=False)
    n_hdf5, n_extra = verify_code15_shard.verify_shard(str(hdf5), str(csv_path), SHARD_NAME)
    assert (n_hdf5, n_extra) == (2, 0)


def test_verify_shard_cli_exits_nonzero_on_corruption(tmp_path, capsys):
    path = tmp_path / "s.hdf5"
    path.write_bytes(b"not hdf5 at all")
    csv_path = _shard_csv(tmp_path, [1, 2, 3])
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["verify_code15_shard.py", str(path), str(csv_path), SHARD_NAME]
        with pytest.raises(SystemExit) as exc:
            verify_code15_shard.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code != 0


def test_verify_shard_cli_exits_zero_on_superset(tmp_path, capsys):
    hdf5 = _shard_hdf5(tmp_path, list(range(11)))
    csv_path = _shard_csv(tmp_path, list(range(10)))
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["verify_code15_shard.py", str(hdf5), str(csv_path), SHARD_NAME]
        verify_code15_shard.main()   # must not raise/exit
    finally:
        sys.argv = old_argv
    out = capsys.readouterr().out
    assert "OK" in out and "1 HDF5 exam(s) not referenced" in out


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


# --- code15_zip_ops: stdlib zipfile replacement for `unzip -t` / `unzip -oj`
#
# Job 1779485 (live staging) failed with "unzip: command not found" on a
# `preempt` node -- unzip availability varies per-node on that partition,
# and the earlier "truncated/corrupt, wget -c will resume" message was
# wrong: the archive was fine, the TOOL was missing. This module removes
# the `unzip` dependency (stdlib `zipfile` is guaranteed present in the
# project's own venv) and keeps genuine DATA problems (bad CRC, unsafe
# member) separate from ENVIRONMENT problems (can't open/write the path).

MEMBER_NAME = "exams_part0.hdf5"


def _valid_zip(tmp_path, content: bytes = b"not really hdf5 but that's fine here",
               member_name: str = MEMBER_NAME, filename: str = "shard.zip") -> pathlib.Path:
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(zipfile.ZipInfo(member_name), content, compress_type=zipfile.ZIP_STORED)
    return path


def _corrupt_crc_zip(tmp_path, member_name: str = MEMBER_NAME) -> pathlib.Path:
    """A real zip, structurally intact, but with one byte flipped inside a
    STORED (uncompressed) member's data -- this breaks that member's CRC32
    without changing any length/offset elsewhere in the file, i.e. exactly
    the shape of real bit-rot/transfer corruption `unzip -t` was there to
    catch, reproduced without needing an actual truncated 2.67 GB download."""
    content = b"HDF5-ish-binary-content" * 100
    path = _valid_zip(tmp_path, content=content, member_name=member_name,
                       filename="corrupt.zip")
    raw = bytearray(path.read_bytes())
    idx = raw.find(content[:20])
    assert idx != -1, "test setup: could not locate stored member bytes to corrupt"
    raw[idx + 5] ^= 0xFF
    path.write_bytes(bytes(raw))
    return path


def test_test_integrity_accepts_a_valid_zip(tmp_path):
    path = _valid_zip(tmp_path)
    code15_zip_ops.test_integrity(str(path))   # must not raise


def test_test_integrity_rejects_a_genuinely_corrupt_zip(tmp_path):
    """The direct regression target: a real CRC failure must be caught and
    reported as a DATA problem (member name + 'corrupt'), not silently
    accepted and not reported as anything environmental."""
    path = _corrupt_crc_zip(tmp_path)
    with pytest.raises(ValueError, match=r"CRC check"):
        code15_zip_ops.test_integrity(str(path))


def test_extract_flat_places_a_nested_member_at_dest_root_by_basename(tmp_path):
    """exams.csv's trace_file values are bare names like exams_part0.hdf5,
    and load_code15 resolves shards as spec.root / trace_file -- so a
    member stored under an internal directory in the archive must still
    land flat at dest_root/basename, not dest_root/nested/dir/basename."""
    content = b"tracing bytes"
    src = tmp_path / "nested.zip"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("nested/dir/exams_part0.hdf5", content)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    written = code15_zip_ops.extract_flat(str(src), str(dest_root))

    assert written == ["exams_part0.hdf5"]
    flat_path = dest_root / "exams_part0.hdf5"
    assert flat_path.is_file()
    assert flat_path.read_bytes() == content
    assert not (dest_root / "nested").exists(), (
        "extraction must be FLAT -- no internal archive directory structure "
        "may be recreated under dest_root"
    )


def test_extract_flat_rejects_a_dotdot_member_without_escaping(tmp_path):
    src = tmp_path / "evil.zip"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("../evil.hdf5", b"malicious")
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    with pytest.raises(code15_zip_ops.UnsafeArchiveMember, match=r"\.\."):
        code15_zip_ops.extract_flat(str(src), str(dest_root))

    assert not (tmp_path / "evil.hdf5").exists(), (
        "a '..' member must be rejected outright, not extracted anywhere "
        "-- including escaping dest_root into its parent"
    )
    assert list(dest_root.iterdir()) == [], "nothing should be written into dest_root either"


def test_extract_flat_rejects_an_absolute_path_member_without_escaping(tmp_path):
    src = tmp_path / "evil_abs.zip"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("/etc/evil.hdf5", b"malicious")
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    with pytest.raises(code15_zip_ops.UnsafeArchiveMember, match="absolute"):
        code15_zip_ops.extract_flat(str(src), str(dest_root))

    assert not pathlib.Path("/etc/evil.hdf5").exists()
    assert list(dest_root.iterdir()) == []


def test_zip_ops_cli_reports_data_problem_for_corrupt_zip(tmp_path):
    path = _corrupt_crc_zip(tmp_path)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["code15_zip_ops.py", str(path), str(dest_root)]
        with pytest.raises(SystemExit) as exc:
            code15_zip_ops.main()
    finally:
        sys.argv = old_argv
    assert exc.value.code != 0
    assert "DATA problem" in str(exc.value.code)
    assert list(dest_root.iterdir()) == [], "a failed integrity test must extract nothing"


def test_zip_ops_cli_succeeds_for_a_valid_zip(tmp_path):
    path = _valid_zip(tmp_path)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["code15_zip_ops.py", str(path), str(dest_root)]
        code15_zip_ops.main()   # must not raise
    finally:
        sys.argv = old_argv
    assert (dest_root / MEMBER_NAME).is_file()
