"""Real control-flow tests for scripts/slurm/lib_code15.sh's `needs_fetch`,
`verify_and_mark_shard`, and `verify_and_mark_exams_csv`.

Controller review Finding 2: a reviewer mutated stage_code15.sh so the h5py
verification's exit code was silently swallowed (`... || true`), and every
existing test in tests/test_stage_scripts.py still passed -- those are text
assertions on token presence/ordering, which cannot observe that a shell
`if` actually gates a `touch`. These tests instead literally `source`
scripts/slurm/lib_code15.sh and CALL its functions against real fixture
files (a genuinely corrupt HDF5 file for the shard checks, a genuinely
truncated CSV for the exams.csv check), then assert on the function's own
exit status AND on whether the marker file actually exists on disk
afterward. That is real behavioural coverage of the "verify, THEN mark"
invariant, not a proxy for it.

Mutation check (done by hand during development, not committed as a test --
see the staging report for the transcript): sourcing a copy of
lib_code15.sh with `|| true` appended after the verify_code15_shard.py call
(the reviewer's exact mutation) makes `verify_and_mark_shard` return 0 and
WRITE the marker for the same corrupt fixture `test_corrupt_shard_gets_no_marker`
below uses -- i.e. that specific test fails under the reviewer's mutation,
confirming it discriminates.
"""
import os
import stat
import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = REPO_ROOT / "scripts" / "slurm" / "lib_code15.sh"


def _run_bash(script: str, cwd: Path, env: dict | None = None) -> subprocess.CompletedProcess:
    """Runs `script` in bash after sourcing lib_code15.sh, from `cwd`. `env`,
    if given, REPLACES the subprocess environment entirely (used to shadow
    PATH so a test can prove a real binary was never invoked, rather than
    just asserting it wasn't -- see test_test_and_extract_shard_zip_never_
    invokes_the_unzip_binary below)."""
    full = f'source "{LIB}"\n{script}\n'
    return subprocess.run(["bash", "-c", full], cwd=cwd, capture_output=True, text=True,
                           check=False, env=env)


# --- needs_fetch: pure decision logic, no network, no filesystem writes ----

def test_needs_fetch_true_when_marker_absent(tmp_path):
    marker = tmp_path / "marker"
    result = _run_bash(f'needs_fetch "{marker}" 0', cwd=tmp_path)
    assert result.returncode == 0


def test_needs_fetch_false_when_marker_present_and_not_forced(tmp_path):
    marker = tmp_path / "marker"
    marker.touch()
    result = _run_bash(f'needs_fetch "{marker}" 0', cwd=tmp_path)
    assert result.returncode == 1


def test_needs_fetch_true_when_forced_even_with_marker_present(tmp_path):
    marker = tmp_path / "marker"
    marker.touch()
    result = _run_bash(f'needs_fetch "{marker}" 1', cwd=tmp_path)
    assert result.returncode == 0


def test_needs_fetch_true_for_a_nonempty_truncated_file_with_no_marker(tmp_path):
    """This is Finding 1's exact scenario: a preemption-truncated download is
    NON-EMPTY (header intact, body cut short) -- the old buggy gate
    (`[ ! -s "$FULL_CSV" ]`) is false for this file and would skip
    re-fetching it forever. needs_fetch must say "yes, fetch" regardless of
    the file's own size/content, because it only looks at the marker."""
    truncated_csv = tmp_path / "exams_full.csv"
    truncated_csv.write_text("exam_id,age,is_male,nn_predicted_age\n1,50,1")  # cut mid-row
    marker = tmp_path / ".exams_full_verified"
    assert not marker.exists()

    result = _run_bash(f'needs_fetch "{marker}" 0', cwd=tmp_path)

    assert result.returncode == 0, (
        "needs_fetch must report 'should fetch' for a non-empty, unmarked, "
        "truncated file -- if this ever returns 1 here, the exact bug "
        "Finding 1 found (a truncated download accepted forever) is back"
    )


# --- verify_and_mark_shard: real h5py+pandas check, real marker write ------
#
# The invariant is subset-coverage (every exam_id exams.csv references for a
# shard must be present in that shard's HDF5), NOT exact count equality.
# Live staging (job 1778038) showed the real shards ship a handful of
# exam_id entries exams.csv never references -- e.g. exams_part0.hdf5 has
# 20,001 exam_id entries against exams.csv's 20,000 referencing rows, with
# ZERO CSV ids missing from the HDF5. That is harmless (load_code15 only
# ever looks up ids it finds in exams.csv) and must NOT fail verification.
# See scripts/verify_code15_shard.py's module docstring for the full story.

SHARD_NAME = "exams_part0.hdf5"


def _write_shard_csv(path: Path, exam_ids: list[int], shard_name: str = SHARD_NAME) -> None:
    pd.DataFrame({"exam_id": exam_ids, "trace_file": [shard_name] * len(exam_ids)}).to_csv(
        path, index=False)


@pytest.fixture
def good_shard(tmp_path):
    path = tmp_path / "exams_part0.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        fh.create_dataset("tracings", data=np.random.randn(3, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def superset_shard(tmp_path):
    """11 exam_id entries in the HDF5 for only 10 that exams.csv will
    reference -- job 1778038's real shape, scaled down. This is the
    regression fixture for the live failure: it must verify successfully
    and get its marker, and must FAIL if equality is ever reinstated."""
    path = tmp_path / "exams_part0_superset.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array(list(range(11))))
        fh.create_dataset("tracings", data=np.random.randn(11, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def missing_id_shard(tmp_path):
    """Only 2 exam_id entries in the HDF5 while exams.csv will reference 3
    -- a genuine coverage gap that must fail verification."""
    path = tmp_path / "exams_part0_missing.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2]))
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def duplicate_id_shard(tmp_path):
    path = tmp_path / "exams_part0_dup.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 2]))   # 2 appears twice
        fh.create_dataset("tracings", data=np.random.randn(3, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def mismatched_length_shard(tmp_path):
    path = tmp_path / "exams_part0_mismatch.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))  # 2, not 3
    return path


@pytest.fixture
def corrupt_shard(tmp_path):
    path = tmp_path / "exams_part2.hdf5"
    path.write_bytes(b"this is not a valid hdf5 file")
    return path


def test_good_shard_gets_verified_and_marked(good_shard, tmp_path):
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2, 3])
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{good_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists(), "a genuinely valid shard must get its marker written"


def test_superset_shard_verifies_successfully_and_gets_marked(superset_shard, tmp_path):
    """Regression test for the live failure (job 1778038): a shard whose
    HDF5 is a strict SUPERSET of the exams.csv rows referencing it (11 HDF5
    exams vs. 10 CSV rows here) must verify successfully and write its
    marker. This test must FAIL if the old equality check is reinstated."""
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, list(range(10)))   # only 10 of the 11 HDF5 ids referenced
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{superset_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists(), (
        "a shard that is a strict superset of exams.csv's referenced ids "
        "must be marked complete -- extra HDF5 entries are harmless"
    )


def test_shard_missing_a_csv_referenced_exam_id_gets_no_marker(missing_id_shard, tmp_path):
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2, 3])   # csv references exam_id 3; hdf5 only has 1, 2
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{missing_id_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a shard missing even one exam_id that exams.csv references must "
        "NOT be marked complete -- load_code15 would raise KeyError mid-run"
    )


def test_shard_with_duplicate_exam_id_gets_no_marker(duplicate_id_shard, tmp_path):
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2])
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{duplicate_id_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a shard with a duplicate exam_id must NOT be marked complete -- "
        "it makes the loader's id->index lookup ambiguous"
    )


def test_shard_with_exam_id_tracings_length_mismatch_gets_no_marker(
        mismatched_length_shard, tmp_path):
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2])
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{mismatched_length_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a shard whose exam_id and tracings lengths disagree must NOT be "
        "marked complete"
    )


def test_corrupt_shard_gets_no_marker(corrupt_shard, tmp_path):
    """The exact scenario the reviewer's `|| true` mutation defeated: a
    genuinely corrupt (not valid HDF5) file must leave no marker behind.
    See this file's module docstring for the by-hand mutation transcript."""
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2, 3])
    marker = tmp_path / "marker"
    result = _run_bash(
        f'verify_and_mark_shard "{corrupt_shard}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a corrupt (not valid HDF5) shard must NOT be marked complete -- "
        "this is exactly the case Finding 2's || true mutation broke"
    )


def test_missing_shard_file_gets_no_marker(tmp_path):
    csv_path = tmp_path / "exams.csv"
    _write_shard_csv(csv_path, [1, 2, 3])
    marker = tmp_path / "marker"
    missing = tmp_path / "does_not_exist.hdf5"
    result = _run_bash(
        f'verify_and_mark_shard "{missing}" "{csv_path}" "{SHARD_NAME}" "{marker}"',
        cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists()


# --- verify_and_mark_exams_csv: real pandas check, real marker write -------

REQUIRED_COLUMNS = ["exam_id", "age", "is_male", "patient_id", "trace_file",
                    "1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]


def _write_exams_csv(path: Path, n_rows: int, shards: list[str]) -> None:
    rows = []
    for i in range(n_rows):
        shard = shards[i % len(shards)]
        rows.append({
            "exam_id": i, "age": 50, "is_male": 1, "patient_id": 1000 + i,
            "trace_file": shard, "1dAVb": 0, "RBBB": 0, "LBBB": 0, "SB": 0,
            "AF": 0, "ST": 0,
        })
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(path, index=False)


def test_correct_exams_csv_gets_verified_and_marked(tmp_path):
    csv_path = tmp_path / "exams_full.csv"
    _write_exams_csv(csv_path, n_rows=4, shards=["exams_part0.hdf5", "exams_part1.hdf5"])
    marker = tmp_path / ".exams_full_verified"

    cmd = (f'verify_and_mark_exams_csv "{csv_path}" "{marker}" 4 '
          f'exams_part0.hdf5 exams_part1.hdf5')
    result = _run_bash(cmd, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists()


def test_truncated_exams_csv_gets_no_marker(tmp_path):
    """Header intact, body cut short -- non-empty, passes a naive
    "-s" check, but the row count is wrong. This is Finding 1's exact
    scenario at the verification layer (needs_fetch tests the gating layer
    above; this tests the content check underneath it)."""
    csv_path = tmp_path / "exams_full.csv"
    _write_exams_csv(csv_path, n_rows=2, shards=["exams_part0.hdf5"])   # wrote 2 rows...
    marker = tmp_path / ".exams_full_verified"

    cmd = f'verify_and_mark_exams_csv "{csv_path}" "{marker}" 4 exams_part0.hdf5'   # ...expected 4
    result = _run_bash(cmd, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not marker.exists(), "a short/truncated exams.csv must not be marked complete"


def test_exams_csv_missing_a_staged_shards_rows_gets_no_marker(tmp_path):
    csv_path = tmp_path / "exams_full.csv"
    _write_exams_csv(csv_path, n_rows=2, shards=["exams_part0.hdf5"])   # never mentions part1
    marker = tmp_path / ".exams_full_verified"

    cmd = f'verify_and_mark_exams_csv "{csv_path}" "{marker}" 2 exams_part0.hdf5 exams_part1.hdf5'
    result = _run_bash(cmd, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not marker.exists()


def test_exams_csv_missing_required_columns_gets_no_marker(tmp_path):
    csv_path = tmp_path / "exams_full.csv"
    pd.DataFrame({"exam_id": [1, 2], "trace_file": ["exams_part0.hdf5"] * 2}).to_csv(
        csv_path, index=False)
    marker = tmp_path / ".exams_full_verified"

    cmd = f'verify_and_mark_exams_csv "{csv_path}" "{marker}" 2 exams_part0.hdf5'
    result = _run_bash(cmd, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not marker.exists()


def test_lib_is_not_meant_to_be_executed_directly_only_sourced():
    """Sanity check that the file is plain sourceable bash (no shebang-driven
    top-level side effects) -- executing it directly should do nothing
    harmful and exit 0 (it only defines functions)."""
    result = subprocess.run(["bash", str(LIB)], capture_output=True, text=True, check=False)
    assert result.returncode == 0


# --- test_and_extract_shard_zip: real zipfile-backed integrity test + flat
# extraction, replacing `unzip -tq` / `unzip -oj` ---------------------------
#
# Job 1779485 (live staging) failed with "unzip: command not found" on a
# `preempt` node -- an EARLIER run of stage_code15.sh had unzipped
# successfully on a DIFFERENT node in the same partition, so availability
# varies per-node and the script cannot depend on it. The old error message
# also reported this as "truncated/corrupt" and told the operator to
# `wget -c` a fresh 2.67 GB download, which is actively wrong advice for a
# missing tool. These tests drive the REAL replacement
# (test_and_extract_shard_zip -> scripts/code15_zip_ops.py) exactly the way
# tests/test_code15_verifiers.py drives verify_code15_shard.py: real
# fixture files, real function calls, real marker/exit-status assertions.

ZIP_MEMBER = "exams_part0.hdf5"


def _valid_shard_zip(tmp_path: Path, content: bytes = b"tracing bytes",
                      member_name: str = ZIP_MEMBER, filename: str = "shard.zip") -> Path:
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(zipfile.ZipInfo(member_name), content, compress_type=zipfile.ZIP_STORED)
    return path


def _corrupt_crc_shard_zip(tmp_path: Path, member_name: str = ZIP_MEMBER) -> Path:
    """A structurally valid zip with one byte flipped inside a STORED
    member's data -- breaks that member's CRC32 without touching any
    length/offset elsewhere, reproducing real bit-rot/transfer corruption
    without needing an actual truncated multi-GB download."""
    content = b"HDF5-ish-binary-content" * 100
    path = _valid_shard_zip(tmp_path, content=content, member_name=member_name,
                             filename="corrupt.zip")
    raw = bytearray(path.read_bytes())
    idx = raw.find(content[:20])
    assert idx != -1, "test setup: could not locate stored member bytes to corrupt"
    raw[idx + 5] ^= 0xFF
    path.write_bytes(bytes(raw))
    return path


def test_corrupt_zip_is_detected_reports_data_problem_and_leaves_no_marker(tmp_path):
    """The direct regression target for job 1779485: a genuinely corrupt
    zip (real CRC failure, not a missing tool) must be caught, reported as
    a DATA problem (not the old blanket wording), and the pipeline must
    never reach the point of writing a completion marker for it -- mirrors
    the existing verify_and_mark_shard corrupt-fixture tests above."""
    zip_path = _corrupt_crc_shard_zip(tmp_path)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()
    marker = tmp_path / ".staged_exams_part0.hdf5"

    result = _run_bash(f'test_and_extract_shard_zip "{zip_path}" "{dest_root}"', cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "DATA problem" in result.stdout + result.stderr
    assert "corrupt" in (result.stdout + result.stderr).lower()
    assert not (dest_root / ZIP_MEMBER).exists(), "a failed integrity test must extract nothing"

    # Faithful to stage_code15.sh's real control flow: extraction failure
    # means verify_and_mark_shard (the actual marker-writer) is never even
    # called, so the marker cannot exist. Confirm this end-to-end: calling
    # it anyway against the (never-extracted) hdf5 path also fails and
    # still writes no marker, closing the loop stage_code15.sh relies on.
    assert not marker.exists()
    verify_result = _run_bash(
        f'verify_and_mark_shard "{dest_root / ZIP_MEMBER}" "{tmp_path / "exams.csv"}" '
        f'"{ZIP_MEMBER}" "{marker}"', cwd=REPO_ROOT)
    assert verify_result.returncode != 0
    assert not marker.exists()


def test_valid_zip_extracts_flat_even_from_a_nested_member(tmp_path):
    """exams.csv's trace_file values are bare names (e.g. exams_part0.hdf5)
    and the loader resolves shards as spec.root / trace_file, so a member
    stored under an internal archive directory must still land flat at
    dest_root/basename -- the exact behavior `unzip -oj` provided that a
    naive zipfile.extractall() would NOT (it preserves internal paths)."""
    content = b"tracing bytes for a nested member"
    zip_path = tmp_path / "nested_shard.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"some/nested/path/{ZIP_MEMBER}", content)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    result = _run_bash(f'test_and_extract_shard_zip "{zip_path}" "{dest_root}"', cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    flat_path = dest_root / ZIP_MEMBER
    assert flat_path.is_file(), "member must land flat at dest_root/basename"
    assert flat_path.read_bytes() == content
    assert not (dest_root / "some").exists(), "no internal archive directory structure allowed"


@pytest.mark.parametrize("member_name", ["../escaped.hdf5", "/etc/escaped.hdf5"])
def test_dotdot_or_absolute_member_is_rejected_not_extracted_anywhere(tmp_path, member_name):
    zip_path = tmp_path / "malicious.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(member_name, b"malicious content")
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    result = _run_bash(f'test_and_extract_shard_zip "{zip_path}" "{dest_root}"', cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "DATA problem" in result.stdout + result.stderr
    assert not (tmp_path / "escaped.hdf5").exists(), (
        "a '..'/absolute member must never escape dest_root into its parent"
    )
    assert list(dest_root.iterdir()) == [], "a rejected archive must leave dest_root empty"


def test_test_and_extract_shard_zip_never_invokes_the_unzip_binary(tmp_path):
    """Drives the REAL code path rather than grepping stage_code15.sh's
    text for the string 'unzip': puts a decoy `unzip` executable first on
    PATH that, if ever invoked, writes a sentinel file and fails loudly.
    A valid zip must still extract successfully AND the sentinel must never
    appear -- proving at runtime, not by inspection, that the fix in
    scripts/code15_zip_ops.py never shells out to `unzip`."""
    decoy_bin = tmp_path / "decoy_bin"
    decoy_bin.mkdir()
    sentinel = tmp_path / "unzip_was_called"
    decoy_unzip = decoy_bin / "unzip"
    decoy_unzip.write_text(
        f'#!/bin/bash\necho "unzip invoked with: $*" > "{sentinel}"\nexit 1\n'
    )
    decoy_unzip.chmod(decoy_unzip.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    zip_path = _valid_shard_zip(tmp_path)
    dest_root = tmp_path / "dest"
    dest_root.mkdir()

    env = dict(os.environ)
    env["PATH"] = f"{decoy_bin}{os.pathsep}{env.get('PATH', '')}"

    result = _run_bash(f'test_and_extract_shard_zip "{zip_path}" "{dest_root}"',
                        cwd=REPO_ROOT, env=env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (dest_root / ZIP_MEMBER).is_file()
    assert not sentinel.exists(), (
        "the decoy `unzip` on PATH was invoked -- test_and_extract_shard_zip "
        "still shells out to unzip instead of using stdlib zipfile"
    )
