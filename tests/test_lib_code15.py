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
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = REPO_ROOT / "scripts" / "slurm" / "lib_code15.sh"


def _run_bash(script: str, cwd: Path) -> subprocess.CompletedProcess:
    """Runs `script` in bash after sourcing lib_code15.sh, from `cwd`."""
    full = f'source "{LIB}"\n{script}\n'
    return subprocess.run(["bash", "-c", full], cwd=cwd, capture_output=True, text=True, check=False)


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


# --- verify_and_mark_shard: real h5py check, real marker write -------------

@pytest.fixture
def good_shard(tmp_path):
    path = tmp_path / "exams_part0.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2, 3]))
        fh.create_dataset("tracings", data=np.random.randn(3, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def wrong_count_shard(tmp_path):
    path = tmp_path / "exams_part1.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1, 2]))   # 2, not the 3 we'll ask for
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
    return path


@pytest.fixture
def corrupt_shard(tmp_path):
    path = tmp_path / "exams_part2.hdf5"
    path.write_bytes(b"this is not a valid hdf5 file")
    return path


def test_good_shard_gets_verified_and_marked(good_shard, tmp_path):
    marker = tmp_path / "marker"
    result = _run_bash(f'verify_and_mark_shard "{good_shard}" 3 "{marker}"', cwd=REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists(), "a genuinely valid shard must get its marker written"


def test_wrong_exam_count_shard_gets_no_marker(wrong_count_shard, tmp_path):
    marker = tmp_path / "marker"
    result = _run_bash(f'verify_and_mark_shard "{wrong_count_shard}" 3 "{marker}"', cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a shard with the wrong exam count must NOT be marked complete"
    )


def test_corrupt_shard_gets_no_marker(corrupt_shard, tmp_path):
    """The exact scenario the reviewer's `|| true` mutation defeated: a
    genuinely corrupt (not valid HDF5) file must leave no marker behind.
    See this file's module docstring for the by-hand mutation transcript."""
    marker = tmp_path / "marker"
    result = _run_bash(f'verify_and_mark_shard "{corrupt_shard}" 3 "{marker}"', cwd=REPO_ROOT)
    assert result.returncode != 0
    assert not marker.exists(), (
        "a corrupt (not valid HDF5) shard must NOT be marked complete -- "
        "this is exactly the case Finding 2's || true mutation broke"
    )


def test_missing_shard_file_gets_no_marker(tmp_path):
    marker = tmp_path / "marker"
    missing = tmp_path / "does_not_exist.hdf5"
    result = _run_bash(f'verify_and_mark_shard "{missing}" 3 "{marker}"', cwd=REPO_ROOT)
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
