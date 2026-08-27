"""Real end-to-end execution tests for the parallel-staging support added to
scripts/slurm/stage_challenge2021.sh (source filtering via
ECGCONTAM_CHALLENGE_SOURCES / SLURM_ARRAY_TASK_ID) and
scripts/slurm/submit_stage_challenge2021.sh (the array submitter).

Per this repo's established convention (tests/test_stage_scripts_cwd.py,
tests/test_lib_code15.py, tests/test_lib_challenge2021.py -- and per a
review that has flagged text-only shell-script assertions as insufficient
three times now), these tests run the REAL scripts as real bash
subprocesses rather than grepping their source text. A fake `wget` shim
(no network, no cluster needed -- the real cluster is unreachable right
now) is put first on PATH; it writes one fake .hea/.mat pair into whatever
`-P DEST_DIR` it was given, so the script's own hea/mat-count verification
and completion-marker logic run for real against real files on disk.

This file specifically covers what tests/test_lib_challenge2021.py's pure
function-level tests cannot: the two requirements that only make sense at
the level of the whole script actually running --

  1. the ptbxl_database.csv copy step behaves correctly when only a SUBSET
     of sources runs (it must happen exactly once when ptbxl is in the
     subset, and must not run -- and must not be required -- when it
     isn't);
  2. SLURM_ARRAY_TASK_ID end-to-end drives exactly one source per task, and
     an unset filter still runs the full sequential six-source path
     (behaviour preservation).

Mutation check (done by hand during development, not committed as a test --
see the staging report for the transcript): mutating stage_challenge2021.sh
so the `if [ "$dst" = "ptbxl" ]` guard around the ptbxl_database.csv copy is
removed (the copy runs unconditionally for every source) makes
test_ptbxl_csv_is_not_copied_or_required_when_ptbxl_is_not_in_the_subset
below fail, because the copy is then attempted (and required) for the
chapman-only run that test drives, even though PTBXL_NATIVE_CSV is
deliberately left unset/missing in that test.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_SH = REPO_ROOT / "scripts" / "slurm" / "stage_challenge2021.sh"
SUBMIT_SH = REPO_ROOT / "scripts" / "slurm" / "submit_stage_challenge2021.sh"

ALL_SIX_KEYS = ["chapman", "cpsc", "cpsc_extra", "georgia", "ningbo", "ptbxl"]

FAKE_WGET = """#!/bin/bash
# Fake wget: no network. Finds the `-P DEST_DIR` argument and writes one
# fake .hea/.mat pair there, so the real script's own hea/mat-count
# verification and completion-marker logic run against real files.
dest=""
args=("$@")
for i in "${!args[@]}"; do
    if [ "${args[$i]}" = "-P" ]; then
        dest="${args[$((i+1))]}"
    fi
done
mkdir -p "$dest"
touch "$dest/rec1.hea" "$dest/rec1.mat"
exit 0
"""

FAKE_SBATCH = """#!/bin/bash
echo "FAKE_SBATCH_ARGS: $*"
exit 0
"""


@pytest.fixture
def fake_bin(tmp_path):
    """A directory with fake `wget` and `sbatch` shims, to put first on PATH."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    wget = bindir / "wget"
    wget.write_text(FAKE_WGET)
    wget.chmod(0o755)
    sbatch = bindir / "sbatch"
    sbatch.write_text(FAKE_SBATCH)
    sbatch.chmod(0o755)
    return bindir


def _base_env(fake_bin: Path, ecgcontam_data: Path) -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["SLURM_JOB_ID"] = "1778016"
    env["SLURM_SUBMIT_DIR"] = str(REPO_ROOT)
    env["ECGCONTAM_DATA"] = str(ecgcontam_data)
    env.pop("ECGCONTAM_CHALLENGE_SOURCES", None)
    env.pop("SLURM_ARRAY_TASK_ID", None)
    return env


def _run_stage(env: dict, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(STAGE_SH)], cwd=cwd, env=env, capture_output=True, text=True, check=False,
    )


# --- ptbxl_database.csv handling under a subset -----------------------------

def test_ptbxl_csv_is_copied_exactly_once_when_ptbxl_is_the_only_selected_source(tmp_path, fake_bin):
    """The array task that owns index 5 (ptbxl) must both fetch ptbxl AND
    copy in ptbxl_database.csv -- and nothing else, since it's the only
    source selected. This is the "the copy step lives inside its own
    per-source loop iteration, so the ptbxl array task owns it naturally"
    design: no separate ownership logic was needed."""
    data_root = tmp_path / "data"
    native_csv = tmp_path / "ptbxl_database.csv"
    native_csv.write_text("patient_id,filename_hr\n1,records100/00000/rec1_hr\n")

    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "5"  # ptbxl is index 5 in challenge_source_pairs
    env["PTBXL_NATIVE_CSV"] = str(native_csv)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    ptbxl_dir = data_root / "challenge2021" / "ptbxl"
    copied = ptbxl_dir / "ptbxl_database.csv"
    assert copied.exists(), "ptbxl_database.csv was not copied for the ptbxl-only task"
    assert copied.read_text() == native_csv.read_text()
    # Nothing else under challenge2021/ -- confirms this really was a
    # single-source (not all-six) run.
    staged_dirs = sorted(p.name for p in (data_root / "challenge2021").iterdir())
    assert staged_dirs == ["ptbxl"]


def test_ptbxl_csv_is_not_copied_or_required_when_ptbxl_is_not_in_the_subset(tmp_path, fake_bin):
    """The critical negative case: a task staging only chapman must NOT
    attempt the ptbxl_database.csv copy, and must NOT fail even though
    PTBXL_NATIVE_CSV points nowhere -- the copy step is scoped to the
    ptbxl source only and must not leak into other sources' tasks."""
    data_root = tmp_path / "data"

    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "0"  # chapman is index 0
    env["PTBXL_NATIVE_CSV"] = str(tmp_path / "does_not_exist.csv")

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    chapman_dir = data_root / "challenge2021" / "chapman"
    assert (chapman_dir / ".staging_complete").exists()
    assert not (chapman_dir / "ptbxl_database.csv").exists()
    ptbxl_dir = data_root / "challenge2021" / "ptbxl"
    assert not ptbxl_dir.exists(), "ptbxl was staged even though it was not the selected source"


def test_ptbxl_csv_copy_is_idempotent_across_a_manual_rerun_of_just_ptbxl(tmp_path, fake_bin):
    """A manual ad-hoc rerun of just ptbxl (e.g. after a failure) via
    ECGCONTAM_CHALLENGE_SOURCES must not duplicate or corrupt the copy --
    cp -f overwriting the same content twice is what makes this safe."""
    data_root = tmp_path / "data"
    native_csv = tmp_path / "ptbxl_database.csv"
    native_csv.write_text("patient_id,filename_hr\n1,records100/00000/rec1_hr\n")

    env = _base_env(fake_bin, data_root)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "ptbxl"
    env["PTBXL_NATIVE_CSV"] = str(native_csv)

    first = _run_stage(env, cwd=REPO_ROOT)
    assert first.returncode == 0, first.stdout + first.stderr

    second = _run_stage(env, cwd=REPO_ROOT)  # rerun, marker already present
    assert second.returncode == 0, second.stdout + second.stderr

    copied = data_root / "challenge2021" / "ptbxl" / "ptbxl_database.csv"
    assert copied.read_text() == native_csv.read_text()


# --- SLURM_ARRAY_TASK_ID end-to-end -----------------------------------------

def test_array_task_id_stages_exactly_the_one_matching_source(tmp_path, fake_bin):
    """End-to-end: SLURM_ARRAY_TASK_ID=1 must stage cpsc (index 1) and
    nothing else -- this is what makes six array tasks, run concurrently by
    SLURM, cover all six sources between them with no overlap."""
    data_root = tmp_path / "data"
    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "1"

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    staged = sorted(p.name for p in (data_root / "challenge2021").iterdir())
    assert staged == ["cpsc"]


def test_out_of_range_array_task_id_fails_loudly_not_silently(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "6"  # one past the last valid index (5)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "out of range" in result.stderr
    assert not (data_root / "challenge2021").exists() or not any(
        (data_root / "challenge2021").iterdir()
    ), "an out-of-range array task must not stage anything"


def test_unset_filter_still_stages_all_six_sequentially(tmp_path, fake_bin):
    """Behaviour preservation (required by this task): a plain invocation
    with neither SLURM_ARRAY_TASK_ID nor ECGCONTAM_CHALLENGE_SOURCES set
    must still stage all six sources, exactly as stage_challenge2021.sh did
    before parallel staging support was added."""
    data_root = tmp_path / "data"
    native_csv = tmp_path / "ptbxl_database.csv"
    native_csv.write_text("patient_id,filename_hr\n1,x\n")
    env = _base_env(fake_bin, data_root)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    staged = sorted(p.name for p in (data_root / "challenge2021").iterdir())
    assert staged == sorted(ALL_SIX_KEYS)
    for key in ALL_SIX_KEYS:
        assert (data_root / "challenge2021" / key / ".staging_complete").exists()


def test_both_array_task_id_and_manual_filter_set_is_rejected(tmp_path, fake_bin):
    """Ambiguous configuration (e.g. a stray exported
    ECGCONTAM_CHALLENGE_SOURCES left over from a manual rerun, combined with
    a real array submission) must fail loudly rather than silently picking
    one and ignoring the other."""
    data_root = tmp_path / "data"
    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "cpsc"

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "ambiguous" in result.stderr


# --- submit_stage_challenge2021.sh: array sizing -----------------------------

def test_submitter_sizes_the_array_to_all_six_sources(tmp_path, fake_bin):
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "--array=0-5" in result.stdout
    assert "FAKE_SBATCH_ARGS: --array=0-5 scripts/slurm/stage_challenge2021.sh" in result.stdout


def test_submitter_forwards_extra_arguments_to_sbatch(tmp_path, fake_bin):
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"

    result = subprocess.run(
        ["bash", str(SUBMIT_SH), "--partition=preempt", "--time=04:00:00"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "--partition=preempt --time=04:00:00" in result.stdout
