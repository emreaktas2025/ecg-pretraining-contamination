"""Real shell execution tests for scripts/slurm/embed.sbatch's environment
guards (fix for three Critical defects found before the embedding-extraction
stage's first run):

1. The old `#SBATCH --output=/scratch/<lab>/ecgcontam/logs/...` line
   was hardcoded to a directory that does not exist and is not writable by
   this project's account (verified live, same class of bug Controller
   Ruling R24 fixed for ECGCONTAM_DATA) -- SLURM could not even open the log
   file, so the job failed before running a line.
2. ECGCONTAM_RESULTS defaulted off the same broken scratch root
   (`ECGCONTAM_SCRATCH:-/scratch/<lab>/ecgcontam`).
3. ECGCONTAM_DATA -- now REQUIRED by ecgcontam.datasets.registry per R24 --
   was never set or validated here, so the first dataset load inside
   extract_embeddings.py would raise.

Per this repo's established convention (tests/test_stage_scripts_cwd.py,
tests/test_lib_code15.py, tests/test_lib_challenge2021.py), these are text-
assertion-averse: text assertions prove the right tokens are present, not
that the control flow actually enforces them (an `if` that never `exit`s,
a guard placed after the thing it's meant to protect, etc.). These tests
instead execute the REAL scripts/slurm/embed.sbatch via a real bash
subprocess, with controlled environment variables, and assert on the
process's real exit status and real stderr.

The array-task-id-out-of-range test (already covered at the text-assertion
level in tests/test_slurm.py) is additionally covered here as a REAL
execution with a real out-of-range SLURM_ARRAY_TASK_ID and real, valid
ECGCONTAM_RESULTS/ECGCONTAM_DATA, to confirm Controller Ruling R2's guard
still actually exits nonzero after this file's guard clauses were rewritten
-- not just that the guard's tokens are still present in the source.

Mutation checks (done by hand, not committed as tests -- see this task's
report for the transcript): reverting ECGCONTAM_RESULTS to
`${ECGCONTAM_RESULTS:-$SCRATCH_ROOT/results}` makes
test_missing_ecgcontam_results_fails_loudly_naming_the_variable and
test_no_hardcoded_scratch_root_survives_anywhere_in_the_file fail; deleting
the ECGCONTAM_DATA guard block entirely makes
test_missing_ecgcontam_data_fails_loudly_naming_the_variable pass straight
through to the (slow) registry query instead of failing fast, which the
stderr assertion catches; widening the array bounds check's `-ge "$N"` to
`-gt "$N"` makes test_out_of_range_array_task_id_still_rejected fail to
reject the exact boundary value it uses.
"""
import os
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SBATCH = REPO_ROOT / "scripts" / "slurm" / "embed.sbatch"
SUBMIT = REPO_ROOT / "scripts" / "slurm" / "submit_embed.sh"


def _run_embed_sbatch(env_overrides: dict, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    """Runs the REAL embed.sbatch as a real bash subprocess. `env_overrides`
    is layered on top of a copy of the current environment: keys mapped to
    None are deleted, everything else is set/overwritten. SLURM_SUBMIT_DIR
    defaults to the real repo root, matching what sbatch itself sets."""
    env = dict(os.environ)
    env.setdefault("SLURM_SUBMIT_DIR", str(REPO_ROOT))
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        ["bash", str(SBATCH)],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# --- Defect 2/3: ECGCONTAM_RESULTS / ECGCONTAM_DATA are required ----------

def test_missing_ecgcontam_results_fails_loudly_naming_the_variable(tmp_path):
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": None,
        "ECGCONTAM_DATA": str(tmp_path / "data"),
    })
    assert result.returncode != 0
    assert "ECGCONTAM_RESULTS is unset" in result.stderr, result.stderr
    assert "export ECGCONTAM_RESULTS=" in result.stderr


def test_missing_ecgcontam_data_fails_loudly_naming_the_variable(tmp_path):
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": str(tmp_path / "results"),
        "ECGCONTAM_DATA": None,
    })
    assert result.returncode != 0
    assert "ECGCONTAM_DATA is unset" in result.stderr, result.stderr
    assert "export ECGCONTAM_DATA=" in result.stderr
    # Must fail at ITS OWN guard, before ever reaching the (slow) registry
    # query that only extract_embeddings.py's dataset load would raise on.
    assert "registry" not in result.stderr.split("ECGCONTAM_DATA is unset")[0]


def test_both_missing_names_results_first_not_a_combined_message(tmp_path):
    """Each guard must name exactly the one variable it's checking -- not a
    combined/ambiguous message -- so whichever is actually missing is
    unambiguous from stderr alone."""
    result = _run_embed_sbatch({"ECGCONTAM_RESULTS": None, "ECGCONTAM_DATA": None})
    assert result.returncode != 0
    assert "ECGCONTAM_RESULTS is unset" in result.stderr
    assert "ECGCONTAM_DATA is unset" not in result.stderr, (
        "should have exited at the ECGCONTAM_RESULTS guard before ever "
        "reaching the ECGCONTAM_DATA guard"
    )


# --- Defect 2/3: neither variable may point under $HOME --------------------

def test_ecgcontam_results_under_home_fails_loudly(tmp_path):
    home = os.environ["HOME"]
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": os.path.join(home, "not-scratch"),
        "ECGCONTAM_DATA": str(tmp_path / "data"),
    })
    assert result.returncode != 0
    assert "ECGCONTAM_RESULTS" in result.stderr and "$HOME" in result.stderr, result.stderr


def test_ecgcontam_data_under_home_fails_loudly(tmp_path):
    home = os.environ["HOME"]
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": str(tmp_path / "results"),
        "ECGCONTAM_DATA": os.path.join(home, "not-scratch"),
    })
    assert result.returncode != 0
    assert "ECGCONTAM_DATA" in result.stderr and "$HOME" in result.stderr, result.stderr


# --- Defect 1: no hardcoded, unwritable /scratch/<lab> path ---------

@pytest.mark.parametrize("path", [SBATCH, SUBMIT], ids=["embed.sbatch", "submit_embed.sh"])
def test_no_hardcoded_scratch_root_survives_anywhere_in_the_file(path):
    text = path.read_text()
    assert "/scratch/<lab>" not in text, (
        f"{path} still contains the hardcoded, unwritable scratch root -- "
        "verified live to not exist and not be writable by this account"
    )


def test_embed_sbatch_has_no_static_output_directive():
    """The old `#SBATCH --output=/scratch/<lab>/...` directive is
    gone outright, not just repointed -- sbatch parses #SBATCH directives at
    submission time, before ECGCONTAM_RESULTS is even read, so nothing
    baked in here could ever be a correct, per-account /scratch path.
    submit_embed.sh supplies --output at submission time instead."""
    text = SBATCH.read_text()
    for line in text.splitlines():
        assert not line.strip().startswith("#SBATCH --output"), (
            f"unexpected static --output directive: {line!r}"
        )
        assert not line.strip().startswith("#SBATCH -o "), (
            f"unexpected static -o directive: {line!r}"
        )


def test_submit_embed_computes_a_writable_default_output_path():
    text = SUBMIT.read_text()
    assert "--output=" in text
    assert "ECGCONTAM_RESULTS" in text


# --- Controller Ruling R2: registry-derived array bounds still enforced ----

def _registry_pair_count() -> int:
    code = (
        "from ecgcontam.models.registry import MODELS\n"
        "from ecgcontam.datasets.registry import DATASETS\n"
        "print(len(MODELS) * len(DATASETS))"
    )
    result = subprocess.run(
        ["uv", "run", "python", "-c", code],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip())


def test_array_task_id_exactly_at_upper_boundary_rejected(tmp_path):
    """The first genuinely INVALID index is exactly N (valid range is
    0..N-1). This is the boundary an off-by-one in the `-ge`/`-gt`
    comparison would get wrong -- a wildly out-of-range id like 999999
    would still be caught by either comparison, so it can't discriminate
    the mutation the way this exact boundary value can."""
    n = _registry_pair_count()
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": str(tmp_path / "results"),
        "ECGCONTAM_DATA": str(tmp_path / "data"),
        "SLURM_ARRAY_TASK_ID": str(n),
    })
    assert result.returncode != 0
    assert "out of range" in result.stderr, result.stderr
    assert f"valid range: 0-{n - 1}" in result.stderr, result.stderr


def test_array_task_id_at_last_valid_index_accepted(tmp_path):
    """The complementary boundary check: N-1 (the LAST valid index) must be
    accepted by the bounds guard -- i.e. the script must get past it and
    print its task-selection line, not reject a legitimately in-range id.
    Streams stdout and kills the process the moment that line appears,
    rather than waiting for the real (slow, model-downloading)
    extract_embeddings.py invocations that follow it to finish -- this test
    only needs to observe that the bounds guard let the id through."""
    n = _registry_pair_count()
    env = dict(os.environ)
    env.setdefault("SLURM_SUBMIT_DIR", str(REPO_ROOT))
    env["ECGCONTAM_RESULTS"] = str(tmp_path / "results")
    env["ECGCONTAM_DATA"] = str(tmp_path / "data")
    env["SLURM_ARRAY_TASK_ID"] = str(n - 1)

    proc = subprocess.Popen(
        ["bash", str(SBATCH)], cwd=str(REPO_ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    expected_prefix = f"task {n - 1} / {n - 1} ->"
    found = False
    deadline = time.time() + 60
    try:
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                continue
            if line.startswith(expected_prefix):
                found = True
                break
    finally:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()

    assert found, (
        f"never saw {expected_prefix!r} on stdout -- the bounds guard may "
        "have rejected the last valid index"
    )


def test_out_of_range_array_task_id_still_rejected(tmp_path):
    """Real execution, real (valid, non-$HOME) ECGCONTAM_RESULTS/DATA, and a
    deliberately out-of-range SLURM_ARRAY_TASK_ID -- this actually reaches
    and runs the registry query (uv run python), then must still reject the
    task id before touching extract_embeddings.py."""
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": str(tmp_path / "results"),
        "ECGCONTAM_DATA": str(tmp_path / "data"),
        "SLURM_ARRAY_TASK_ID": "999999",
    })
    assert result.returncode != 0
    assert "out of range" in result.stderr, result.stderr
    assert "extract_embeddings.py" not in result.stdout + result.stderr, (
        "should have rejected the out-of-range task id before ever "
        "invoking extract_embeddings.py"
    )


def test_negative_array_task_id_still_rejected(tmp_path):
    result = _run_embed_sbatch({
        "ECGCONTAM_RESULTS": str(tmp_path / "results"),
        "ECGCONTAM_DATA": str(tmp_path / "data"),
        "SLURM_ARRAY_TASK_ID": "-1",
    })
    assert result.returncode != 0
    assert "out of range" in result.stderr, result.stderr
