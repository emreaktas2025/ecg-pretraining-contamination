"""Real shell execution tests for Finding 1 (Critical) of the live-SLURM
staging review: the `cd` at the top of both staging scripts breaks under
`sbatch`.

Under `sbatch`/`srun`, SLURM COPIES the submitted script to a spool path
(e.g. `/var/spool/slurm/job<ID>/slurm_script`) and runs it FROM THERE, so
`$0` inside the script no longer points anywhere near the repo. The old
`cd "$(dirname "$0")/../.."` therefore resolved to something like
`/var/spool` -- actively cd-ing AWAY from the correct directory, which
SLURM already sets as cwd by default. Observed live:

    /var/spool/slurm/job1778016/slurm_script: line 36: \
scripts/slurm/lib_code15.sh: No such file or directory

because stage_code15.sh then tried to `source` that library by a relative
path from the wrong directory. stage_challenge2021.sh has the identical
latent bug (it "survived" the live run only because every path it uses
happens to be absolute).

The fix reads `SLURM_SUBMIT_DIR` (set by both sbatch and srun to the
submission directory) first, falling back to the `dirname "$0"` form only
when the script is run directly.

These tests do NOT assert on the text of the `cd` line -- a text assertion
proves the right tokens are present, not that they resolve correctly, and
this exact codebase has twice had text-only assertions here reviewed as
insufficient. Instead they extract the literal `cd` line from each script's
own source and EXECUTE it for real via bash, then (for stage_code15.sh,
where the live failure was actually observed) run the real, complete
script from a simulated SLURM spool copy and check for the real, observed
error message.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SLURM_DIR = REPO_ROOT / "scripts" / "slurm"
CODE15_SH = SLURM_DIR / "stage_code15.sh"
CHALLENGE_SH = SLURM_DIR / "stage_challenge2021.sh"


def _extract_repo_root_cd_line(script_path: Path) -> str:
    for line in script_path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("cd ") and "SLURM_SUBMIT_DIR" in stripped:
            return stripped
    raise AssertionError(
        f"no `cd ...SLURM_SUBMIT_DIR...` line found in {script_path} -- "
        "either the fix was removed, or reverted to the bare "
        "`cd \"$(dirname \"$0\")/../..\"` form this test exists to catch"
    )


def _run_cd_line_for_real(cd_line: str, fake_argv0: str, env: dict) -> subprocess.CompletedProcess:
    """Executes the extracted `cd ...; pwd` line via a real bash subprocess,
    with $0 set to `fake_argv0` (bash sets $0 from the first positional arg
    that follows a `bash -c '<code>'` command string)."""
    script = f"{cd_line}\npwd"
    return subprocess.run(
        ["bash", "-c", script, fake_argv0],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("script_path", [CODE15_SH, CHALLENGE_SH], ids=["code15", "challenge2021"])
def test_cd_prefers_slurm_submit_dir_over_the_spool_copy_path(script_path):
    """This is Finding 1's exact scenario: $0 points at SLURM's spool copy
    (a directory with no relationship to the repo), but SLURM_SUBMIT_DIR is
    set (as sbatch and srun both do) to the real submission directory. The
    resolved cwd must be the repo root, not something derived from the
    spool path.

    This test FAILS if the script reverts to the bare
    `cd "$(dirname "$0")/../.."` form: with a spool $0 and no use of
    SLURM_SUBMIT_DIR, that resolves to `/var/spool/slurm`, not REPO_ROOT.
    """
    cd_line = _extract_repo_root_cd_line(script_path)
    fake_spool_script = "/var/spool/slurm/job1778016/slurm_script"
    env = {**os.environ, "SLURM_SUBMIT_DIR": str(REPO_ROOT)}

    result = _run_cd_line_for_real(cd_line, fake_spool_script, env)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(REPO_ROOT), (
        f"cd resolved to {result.stdout.strip()!r}, not {str(REPO_ROOT)!r} "
        "-- under sbatch, $0 is SLURM's spool copy of the script, not the "
        "real script path, so `dirname \"$0\"/../..` resolves to garbage "
        "(e.g. /var/spool) unless SLURM_SUBMIT_DIR is consulted first"
    )


@pytest.mark.parametrize("script_path", [CODE15_SH, CHALLENGE_SH], ids=["code15", "challenge2021"])
def test_cd_falls_back_to_dirname_when_run_directly(script_path):
    """When the script is run directly (no SLURM_SUBMIT_DIR -- e.g. a
    developer invoking it by hand, not via sbatch/srun), the dirname($0)
    fallback must still resolve to the repo root using the script's own,
    real, on-disk path."""
    cd_line = _extract_repo_root_cd_line(script_path)
    env = {k: v for k, v in os.environ.items() if k != "SLURM_SUBMIT_DIR"}

    result = _run_cd_line_for_real(cd_line, str(script_path), env)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(REPO_ROOT)


def test_stage_code15_reaches_its_own_source_line_from_a_simulated_spool_copy(tmp_path):
    """End-to-end reproduction of the actual live failure: run the REAL,
    complete stage_code15.sh, copied to a fake SLURM spool directory (just
    as sbatch does) and executed from there, with SLURM_SUBMIT_DIR set to
    the real repo root (just as sbatch sets it) and cwd already at the repo
    root (SLURM's own default cwd behavior).

    ECGCONTAM_DATA is deliberately left unset so the script fails fast, at
    its own next guard clause, rather than trying to hit the network. What
    this test actually checks is what happens BEFORE that guard: whether
    `source "scripts/slurm/lib_code15.sh"` succeeded. Under the reverted
    bug, that source fails first with "No such file or directory" and the
    ECGCONTAM_DATA message is never reached at all.
    """
    fake_spool_dir = tmp_path / "var_spool_slurm_job1778016"
    fake_spool_dir.mkdir(parents=True)
    fake_spool_script = fake_spool_dir / "slurm_script"
    fake_spool_script.write_text(CODE15_SH.read_text())
    fake_spool_script.chmod(0o755)

    env = {**os.environ, "SLURM_JOB_ID": "1778016", "SLURM_SUBMIT_DIR": str(REPO_ROOT)}
    env.pop("ECGCONTAM_DATA", None)

    result = subprocess.run(
        [str(fake_spool_script)],
        cwd=str(REPO_ROOT),  # SLURM's own default: cwd is the submission dir
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert "No such file or directory" not in result.stderr, (
        "stage_code15.sh failed to source scripts/slurm/lib_code15.sh from "
        "a simulated SLURM spool copy -- this is the exact live failure "
        "Finding 1 describes"
    )
    assert "ECGCONTAM_DATA is unset" in result.stderr, (
        "expected the script to get past the cd+source and fail at its "
        "next real guard clause (ECGCONTAM_DATA); instead: "
        f"{result.stderr!r}"
    )
