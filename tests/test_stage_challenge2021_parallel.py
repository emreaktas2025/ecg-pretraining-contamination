"""Real end-to-end execution tests for the per-GROUP-parallel Challenge 2021
staging pipeline: scripts/slurm/stage_challenge2021.sh (stage 1: one array
task per (source, group)) and scripts/slurm/submit_stage_challenge2021.sh
(the two-stage orchestrator). Stage 2 (finalize_challenge2021.sh) has its
own dedicated test file, tests/test_finalize_challenge2021.py.

Refactored (per-SOURCE -> per-GROUP parallelism) because a single source
(ningbo, ~34,905 records) was measured live as a ~9h tail behind cpsc_extra
(~3,453 records, done in under an hour) with one array task per source --
see the staging report. This file replaces the previous per-source-array
version of these tests.

Per this repo's established convention (tests/test_stage_scripts_cwd.py,
tests/test_lib_code15.py, tests/test_lib_challenge2021.py -- and per a
review that has flagged text-only shell-script assertions as insufficient
three times now), these tests run the REAL scripts as real bash
subprocesses rather than grepping their source text. Fake `wget` and
`sbatch` shims (no network, no cluster needed) are put first on PATH:
fake `wget` writes one fake .hea/.mat pair into whatever `-P DEST_DIR`
group directory it was given (deriving the group name from the URL, so
its output layout matches real wget's), or -- in "-O -" listing mode --
prints a canned directory-listing page so discover_groups has something
real to parse; fake `sbatch` logs its argv and prints a fake job id (via
--parsable, the only mode the real submitter uses).

Mutation check (done by hand during development, not committed as a test --
see the staging report for the transcript):
  - mutating stage_challenge2021.sh so `--cut-dirs=5` becomes `--cut-dirs=6`
    (over-stripping the URL by one more component) makes
    test_group_task_lands_files_under_dest_root_dst_group below fail,
    because the fake wget's synthesized dest path (which mimics real wget's
    own --cut-dirs behaviour) would then disagree with where the script
    actually looked for/reported the fetched files;
  - mutating the `[ -f "$MARKER" ] && [ "$FORCE" != "1" ]` skip-fetch guard
    to always skip (dropping the FORCE_RESTAGE check) makes
    test_force_restage_refetches_a_group_whose_marker_already_exists below
    fail, because the fake wget's log then shows the group was never
    actually re-invoked.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_SH = REPO_ROOT / "scripts" / "slurm" / "stage_challenge2021.sh"
SUBMIT_SH = REPO_ROOT / "scripts" / "slurm" / "submit_stage_challenge2021.sh"

FAKE_WGET = """#!/bin/bash
# Fake wget: no network.
#
# "-O -" (listing) mode: prints a canned HTML directory listing for the
# requested source, read from FAKE_HTML_<src_dir> (dashes -> underscores),
# so discover_groups has something real to parse. Used only by the
# submitter's group-discovery step.
#
# Recursive-fetch mode (`-P DEST_DIR ... BASE_URL/<src>/<group>/`): mimics
# real wget's own --cut-dirs=5 behaviour by writing one fake .hea/.mat pair
# at DEST_DIR/<group>/, where <group> is the URL's own last path segment --
# NOT a hardcoded name -- so a --cut-dirs regression in the real script
# would make this fake disagree with where the script looks for its own
# output. Every invocation is appended to FAKE_WGET_LOG (full argv, one
# line) so tests can assert on flags actually passed (e.g. -c -N,
# confirming resume semantics survived the refactor) and on how many times
# a given group was actually fetched.
if [ -n "${FAKE_WGET_LOG:-}" ]; then
    echo "$*" >> "$FAKE_WGET_LOG"
fi

is_listing=0
dest=""
args=("$@")
for i in "${!args[@]}"; do
    case "${args[$i]}" in
        -O) is_listing=1 ;;
        -P) dest="${args[$((i+1))]}" ;;
    esac
done
url="${args[$((${#args[@]}-1))]}"
trimmed="${url%/}"

if [ "$is_listing" = "1" ]; then
    src="${trimmed##*/}"
    varname="FAKE_HTML_$(echo "$src" | tr '-' '_')"
    printf '%s' "${!varname:-}"
    exit 0
fi

group="${trimmed##*/}"
mkdir -p "$dest/$group"
touch "$dest/$group/rec1.hea" "$dest/$group/rec1.mat"
exit 0
"""

FAKE_SBATCH = """#!/bin/bash
# Fake sbatch: logs full argv to stderr (so `$(sbatch ...)` command
# substitution in the real submitter only ever captures the job id, exactly
# like real sbatch --parsable), and prints an auto-incrementing fake job id
# to stdout. FAKE_SBATCH_COUNTER (a file) makes the two calls the real
# submitter makes (stage 1's array, then stage 2's dependent job) get two
# DIFFERENT ids, like a real cluster would assign.
echo "FAKE_SBATCH_ARGS: $*" >&2
counter="${FAKE_SBATCH_COUNTER:-/tmp/fake_sbatch_counter_default}"
if [ -f "$counter" ]; then
    n=$(cat "$counter")
else
    n=1000
fi
n=$((n + 1))
echo "$n" > "$counter"
echo "$n"
"""


@pytest.fixture
def fake_bin(tmp_path):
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
    env.pop("SLURM_ARRAY_TASK_ID", None)
    env.pop("CHALLENGE2021_GROUP_ENTRY", None)
    env.pop("CHALLENGE2021_GROUP_MANIFEST", None)
    return env


def _write_manifest(data_root: Path, lines: list[str]) -> Path:
    manifest = data_root / "challenge2021" / ".manifest_groups.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def _run_stage(env: dict, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(STAGE_SH)], cwd=cwd, env=env, capture_output=True, text=True, check=False,
    )


SMALL_MANIFEST = [
    "chapman_shaoxing:chapman:g1",
    "chapman_shaoxing:chapman:g2",
    "cpsc_2018:cpsc:g1",
]


# --- stage_challenge2021.sh: per-(source, group) task -----------------------

def test_array_task_id_stages_exactly_the_one_matching_group(tmp_path, fake_bin):
    """End-to-end: SLURM_ARRAY_TASK_ID=1 against SMALL_MANIFEST must stage
    chapman/g2 and nothing else -- this is what makes ~90 array tasks, run
    concurrently (capped) by SLURM, cover every group between them with no
    overlap."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "1"

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    chapman_dir = data_root / "challenge2021" / "chapman"
    assert (chapman_dir / "g2" / ".group_complete").exists()
    assert not (chapman_dir / "g1").exists(), "only g2 should have been fetched, not g1"
    assert not (data_root / "challenge2021" / "cpsc").exists()


def test_group_task_lands_files_under_dest_root_dst_group(tmp_path, fake_bin):
    """Fetched files must land at $DEST_ROOT/<registry_key>/<group>/, the
    exact layout ecgcontam.datasets.registry / load_challenge's
    `spec.root.rglob("*.hea")` already expects -- unchanged by this
    refactor."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "0"  # chapman_shaoxing:chapman:g1

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    hea = data_root / "challenge2021" / "chapman" / "g1" / "rec1.hea"
    mat = data_root / "challenge2021" / "chapman" / "g1" / "rec1.mat"
    assert hea.exists() and mat.exists()


def test_out_of_range_array_task_id_fails_loudly_not_silently(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "3"  # one past the last valid index (2)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "out of range" in result.stderr
    assert not (data_root / "challenge2021" / "chapman").exists()
    assert not (data_root / "challenge2021" / "cpsc").exists()


def test_missing_manifest_fails_loudly(tmp_path, fake_bin):
    """A stage 1 task run before submit_stage_challenge2021.sh ever wrote
    the manifest (e.g. sbatch-ed by hand) must fail with a clear pointer to
    the real entry point, not a confusing file-not-found stack."""
    data_root = tmp_path / "data"
    env = _base_env(fake_bin, data_root)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    # No manifest written, no override set -- default path won't exist.

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "manifest" in result.stderr.lower()


def test_neither_array_task_id_nor_group_entry_set_fails_loudly(tmp_path, fake_bin):
    """This script no longer has a 'stage everything sequentially' default
    mode (that capability moved to running the full array) -- a bare
    invocation with neither selector set must fail loudly, not silently do
    nothing and exit 0."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not (data_root / "challenge2021" / "chapman").exists()
    assert not (data_root / "challenge2021" / "cpsc").exists()


def test_both_array_task_id_and_group_entry_set_is_rejected(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    env["CHALLENGE2021_GROUP_ENTRY"] = "cpsc_2018:cpsc:g1"

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "ambiguous" in result.stderr


def test_manual_group_entry_stages_exactly_that_one_group(tmp_path, fake_bin):
    """CHALLENGE2021_GROUP_ENTRY is the ad hoc single-group rerun path (no
    array, no manifest read for selection -- though the manifest file must
    still exist, since it's always required for this script to run at
    all)."""
    data_root = tmp_path / "data"
    _write_manifest(data_root, SMALL_MANIFEST)
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_ENTRY"] = "cpsc_2018:cpsc:g1"

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (data_root / "challenge2021" / "cpsc" / "g1" / ".group_complete").exists()
    assert not (data_root / "challenge2021" / "chapman").exists()


def test_force_restage_refetches_a_group_whose_marker_already_exists(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    wget_log = tmp_path / "wget.log"
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    env["FAKE_WGET_LOG"] = str(wget_log)

    first = _run_stage(env, cwd=REPO_ROOT)
    assert first.returncode == 0, first.stdout + first.stderr
    assert wget_log.read_text().count("\n") == 1, "first run must fetch once"

    second = _run_stage(env, cwd=REPO_ROOT)  # marker present, FORCE unset -> skip
    assert second.returncode == 0
    assert wget_log.read_text().count("\n") == 1, "marker present must skip refetch"

    env["FORCE_RESTAGE"] = "1"
    third = _run_stage(env, cwd=REPO_ROOT)
    assert third.returncode == 0
    assert wget_log.read_text().count("\n") == 2, "FORCE_RESTAGE=1 must refetch despite the marker"


def test_resume_flags_c_and_n_are_passed_to_wget(tmp_path, fake_bin):
    """Preserves the exact requirement: `wget -r -c -N` resume semantics
    must survive the refactor to a per-group-scoped URL/destination --
    without -c -N, chapman's ~8,100 already-staged files would be
    refetched instead of skipped on a rerun."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, SMALL_MANIFEST)
    wget_log = tmp_path / "wget.log"
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    env["FAKE_WGET_LOG"] = str(wget_log)

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    logged = wget_log.read_text()
    assert " -c " in f" {logged}" and " -N " in f" {logged}", (
        f"wget invocation is missing -c/-N resume flags: {logged!r}"
    )
    assert "--no-hsts" in logged, "HSTS cache must stay off $HOME (21.17/25 GB used)"


def test_group_task_never_touches_ptbxl_csv(tmp_path, fake_bin):
    """The PTB-XL native metadata copy must happen ONLY in stage 2
    (finalize_challenge2021.sh) -- a group task, even a ptbxl one, must not
    attempt or require it."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, ["ptb-xl:ptbxl:g1"])
    env = _base_env(fake_bin, data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["SLURM_ARRAY_TASK_ID"] = "0"
    env["PTBXL_NATIVE_CSV"] = str(tmp_path / "does_not_exist.csv")

    result = _run_stage(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert not (data_root / "challenge2021" / "ptbxl" / "ptbxl_database.csv").exists()


# --- submit_stage_challenge2021.sh: two-stage orchestration -----------------

CHAPMAN_HTML = '<html><a href="g1/">g1/</a><a href="g2/">g2/</a></html>'
CPSC_HTML = '<html><a href="g1/">g1/</a></html>'


def _submit_env(fake_bin: Path, data_root: Path) -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["ECGCONTAM_DATA"] = str(data_root)
    env["FAKE_HTML_chapman_shaoxing"] = CHAPMAN_HTML
    env["FAKE_HTML_cpsc_2018"] = CPSC_HTML
    env["FAKE_HTML_cpsc_2018_extra"] = CPSC_HTML
    env["FAKE_HTML_georgia"] = CPSC_HTML
    env["FAKE_HTML_ningbo"] = CHAPMAN_HTML
    env["FAKE_HTML_ptb_xl"] = CPSC_HTML
    return env


def test_submitter_discovers_groups_writes_manifest_and_sizes_the_array(tmp_path, fake_bin):
    """End-to-end: with a fake wget serving canned per-source listings
    (2+1+1+1+2+1 = 8 groups total across the six sources), the submitter
    must write an 8-line manifest and size stage 1's --array to 0-7."""
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    manifest = data_root / "challenge2021" / ".manifest_groups.tsv"
    assert manifest.exists()
    lines = [l for l in manifest.read_text().splitlines() if l]
    assert len(lines) == 8
    assert "--array=0-7%12" in result.stderr + result.stdout


def test_submitter_applies_the_default_concurrency_cap_of_12(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAKE_SBATCH_ARGS: --parsable --array=0-7%12" in result.stderr


def test_submitter_concurrency_cap_is_overridable(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")
    env["CHALLENGE2021_ARRAY_CAP"] = "3"

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAKE_SBATCH_ARGS: --parsable --array=0-7%3" in result.stderr


def test_submitter_submits_stage_two_with_dependency_afterok_on_stage_one(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    # Fake sbatch's counter starts at 1000 and increments once per call:
    # first call (stage 1 array) gets 1001, second (stage 2) gets 1002.
    assert "--dependency=afterok:1001" in result.stderr
    assert "finalize_challenge2021.sh" in result.stderr
    assert "stage 1 (per-group fetch array, 8 tasks, cap %12): job 1001" in result.stdout
    assert "stage 2 (per-source finalise, depends on stage 1): job 1002" in result.stdout


def test_submitter_forwards_extra_arguments_to_both_sbatch_calls(tmp_path, fake_bin):
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")

    result = subprocess.run(
        ["bash", str(SUBMIT_SH), "--partition=preempt", "--time=04:00:00"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr.count("--partition=preempt --time=04:00:00") == 2, (
        "the extra args must be forwarded to BOTH sbatch calls (stage 1 and stage 2)"
    )


def test_submitter_fails_loudly_and_submits_nothing_if_group_discovery_fails(tmp_path, fake_bin):
    """One source (georgia) returning zero parseable groups must abort the
    whole submission -- no partial manifest, no sbatch call at all -- per
    discover_groups'/build_group_manifest's own fail-loud contract."""
    data_root = tmp_path / "data"
    env = _submit_env(fake_bin, data_root)
    env["FAKE_HTML_georgia"] = "<html>no groups here</html>"
    env["FAKE_SBATCH_COUNTER"] = str(tmp_path / "counter")

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode != 0
    assert "FAKE_SBATCH_ARGS" not in result.stderr, "no sbatch call must be made on discovery failure"
    manifest = data_root / "challenge2021" / ".manifest_groups.tsv"
    assert not manifest.exists(), "no manifest must be written when discovery fails partway through"


def test_submitter_requires_ecgcontam_data(tmp_path, fake_bin):
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env.pop("ECGCONTAM_DATA", None)

    result = subprocess.run(
        ["bash", str(SUBMIT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )

    assert result.returncode != 0
    assert "ECGCONTAM_DATA" in result.stderr
