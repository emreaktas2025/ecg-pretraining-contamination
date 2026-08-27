"""Real end-to-end execution tests for scripts/slurm/finalize_challenge2021.sh
-- STAGE 2 of the two-stage Challenge 2021 staging pipeline (see
tests/test_stage_challenge2021_parallel.py for stage 1 and the submitter).

Stage 2 runs once, after every stage-1 group array task has succeeded
(`--dependency=afterok:<stage 1 job id>`, wired by
submit_stage_challenge2021.sh), and does the per-source work that predates
the per-group refactor: refuses to touch a source unless ALL of its group
markers exist, re-verifies the whole source directory, writes the
per-source `.staging_complete` marker, and copies in PTB-XL's native
ptbxl_database.csv exactly once.

Per this repo's established convention (see
tests/test_stage_challenge2021_parallel.py's module docstring for the full
rationale), this drives the REAL script as a real bash subprocess -- no
network, no cluster, fixture group directories and markers built directly
on disk so the script's own group_markers_present / verify_and_mark /
ptbxl-copy logic runs for real.

Mutation check (done by hand during development, not committed as a test --
see the staging report for the transcript): mutating this script so the
`if ! group_markers_present ...; then exit 1; fi` guard is removed (source
finalisation proceeds even when a group marker is missing) makes
test_refuses_to_write_source_marker_if_any_group_marker_is_missing below
fail, because the source's aggregate .hea/.mat count in that test happens
to already match (the missing group's absence doesn't, by itself, break
the count check), so removing the guard would let the marker get written
anyway.
"""
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FINALIZE_SH = REPO_ROOT / "scripts" / "slurm" / "finalize_challenge2021.sh"

MANIFEST_LINES = [
    "chapman_shaoxing:chapman:g1",
    "chapman_shaoxing:chapman:g2",
    "cpsc_2018:cpsc:g1",
    "ptb-xl:ptbxl:g1",
]


def _base_env(ecgcontam_data: Path) -> dict:
    env = dict(os.environ)
    env["SLURM_JOB_ID"] = "1778099"
    env["SLURM_SUBMIT_DIR"] = str(REPO_ROOT)
    env["ECGCONTAM_DATA"] = str(ecgcontam_data)
    env.pop("ECGCONTAM_CHALLENGE_SOURCES", None)
    return env


def _write_manifest(data_root: Path, lines: list[str]) -> Path:
    manifest = data_root / "challenge2021" / ".manifest_groups.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def _stage_group(data_root: Path, dst: str, group: str, n_records: int = 1) -> Path:
    """Simulates a successful stage-1 group task: writes n_records .hea/.mat
    pairs plus the .group_complete marker under $DATA/challenge2021/$dst/$group."""
    gdir = data_root / "challenge2021" / dst / group
    gdir.mkdir(parents=True, exist_ok=True)
    for i in range(n_records):
        (gdir / f"rec{i}.hea").write_text("header")
        (gdir / f"rec{i}.mat").write_bytes(b"signal")
    (gdir / ".group_complete").touch()
    return gdir


def _run_finalize(env: dict, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(FINALIZE_SH)], cwd=cwd, env=env, capture_output=True, text=True, check=False,
    )


def _stage_all_four_sources(data_root: Path, native_csv: Path) -> None:
    _stage_group(data_root, "chapman", "g1", 2)
    _stage_group(data_root, "chapman", "g2", 3)
    _stage_group(data_root, "cpsc", "g1", 1)
    _stage_group(data_root, "ptbxl", "g1", 4)
    native_csv.write_text("patient_id,filename_hr\n1,records100/00000/rec1_hr\n")


# --- the required precondition: every group marker present -----------------

def test_refuses_to_write_source_marker_if_any_group_marker_is_missing(tmp_path):
    """The exact requirement: chapman has TWO groups in the manifest (g1,
    g2) but only g1 was actually staged (g2's marker -- and even its files
    -- are absent, simulating a still-running or failed sibling array
    task). finalize_challenge2021.sh must refuse to write chapman's
    .staging_complete, and must exit non-zero rather than silently
    skipping just that one source."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    _stage_group(data_root, "chapman", "g1", 2)
    # chapman/g2 deliberately NOT staged at all.
    _stage_group(data_root, "cpsc", "g1", 1)
    native_csv = tmp_path / "ptbxl_database.csv"
    _stage_group(data_root, "ptbxl", "g1", 1)
    native_csv.write_text("patient_id,filename_hr\n1,x\n")

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "g2" in result.stderr or "group marker missing" in result.stderr
    assert not (data_root / "challenge2021" / "chapman" / ".staging_complete").exists(), (
        "chapman's source marker must not be written while its g2 group marker is absent"
    )


def test_refuses_even_when_the_missing_groups_files_are_somehow_present(tmp_path):
    """A stronger version of the same requirement: even if chapman/g2's
    .hea/.mat files exist on disk (so the aggregate whole-source count
    would look complete), the ABSENCE of g2's own .group_complete marker
    must still block finalisation -- group_markers_present is checked
    before, and independently of, the aggregate count."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    _stage_group(data_root, "chapman", "g1", 2)
    # g2's files exist, but its .group_complete marker does not -- e.g. a
    # task that fetched everything but crashed before verification.
    g2 = data_root / "challenge2021" / "chapman" / "g2"
    g2.mkdir(parents=True)
    (g2 / "rec0.hea").write_text("header")
    (g2 / "rec0.mat").write_bytes(b"signal")
    _stage_group(data_root, "cpsc", "g1", 1)
    native_csv = tmp_path / "ptbxl_database.csv"
    _stage_group(data_root, "ptbxl", "g1", 1)
    native_csv.write_text("patient_id,filename_hr\n1,x\n")

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "chapman"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not (data_root / "challenge2021" / "chapman" / ".staging_complete").exists()


def test_source_marker_written_when_every_group_marker_is_present(tmp_path):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    native_csv = tmp_path / "ptbxl_database.csv"
    _stage_all_four_sources(data_root, native_csv)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)
    # MANIFEST_LINES only stages chapman/cpsc/ptbxl; scope finalisation to
    # those three (cpsc_extra/georgia/ningbo are real registry sources that
    # this fixture never staged and are irrelevant to this test).
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "chapman,cpsc,ptbxl"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    for dst in ("chapman", "cpsc", "ptbxl"):
        assert (data_root / "challenge2021" / dst / ".staging_complete").exists()


def test_whole_source_html_mirror_fragment_blocks_the_source_marker(tmp_path):
    """The whole-source re-verification is a REAL check, not just a
    formality once group markers are present: a stray .html fragment
    somewhere under the source (even in an already-group-verified
    subdirectory -- e.g. left behind by something other than the group
    task itself) must still block the source marker."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    native_csv = tmp_path / "ptbxl_database.csv"
    _stage_all_four_sources(data_root, native_csv)
    (data_root / "challenge2021" / "chapman" / "g1" / "index.html.tmp").write_text("<html>partial")

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "chapman"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not (data_root / "challenge2021" / "chapman" / ".staging_complete").exists()


# --- PTB-XL csv copy: exactly once, only in stage 2 -------------------------

def test_ptbxl_csv_is_copied_exactly_once(tmp_path):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    native_csv = tmp_path / "ptbxl_database.csv"
    _stage_all_four_sources(data_root, native_csv)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["PTBXL_NATIVE_CSV"] = str(native_csv)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "chapman,cpsc,ptbxl"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    copied = data_root / "challenge2021" / "ptbxl" / "ptbxl_database.csv"
    assert copied.exists()
    assert copied.read_text() == native_csv.read_text()
    # Only ptbxl gets a copy -- not every source's directory.
    assert not (data_root / "challenge2021" / "chapman" / "ptbxl_database.csv").exists()
    assert not (data_root / "challenge2021" / "cpsc" / "ptbxl_database.csv").exists()


def test_ptbxl_csv_copy_is_not_required_when_ptbxl_is_not_selected(tmp_path):
    """finalising just chapman (via ECGCONTAM_CHALLENGE_SOURCES) must not
    require PTBXL_NATIVE_CSV to exist at all."""
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    _stage_group(data_root, "chapman", "g1", 2)
    _stage_group(data_root, "chapman", "g2", 1)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "chapman"
    env["PTBXL_NATIVE_CSV"] = str(tmp_path / "does_not_exist.csv")

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (data_root / "challenge2021" / "chapman" / ".staging_complete").exists()


def test_finalize_fails_without_copying_csv_when_ptbxl_native_csv_missing(tmp_path):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    _stage_group(data_root, "ptbxl", "g1", 1)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "ptbxl"
    env["PTBXL_NATIVE_CSV"] = str(tmp_path / "does_not_exist.csv")

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert not (data_root / "challenge2021" / "ptbxl" / ".staging_complete").exists()
    assert not (data_root / "challenge2021" / "ptbxl" / "ptbxl_database.csv").exists()


# --- ECGCONTAM_CHALLENGE_SOURCES: still works, now scoping finalisation ----

def test_ecgcontam_challenge_sources_scopes_which_sources_are_finalised(tmp_path):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)
    _stage_group(data_root, "chapman", "g1", 1)
    _stage_group(data_root, "chapman", "g2", 1)
    _stage_group(data_root, "cpsc", "g1", 1)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "cpsc"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (data_root / "challenge2021" / "cpsc" / ".staging_complete").exists()
    assert not (data_root / "challenge2021" / "chapman" / ".staging_complete").exists(), (
        "chapman was not requested via ECGCONTAM_CHALLENGE_SOURCES and must not be finalised"
    )


def test_unrecognised_ecgcontam_challenge_sources_key_fails_loudly(tmp_path):
    data_root = tmp_path / "data"
    manifest = _write_manifest(data_root, MANIFEST_LINES)

    env = _base_env(data_root)
    env["CHALLENGE2021_GROUP_MANIFEST"] = str(manifest)
    env["ECGCONTAM_CHALLENGE_SOURCES"] = "bogus_typo"

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "bogus_typo" in result.stderr


# --- basic guards (mirrors stage 1's, must also hold for stage 2) ----------

def test_missing_manifest_fails_loudly(tmp_path):
    data_root = tmp_path / "data"
    env = _base_env(data_root)
    # No manifest written and no override -- default path won't exist.

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "manifest" in result.stderr.lower()


def test_requires_ecgcontam_data(tmp_path):
    env = dict(os.environ)
    env["SLURM_JOB_ID"] = "1778099"
    env["SLURM_SUBMIT_DIR"] = str(REPO_ROOT)
    env.pop("ECGCONTAM_DATA", None)

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "ECGCONTAM_DATA" in result.stderr


def test_requires_slurm_job_id(tmp_path):
    data_root = tmp_path / "data"
    env = _base_env(data_root)
    env.pop("SLURM_JOB_ID", None)
    _write_manifest(data_root, MANIFEST_LINES)

    result = _run_finalize(env, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "SLURM_JOB_ID" in result.stderr
