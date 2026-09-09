"""Real control-flow tests for scripts/slurm/lib_sph.sh -- the verify-then-
mark helpers behind stage_sph.sh, driven the same way tests/test_lib_code15.py
drives lib_code15.sh: literally `source` the library and call its functions
against real fixture files, asserting on the exit status AND on whether the
marker actually exists afterward. Stop rule S1 (an md5 mismatch stops
staging and never writes a marker) is the invariant these tests pin.
"""
import hashlib
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = REPO_ROOT / "scripts" / "slurm" / "lib_sph.sh"


def _run_bash(script: str, cwd: Path) -> subprocess.CompletedProcess:
    full = f'source "{LIB}"\n{script}\n'
    return subprocess.run(["bash", "-c", full], cwd=cwd,
                          capture_output=True, text=True, check=False)


def test_needs_fetch_true_when_marker_missing(tmp_path):
    assert _run_bash('sph_needs_fetch missing.marker 0', tmp_path).returncode == 0


def test_needs_fetch_false_when_marker_present(tmp_path):
    (tmp_path / "done.marker").touch()
    assert _run_bash('sph_needs_fetch done.marker 0', tmp_path).returncode == 1


def test_needs_fetch_true_when_forced(tmp_path):
    (tmp_path / "done.marker").touch()
    assert _run_bash('sph_needs_fetch done.marker 1', tmp_path).returncode == 0


def test_matching_md5_writes_marker(tmp_path):
    payload = b"sph staging fixture"
    (tmp_path / "artifact.bin").write_bytes(payload)
    md5 = hashlib.md5(payload).hexdigest()
    r = _run_bash(f'verify_and_mark_md5 artifact.bin {md5} artifact.verified',
                  tmp_path)
    assert r.returncode == 0
    assert (tmp_path / "artifact.verified").exists()


def test_mismatched_md5_gets_no_marker_and_names_the_stop_rule(tmp_path):
    (tmp_path / "artifact.bin").write_bytes(b"corrupted download")
    r = _run_bash('verify_and_mark_md5 artifact.bin '
                  '0beef976f54cf0a95fac9f45bb157950 artifact.verified',
                  tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / "artifact.verified").exists()
    assert "S1" in r.stderr and "mirror" in r.stderr


def test_missing_file_gets_no_marker(tmp_path):
    r = _run_bash('verify_and_mark_md5 nope.bin abc nope.verified', tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / "nope.verified").exists()


def _layout(tmp_path, n_rows: int, n_files: int):
    lines = ["ECG_ID,AHA_Code,Patient_ID,Age,Sex,N,Date"]
    lines += [f"A{i:05d},1,S{i:05d},50,M,5000,2020-01-01"
              for i in range(1, n_rows + 1)]
    (tmp_path / "metadata.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "records").mkdir(exist_ok=True)
    for i in range(1, n_files + 1):
        (tmp_path / "records" / f"A{i:05d}.h5").write_bytes(b"x")


def test_complete_layout_writes_marker(tmp_path):
    _layout(tmp_path, 3, 3)
    r = _run_bash('verify_and_mark_sph_layout . 3 .extracted', tmp_path)
    assert r.returncode == 0
    assert (tmp_path / ".extracted").exists()


def test_incomplete_extraction_gets_no_marker(tmp_path):
    _layout(tmp_path, 3, 2)                     # one .h5 missing
    r = _run_bash('verify_and_mark_sph_layout . 3 .extracted', tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / ".extracted").exists()


def test_wrong_expected_count_gets_no_marker(tmp_path):
    _layout(tmp_path, 3, 3)
    r = _run_bash('verify_and_mark_sph_layout . 25770 .extracted', tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / ".extracted").exists()

# --- extract_records: real archives, real layouts -------------------------

def _make_records_tar(path: Path, names, gzipped: bool, wrapper: str | None):
    """Build a real tar of fake .h5 records, optionally gzipped and/or nested
    under a wrapper directory, to exercise extract_records for real."""
    import tarfile
    mode = "w:gz" if gzipped else "w"
    with tarfile.open(path, mode) as tf:
        for name in names:
            member = Path(path.parent / name)
            member.write_bytes(b"fake-h5")
            arcname = f"{wrapper}/{name}" if wrapper else name
            tf.add(member, arcname=arcname)
            member.unlink()


def test_extract_records_handles_the_uncompressed_upstream_archive(tmp_path):
    """The upstream records.tar.gz is an UNCOMPRESSED POSIX tar despite its
    name -- `tar -xzf` fails it with "not in gzip format", which is how the
    first staging run died. Extraction must succeed on a real uncompressed
    archive and leave the loader's records/ layout behind.
    """
    archive = tmp_path / "records.tar.gz"
    _make_records_tar(archive, ["A00001.h5", "A00002.h5"],
                      gzipped=False, wrapper="records")
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in (dest / "records").glob("*.h5")) == \
        ["A00001.h5", "A00002.h5"]


def test_extract_records_still_handles_a_genuinely_gzipped_archive(tmp_path):
    # `-xf` auto-detects, so a future upstream re-release that IS gzipped
    # keeps working (its md5 would change and stop at S1 first, but the
    # extraction step itself must not be the thing that breaks).
    archive = tmp_path / "records.tar.gz"
    _make_records_tar(archive, ["A00001.h5"], gzipped=True, wrapper="records")
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode == 0, r.stderr
    assert (dest / "records" / "A00001.h5").exists()


def test_extract_records_normalises_a_wrapper_directory(tmp_path):
    # Archive nests the records under some other directory name; the loader
    # expects records/, so extraction must normalise it.
    archive = tmp_path / "records.tar.gz"
    _make_records_tar(archive, ["A00001.h5"], gzipped=False, wrapper="sph_data")
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode == 0, r.stderr
    assert (dest / "records" / "A00001.h5").exists()


def test_extract_records_normalises_a_flat_archive(tmp_path):
    archive = tmp_path / "records.tar.gz"
    _make_records_tar(archive, ["A00001.h5"], gzipped=False, wrapper=None)
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode == 0, r.stderr
    assert (dest / "records" / "A00001.h5").exists()


def test_extract_records_fails_when_the_archive_holds_no_records(tmp_path):
    import tarfile
    archive = tmp_path / "records.tar.gz"
    stray = tmp_path / "readme.txt"
    stray.write_bytes(b"not a record")
    with tarfile.open(archive, "w") as tf:
        tf.add(stray, arcname="readme.txt")
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode != 0
    assert not (dest / "records").exists()


def test_extract_records_fails_on_a_corrupt_archive(tmp_path):
    archive = tmp_path / "records.tar.gz"
    archive.write_bytes(b"this is not a tar archive at all")
    dest = tmp_path / "sph"
    dest.mkdir()
    r = _run_bash(f'extract_records "{archive}" "{dest}"', tmp_path)
    assert r.returncode != 0


# --- the replication job actually runs only what it should ----------------

STAGE_SH = REPO_ROOT / "scripts" / "slurm" / "stage_sph.sh"
RUN_SH = REPO_ROOT / "scripts" / "slurm" / "run_sph_replication.sh"


def _run_job_with_stubbed_uv(tmp_path, script: Path, env_extra: dict):
    """Execute a job script for real with `uv` and `nvidia-smi` replaced by
    stubs that RECORD their argv instead of running anything. This drives the
    script's own control flow and observes which drivers it actually invokes,
    rather than grepping its text."""
    # The job scripts themselves prepend "$HOME/.local/bin" to PATH, which
    # would shadow a stub placed anywhere else -- so give the run a sandboxed
    # HOME and install the stubs exactly where that prepend looks. This also
    # makes the $HOME-rooted-destination guard testable without touching the
    # real home directory.
    fake_home = tmp_path / "home"
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "calls.log"
    (bin_dir / "uv").write_text(
        f'#!/bin/bash\necho "$@" >> "{calls}"\nexit 0\n')
    (bin_dir / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
    for stub in ("uv", "nvidia-smi"):
        (bin_dir / stub).chmod(0o755)

    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env.update(env_extra)
    env["SLURM_SUBMIT_DIR"] = str(REPO_ROOT)
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                       env=env, cwd=tmp_path, check=False)
    return r, (calls.read_text() if calls.exists() else "")


def test_replication_job_runs_only_the_replication_driver(tmp_path):
    """The pre-registered primary estimand is already observed: this job must
    never invoke the E2/E3/E4 drivers or regenerate the paper's figures.
    Driven by executing the script with a recording `uv` stub."""
    r, calls = _run_job_with_stubbed_uv(
        tmp_path, RUN_SH,
        {"ECGCONTAM_DATA": str(tmp_path / "data"),
         "ECGCONTAM_RESULTS": str(tmp_path / "results")})
    assert r.returncode == 0, r.stderr
    assert "scripts/run_sph_replication.py" in calls
    for driver in ("run_probes.py", "run_identity.py", "run_controls.py",
                   "make_figures.py"):
        assert driver not in calls, f"{driver} was invoked by the job"


def test_replication_job_embeds_only_sph(tmp_path):
    r, calls = _run_job_with_stubbed_uv(
        tmp_path, RUN_SH,
        {"ECGCONTAM_DATA": str(tmp_path / "data"),
         "ECGCONTAM_RESULTS": str(tmp_path / "results")})
    assert r.returncode == 0, r.stderr
    embeds = [line for line in calls.splitlines()
              if "extract_embeddings.py" in line]
    assert embeds, "no embedding extraction was invoked"
    for line in embeds:
        assert "--dataset sph" in line, line
    # Both models, both weight states, --save-prepared only on the trained pass.
    assert sum("--random-init" in line for line in embeds) == 2
    assert sum("--save-prepared" in line for line in embeds) == 2


def test_replication_job_refuses_to_run_without_its_env_vars(tmp_path):
    r, _ = _run_job_with_stubbed_uv(tmp_path, RUN_SH, {"ECGCONTAM_DATA": "",
                                                       "ECGCONTAM_RESULTS": ""})
    assert r.returncode != 0
    assert "ECGCONTAM" in (r.stderr + r.stdout)


def test_staging_job_refuses_to_run_on_a_login_node(tmp_path):
    """No SLURM_JOB_ID means this is a login node; staging a 2.3 GB archive
    there must fail fast rather than start downloading."""
    env = {"ECGCONTAM_DATA": str(tmp_path / "data")}
    r, calls = _run_job_with_stubbed_uv(tmp_path, STAGE_SH, env)
    assert r.returncode != 0
    assert "SLURM_JOB_ID" in r.stderr
    assert calls == ""


def test_staging_job_refuses_a_home_rooted_destination(tmp_path):
    # Spec section 9: staged data must never land in $HOME. The harness runs
    # with HOME=tmp_path/"home", so this exercises the real guard without
    # writing anywhere near the actual home directory.
    refused = tmp_path / "home" / "sph-should-be-refused"
    env = {"ECGCONTAM_DATA": str(tmp_path / "data"),
           "SLURM_JOB_ID": "1",
           "SPH_ROOT": str(refused)}
    r, _ = _run_job_with_stubbed_uv(tmp_path, STAGE_SH, env)
    assert r.returncode != 0
    assert "HOME" in r.stderr
    assert not refused.exists()


def test_staging_job_refuses_to_run_without_ecgcontam_data(tmp_path):
    r, _ = _run_job_with_stubbed_uv(tmp_path, STAGE_SH,
                                    {"ECGCONTAM_DATA": "", "SLURM_JOB_ID": "1"})
    assert r.returncode != 0
    assert "ECGCONTAM_DATA" in r.stderr
