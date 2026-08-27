"""Text assertions on scripts/slurm/stage_challenge2021.sh and
stage_code15.sh, pinning the guard clauses, /scratch routing, and
idempotency/resumability mechanisms this task requires.

These are the same kind of check tests/test_slurm.py already applies to
embed.sbatch: text assertions on a shell script, not an actual SLURM run
(there is no cluster here -- see the staging report's "cannot be tested"
section). NOTE (flagged in a prior review of this repo, about test_slurm.py's
own approach): a text assertion proves the right TOKENS are present, not that
the script's control flow actually behaves correctly around them -- e.g. it
cannot catch a guard clause that is present but unreachable, or a wget flag
placed on the wrong line. Real behavioural coverage for these two scripts
only exists once the cluster is back.
"""
import pathlib

import pytest

SLURM_DIR = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "slurm"
CHALLENGE_SH = SLURM_DIR / "stage_challenge2021.sh"
CODE15_SH = SLURM_DIR / "stage_code15.sh"


@pytest.fixture(scope="module")
def challenge_text():
    return CHALLENGE_SH.read_text()


@pytest.fixture(scope="module")
def code15_text():
    return CODE15_SH.read_text()


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_strict_bash_mode(text_fixture, request):
    text = request.getfixturevalue(text_fixture)
    assert "set -euo pipefail" in text


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_refuses_to_run_on_a_login_node(text_fixture, request):
    text = request.getfixturevalue(text_fixture)
    assert "SLURM_JOB_ID" in text
    assert "exit 1" in text


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_routes_caches_off_home_to_scratch(text_fixture, request):
    text = request.getfixturevalue(text_fixture)
    for var in ["UV_CACHE_DIR", "HF_HOME", "TMPDIR"]:
        assert var in text, f"{var} is never set -- may fall back to $HOME"
    assert "/scratch" in text


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_guards_the_destination_root_against_home(text_fixture, request):
    text = request.getfixturevalue(text_fixture)
    assert '"$HOME"|"$HOME"/*)' in text, "no case-statement guard rejecting a $HOME destination root"


def test_challenge_script_maps_challenge_dir_names_to_registry_keys(challenge_text):
    for pair in ["chapman_shaoxing:chapman", "cpsc_2018:cpsc",
                "cpsc_2018_extra:cpsc_extra", "georgia:georgia",
                "ningbo:ningbo", "ptb-xl:ptbxl"]:
        assert pair in challenge_text


def _sources_array(text: str) -> str:
    """The literal SOURCES=(...) block, not the surrounding comments that
    explain (and therefore legitimately name) the two excluded sources."""
    start = text.index("SOURCES=(")
    end = text.index(")", start)
    return text[start:end]


def test_challenge_script_excludes_the_two_out_of_scope_sources(challenge_text):
    """ptb and st_petersburg_incart are not among this study's six in-corpus
    datasets and must never actually be fetched -- they may still be named
    in comments explaining the exclusion, so check the SOURCES array
    specifically rather than the whole file text."""
    sources = _sources_array(challenge_text)
    assert "st_petersburg_incart" not in sources
    # "ptb-xl"/"ptbxl" legitimately appear; a bare "ptb" source entry must not.
    assert '"ptb:' not in sources


def test_challenge_script_is_not_on_the_s3_mirror_so_uses_wget(challenge_text):
    assert "physionet.org/files/challenge-2021/1.0.3/training" in challenge_text
    calls = [line for line in challenge_text.splitlines() if line.strip().startswith("wget")]
    assert calls
    assert not any(line.strip().startswith("aws") for line in challenge_text.splitlines())


def test_challenge_script_wget_is_resumable(challenge_text):
    calls = [line for line in challenge_text.splitlines() if line.strip().startswith("wget")]
    assert calls, "no wget invocation found"
    assert any("-c" in c for c in calls), "wget is not called with -c (resume)"


def test_challenge_script_verifies_hea_mat_pairing_not_just_exit_code(challenge_text):
    assert ".hea" in challenge_text and ".mat" in challenge_text
    assert "hea_count" in challenge_text and "mat_count" in challenge_text


def test_challenge_script_writes_a_completion_marker_only_after_verification(challenge_text):
    lines = challenge_text.splitlines()
    marker_idx = next(i for i, l in enumerate(lines) if "touch \"$marker\"" in l)
    verify_idx = next(i for i, l in enumerate(lines) if "mat_count" in l and "-ne" in l)
    assert verify_idx < marker_idx, "marker is touched before the hea/mat count check"


def test_challenge_script_references_ptbxl_native_csv_and_fails_without_it(challenge_text):
    assert "PTBXL_NATIVE_CSV" in challenge_text
    assert "/scratch/maktas2/ecgtds/data/ptbxl/ptbxl_database.csv" in challenge_text
    assert "ptbxl_database.csv" in challenge_text


def test_code15_script_uses_the_shard_manifest_as_source_of_truth(code15_text):
    assert "code15_shards.py" in code15_text
    assert "CODE15_N_SHARDS:-6" in code15_text, "default shard count must be R23's documented 6"


def test_code15_script_zenodo_url_form(code15_text):
    assert "zenodo.org/records/4916206/files" in code15_text
    assert "?download=1" in code15_text


def test_code15_script_wget_is_resumable(code15_text):
    calls = [line for line in code15_text.splitlines() if "wget" in line]
    assert calls
    assert all("-c" in c for c in calls if "wget -" in c)


def test_code15_script_verifies_zip_integrity_before_extracting(code15_text):
    lines = code15_text.splitlines()
    test_idx = next(i for i, l in enumerate(lines) if "unzip -tq" in l)
    extract_idx = next(i for i, l in enumerate(lines) if l.strip().startswith("unzip -oj"))
    assert test_idx < extract_idx, "extraction must not happen before the integrity test"


def test_code15_script_verifies_hdf5_opens_via_h5py_not_just_exit_code(code15_text):
    assert "h5py" in code15_text
    assert "exam_id" in code15_text and "tracings" in code15_text


def test_code15_script_writes_marker_only_after_the_h5py_check(code15_text):
    lines = code15_text.splitlines()
    h5py_idx = next(i for i, l in enumerate(lines) if "import h5py" in l)
    marker_idx = next(i for i, l in enumerate(lines) if "touch \"$marker\"" in l)
    assert h5py_idx < marker_idx


def test_code15_script_filters_exams_csv_to_staged_shards_not_the_full_file(code15_text):
    """load_code15 reads the WHOLE exams.csv and tries to open every shard it
    references -- if this script staged only 6/18 shards but left exams.csv
    unfiltered, load_code15 would try to open exams_part6.hdf5..17 and raise
    FileNotFoundError downstream. The filtered file must be what lands at
    exams.csv in the dataset root."""
    assert "trace_file" in code15_text
    assert "isin(shards)" in code15_text
    assert 'filtered.to_csv(out_csv' in code15_text


def test_code15_script_checks_expected_row_count_after_filtering(code15_text):
    assert "expected_total" in code15_text
    assert "len(filtered) != expected_total" in code15_text
