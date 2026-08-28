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
FINALIZE_CHALLENGE_SH = SLURM_DIR / "finalize_challenge2021.sh"
SUBMIT_CHALLENGE_SH = SLURM_DIR / "submit_stage_challenge2021.sh"
CODE15_SH = SLURM_DIR / "stage_code15.sh"
LIB_CHALLENGE_SH = SLURM_DIR / "lib_challenge2021.sh"


@pytest.fixture(scope="module")
def challenge_text():
    return CHALLENGE_SH.read_text()


@pytest.fixture(scope="module")
def finalize_text():
    return FINALIZE_CHALLENGE_SH.read_text()


@pytest.fixture(scope="module")
def submit_text():
    return SUBMIT_CHALLENGE_SH.read_text()


@pytest.fixture(scope="module")
def lib_challenge_text():
    return LIB_CHALLENGE_SH.read_text()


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


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_requires_ecgcontam_data_with_no_silent_default(text_fixture, request):
    """Controller Ruling R24: the old default
    (ECGCONTAM_SCRATCH:-/scratch/<lab>/ecgcontam) resolved to a
    directory that does not exist and is not writable by this project's
    account. ECGCONTAM_DATA must now be REQUIRED (a guard that exits 1 when
    unset), with no `:-/scratch/...` fallback that could be silently wrong
    for whoever runs this next -- and it must be the SAME variable
    ecgcontam.datasets.registry.data_root() reads, so staging and loading
    cannot diverge onto two different directories again."""
    text = request.getfixturevalue(text_fixture)
    assert 'if [ -z "${ECGCONTAM_DATA:-}" ]; then' in text, (
        "no guard requiring ECGCONTAM_DATA to be set"
    )
    assert "ECGCONTAM_SCRATCH" not in text, (
        "the old, separately-defaulted scratch variable must be gone -- "
        "both scripts must read ECGCONTAM_DATA, the same variable "
        "ecgcontam.datasets.registry.data_root() reads"
    )
    # The old broken default pattern must not have just been renamed.
    assert ":-/scratch/<lab>" not in text


@pytest.mark.parametrize("text_fixture", ["challenge_text", "code15_text"])
def test_wget_calls_disable_hsts_to_keep_home_clean(text_fixture, request):
    """wget writes ~/.wget-hsts to $HOME unconditionally unless told not to
    -- $HOME is already at 21.17/25 GB, so every wget invocation in both
    scripts must disable it."""
    text = request.getfixturevalue(text_fixture)
    assert "--no-hsts" in text


def test_challenge_script_maps_challenge_dir_names_to_registry_keys(lib_challenge_text):
    """The chapman_shaoxing:chapman-style mapping now lives in
    lib_challenge2021.sh's challenge_source_pairs() -- the single source of
    truth stage_challenge2021.sh's default SOURCES loop AND
    submit_stage_challenge2021.sh's --array sizing both read (parallel
    staging via a SLURM job array), so the two can never silently
    desynchronise. This checks the registry directly rather than
    stage_challenge2021.sh's own text, which now only sources it."""
    for pair in ["chapman_shaoxing:chapman", "cpsc_2018:cpsc",
                "cpsc_2018_extra:cpsc_extra", "georgia:georgia",
                "ningbo:ningbo", "ptb-xl:ptbxl"]:
        assert pair in lib_challenge_text


def test_finalize_and_submit_scripts_source_the_shared_registry(finalize_text, submit_text):
    """SMOKE CHECK: confirms finalize_challenge2021.sh (stage 2, which loops
    per SOURCE) and submit_stage_challenge2021.sh (which discovers groups
    per source) both actually wire up to challenge_source_pairs() instead
    of, say, an inline literal list that could drift.

    Per-GROUP-parallelism refactor note: stage_challenge2021.sh itself (the
    per-(source, group) fetch task) no longer loops over
    challenge_source_pairs() directly -- it stages exactly one (source,
    group) per invocation, selected via the group manifest
    (build_group_manifest/group_for_index) that submit_stage_challenge2021.sh
    builds FROM challenge_source_pairs(). This test moved with that
    responsibility rather than being deleted."""
    assert "challenge_source_pairs" in finalize_text
    assert "challenge_source_pairs" in submit_text


def test_stage_script_sources_the_shared_lib_not_a_local_copy(challenge_text):
    """stage_challenge2021.sh must still `source` lib_challenge2021.sh
    (for group_for_index, verify_and_mark, etc.) rather than inlining its
    own copies of that logic, which could silently drift from what
    finalize_challenge2021.sh calls."""
    assert 'source "scripts/slurm/lib_challenge2021.sh"' in challenge_text


def _sources_array(text: str) -> str:
    """The literal challenge_source_pairs() heredoc body in
    lib_challenge2021.sh -- the SOURCES registry itself -- not the
    surrounding comments that explain (and therefore legitimately name) the
    two excluded sources."""
    start = text.index("challenge_source_pairs() {")
    end = text.index("EOF", start)
    return text[start:end]


def test_challenge_script_excludes_the_two_out_of_scope_sources(lib_challenge_text):
    """ptb and st_petersburg_incart are not among this study's six in-corpus
    datasets and must never actually be fetched -- they may still be named
    in comments explaining the exclusion, so check the registry heredoc
    body specifically rather than the whole file text."""
    sources = _sources_array(lib_challenge_text)
    assert "st_petersburg_incart" not in sources
    # "ptb-xl"/"ptbxl" legitimately appear; a bare "ptb:" source entry must not.
    assert "\nptb:" not in sources and not sources.strip().startswith("ptb:")


def test_challenge_script_is_not_on_the_s3_mirror_so_uses_wget(challenge_text, lib_challenge_text):
    """The base URL is now the single CHALLENGE2021_BASE_URL constant in
    lib_challenge2021.sh (both stage_challenge2021.sh's fetch and
    submit_stage_challenge2021.sh's group discovery read it), not a literal
    repeated in stage_challenge2021.sh's own text."""
    assert "physionet.org/files/challenge-2021/1.0.3/training" in lib_challenge_text
    assert "CHALLENGE2021_BASE_URL" in challenge_text
    calls = [line for line in challenge_text.splitlines() if line.strip().startswith("wget")]
    assert calls
    assert not any(line.strip().startswith("aws") for line in challenge_text.splitlines())


def test_challenge_script_wget_is_resumable(challenge_text):
    calls = [line for line in challenge_text.splitlines() if line.strip().startswith("wget")]
    assert calls, "no wget invocation found"
    assert any("-c" in c for c in calls), "wget is not called with -c (resume)"


def test_challenge_script_verifies_hea_mat_pairing_not_just_exit_code(challenge_text, lib_challenge_text):
    """The actual .hea/.mat count comparison now lives in
    lib_challenge2021.sh's verify_hea_mat_pairing (shared with
    finalize_challenge2021.sh -- see this task's "do not duplicate
    verification logic between the stages" requirement, and
    tests/test_lib_challenge2021.py for real, executed coverage of it).
    stage_challenge2021.sh itself must still call into that check (via
    verify_and_mark), not just fetch and trust the exit code."""
    assert ".hea" in challenge_text and ".mat" in challenge_text
    assert "hea_count" in lib_challenge_text and "mat_count" in lib_challenge_text
    assert "verify_and_mark " in challenge_text or "verify_and_mark\"" in challenge_text


def test_lib_verify_and_mark_writes_the_marker_only_after_verification(lib_challenge_text):
    """Real behavioural coverage of this ordering lives in
    tests/test_lib_challenge2021.py (test_group_with_mismatched_counts_writes_no_marker
    etc.) -- this is a smoke check that verify_and_mark's own source has the
    check BEFORE the touch, for the shared function BOTH stages call."""
    start = lib_challenge_text.index("verify_and_mark() {")
    end = lib_challenge_text.index("\n}", start)
    body = lib_challenge_text[start:end].splitlines()
    touch_idx = next(i for i, l in enumerate(body) if 'touch "$marker"' in l)
    verify_idx = next(i for i, l in enumerate(body) if "verify_hea_mat_pairing" in l)
    assert verify_idx < touch_idx, "marker is touched before the hea/mat count check"


def test_finalize_script_references_ptbxl_native_csv_and_fails_without_it(finalize_text):
    """The PTB-XL native metadata copy moved to stage 2
    (finalize_challenge2021.sh) -- it must happen exactly once (this job is
    not an array) and must not be required by stage_challenge2021.sh's
    per-group fetch task at all."""
    assert "PTBXL_NATIVE_CSV" in finalize_text
    assert "/scratch/maktas2/ecgtds/data/ptbxl/ptbxl_database.csv" in finalize_text
    assert "ptbxl_database.csv" in finalize_text


def test_stage_script_never_touches_ptbxl_native_csv(challenge_text):
    """The per-group fetch task (stage 1) must not know about
    PTBXL_NATIVE_CSV at all -- it fetches, verifies, and marks exactly one
    group, regardless of source; the ptbxl-specific metadata copy is stage
    2's job, and stage 2's job alone (see the "exactly once" requirement).
    "ptbxl_database.csv" legitimately appears in this script's own header
    comment (explaining what stage 2 does), so only non-comment code lines
    are checked here -- mirrors this file's own
    test_code15_script_exams_csv_fetch_is_gated_by_needs_fetch_not_a_bare_dash_s_check
    pattern."""
    code_lines = [line for line in challenge_text.splitlines()
                 if line.strip() and not line.strip().startswith("#")]
    assert not any("PTBXL_NATIVE_CSV" in line for line in code_lines)
    assert not any("ptbxl_database.csv" in line for line in code_lines)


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


def test_code15_script_never_shells_out_to_unzip(code15_text):
    """`unzip` is not reliably available on every `preempt` node -- job
    1779485 failed live with "unzip: command not found" on a node where an
    EARLIER run of this exact script had unzipped successfully on a
    DIFFERENT node, and the script's own error message then misreported
    the (perfectly intact) archive as truncated/corrupt. stage_code15.sh
    now delegates zip-integrity-testing AND flat extraction to a single
    call to test_and_extract_shard_zip (scripts/slurm/lib_code15.sh ->
    scripts/code15_zip_ops.py), which uses only the stdlib `zipfile`
    module -- guaranteed present in the project's own venv, unlike
    `unzip`. This is a text assertion (see module docstring for why: no
    live cluster to run the script on); the REAL behavioural proof that
    the code path never invokes `unzip` -- a decoy `unzip` on PATH that
    fails loudly if called -- lives in
    tests/test_lib_code15.py::test_test_and_extract_shard_zip_never_invokes_the_unzip_binary,
    along with real tests-before-extracts, real corrupt/nested/malicious
    zip fixtures, and real marker-withholding coverage for
    test_and_extract_shard_zip itself."""
    non_comment_lines = [l for l in code15_text.splitlines() if not l.strip().startswith("#")]
    assert not any("unzip" in l for l in non_comment_lines), (
        "stage_code15.sh must not invoke unzip anywhere outside its own "
        "explanatory comments"
    )
    assert "test_and_extract_shard_zip" in code15_text


def test_code15_script_sources_lib_code15_and_uses_its_verify_and_mark_functions(code15_text):
    """SMOKE CHECK ONLY -- confirms the wiring is present (the script
    sources lib_code15.sh and calls its verify-then-mark functions instead
    of an inline heredoc it could silently disable with `|| true`). This
    does NOT prove the marker is actually withheld on a corrupt shard --
    that is real, executed control-flow coverage, and lives in
    tests/test_lib_code15.py (Controller review Finding 2), which sources
    the real lib_code15.sh and drives it against genuinely corrupt
    fixtures. A text assertion cannot observe whether an `if` actually
    gates a `touch`; only running the function can."""
    assert 'source "scripts/slurm/lib_code15.sh"' in code15_text
    assert "verify_and_mark_shard " in code15_text
    assert "verify_and_mark_exams_csv " in code15_text
    # The verifier logic itself (h5py, pandas column/row checks) now lives
    # in scripts/verify_code15_shard.py / scripts/verify_code15_exams_csv.py,
    # not inline here -- see tests/test_code15_verifiers.py for direct,
    # real (non-text-assertion) coverage of THAT logic.


def test_code15_script_checks_the_verify_and_mark_shard_return_value_explicitly(code15_text):
    """SMOKE CHECK ONLY (see docstring above) -- confirms the call site
    does not discard verify_and_mark_shard's exit status (e.g. via a
    trailing `|| true`, the reviewer's exact mutation), which would let a
    corrupt shard's marker-skip logic be silently bypassed. Whether the
    function ITSELF actually withholds the marker on a corrupt shard is
    tested for real in tests/test_lib_code15.py."""
    assert 'if ! verify_and_mark_shard "$hdf5_path" "$FULL_CSV" "$hdf5" "$marker"; then' in code15_text
    assert "|| true" not in code15_text


def test_code15_script_checks_the_verify_and_mark_exams_csv_return_value_explicitly(code15_text):
    """SMOKE CHECK ONLY -- see the two docstrings above."""
    assert ('if ! verify_and_mark_exams_csv "$FULL_CSV" "$FULL_CSV_MARKER" '
            '"$EXPECTED_FULL_TOTAL" "${HDF5_NAMES[@]}"; then') in code15_text


def test_code15_script_exams_csv_fetch_is_gated_by_needs_fetch_not_a_bare_dash_s_check(code15_text):
    """Controller review Finding 1: the old gate here was
    `[ ! -s "$FULL_CSV" ]`, true only while the file is EMPTY -- a
    preemption-truncated download (non-empty, header intact, body cut
    short) was accepted forever and wget -c was never re-invoked. This test
    would FAIL if that gate were reintroduced: it requires the marker-based
    `needs_fetch` gate around the exams.csv fetch, and explicitly forbids
    the old `-s` pattern from reappearing anywhere in the file."""
    assert 'if needs_fetch "$FULL_CSV_MARKER" "$FORCE"; then' in code15_text, (
        "exams.csv fetch is not gated by needs_fetch"
    )
    # Only the CODE, not the comment documenting the fix (which legitimately
    # quotes the old broken gate) -- non-comment lines must never contain it.
    code_lines = [line for line in code15_text.splitlines()
                 if line.strip() and not line.strip().startswith("#")]
    assert not any('[ ! -s "$FULL_CSV" ]' in line for line in code_lines), (
        "the old buggy non-empty-file gate is back in live code -- it "
        "accepts a preemption-truncated (non-empty) download forever"
    )
    assert not any('-s "$FULL_CSV"' in line for line in code_lines)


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
