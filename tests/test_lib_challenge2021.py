"""Real control-flow tests for scripts/slurm/lib_challenge2021.sh:
`verify_no_html_mirror`, and (added for the parallel-staging task)
`challenge_source_pairs`, `filter_sources`, and `source_key_for_index`.

Finding 2 (Important) of the live-SLURM staging review: the Challenge run
was observed writing
    /scratch/maktas2/ecgcontam/challenge2021/chapman/g10/index.html.tmp
-- `wget -r` (even with `-R "index.html*"`, which stage_challenge2021.sh
already passes) can leave PhysioNet's directory-listing pages, or partial
fragments of them, sitting next to the real .hea/.mat records. A sibling
project on this same cluster was bitten by exactly this: a PTB-XL copy that
turned out to be a web scrape, and its setup script now hard-fails with
"ERROR: records100/ contains .html files -- this is a web mirror, not a
dataset copy". stage_challenge2021.sh now carries the same guard.

These tests `source` the real scripts/slurm/lib_challenge2021.sh and call
`verify_no_html_mirror` against genuine fixture directories on disk, then
assert on the function's own exit status -- the same approach
tests/test_lib_code15.py uses for verify_and_mark_shard, and for the same
reason: a text assertion on stage_challenge2021.sh's source cannot observe
whether an `if` actually gates the `touch "$marker"` call.

`filter_sources` and `source_key_for_index` (added so one invocation of
stage_challenge2021.sh can stage a SUBSET of sources, and so a SLURM job
array can drive six of those invocations in parallel -- see
submit_stage_challenge2021.sh) get the exact same real-function-call
treatment below, for the same reason: this repo has already had text-only
assertions on shell scripts reviewed as insufficient three times (see
tests/test_stage_scripts_cwd.py's and tests/test_lib_code15.py's module
docstrings), so any new decision logic here is tested by actually calling
the function against real bash and inspecting its real stdout/stderr/exit
status, not by grepping the surrounding script text.

Mutation check (done by hand during development, not committed as a test --
see the staging report for the transcript): mutating filter_sources so the
"unrecognised key" branch's `return 1` is replaced with a no-op (the
unrecognised key is silently dropped instead of rejected) makes
test_filter_sources_unrecognised_key_fails_loudly_and_names_valid_keys
below fail -- confirming it discriminates. Likewise, mutating
source_key_for_index's range check from `-ge` to `-gt` (an off-by-one that
accepts INDEX == n) makes
test_source_key_for_index_out_of_range_index_fails below fail.
"""
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = REPO_ROOT / "scripts" / "slurm" / "lib_challenge2021.sh"

ALL_SIX_PAIRS = [
    "chapman_shaoxing:chapman",
    "cpsc_2018:cpsc",
    "cpsc_2018_extra:cpsc_extra",
    "georgia:georgia",
    "ningbo:ningbo",
    "ptb-xl:ptbxl",
]
ALL_SIX_KEYS = ["chapman", "cpsc", "cpsc_extra", "georgia", "ningbo", "ptbxl"]


def _run_bash(script: str, cwd: Path) -> subprocess.CompletedProcess:
    """Runs `script` in bash after sourcing lib_challenge2021.sh, from `cwd`."""
    full = f'source "{LIB}"\n{script}\n'
    return subprocess.run(["bash", "-c", full], cwd=cwd, capture_output=True, text=True, check=False)


def _clean_source_dir(tmp_path) -> Path:
    """A dataset directory with only the expected .hea/.mat pairs -- no html."""
    d = tmp_path / "chapman"
    d.mkdir()
    (d / "A001.hea").write_text("dummy header")
    (d / "A001.mat").write_bytes(b"dummy signal")
    return d


# --- verify_no_html_mirror: real filesystem check ---------------------------

def test_clean_source_dir_passes(tmp_path):
    d = _clean_source_dir(tmp_path)
    result = _run_bash(f'verify_no_html_mirror "{d}"', cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_bare_index_html_fails(tmp_path):
    d = _clean_source_dir(tmp_path)
    (d / "index.html").write_text("<html>PhysioNet directory listing</html>")
    result = _run_bash(f'verify_no_html_mirror "{d}"', cwd=tmp_path)
    assert result.returncode != 0
    assert "index.html" in result.stderr


def test_nested_index_html_fails(tmp_path):
    """The live failure was nested (challenge2021/chapman/g10/index.html.tmp),
    not at the top level of the staged source -- the check must be recursive."""
    d = _clean_source_dir(tmp_path)
    nested = d / "g10"
    nested.mkdir()
    (nested / "index.html").write_text("<html>directory listing</html>")
    result = _run_bash(f'verify_no_html_mirror "{d}"', cwd=tmp_path)
    assert result.returncode != 0


def test_partial_index_html_tmp_fragment_fails(tmp_path):
    """This is the EXACT artifact observed live: a job preempted mid-fetch of
    a directory-listing page leaves `index.html.tmp` behind even though
    stage_challenge2021.sh's wget call already passes `-R "index.html*"` --
    that reject decision happens only after the full page downloads, so a
    kill mid-download leaves the .tmp fragment on disk. A naive
    `-name "*.html"` glob would MISS this (the file does not end in
    `.html`); the check must catch `*.html*` generally."""
    d = _clean_source_dir(tmp_path)
    g10 = d / "g10"
    g10.mkdir()
    (g10 / "index.html.tmp").write_text("<html>truncated director")
    result = _run_bash(f'verify_no_html_mirror "{d}"', cwd=tmp_path)
    assert result.returncode != 0, (
        "verify_no_html_mirror must catch index.html.tmp fragments, not "
        "just a bare index.html -- this is the exact filename observed live"
    )


def test_html_mirror_blocks_marker_from_being_written(tmp_path):
    """Drives the exact call-site pattern stage_challenge2021.sh uses
    (`if ! verify_no_html_mirror ...; then exit 1; fi` before
    `touch "$marker"`) to confirm the marker is never reached, not just
    that the function itself returns non-zero in isolation."""
    d = _clean_source_dir(tmp_path)
    (d / "index.html").write_text("<html>directory listing</html>")
    marker = d / ".staging_complete"

    script = (
        f'if ! verify_no_html_mirror "{d}"; then exit 1; fi\n'
        f'touch "{marker}"\n'
    )
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode != 0
    assert not marker.exists(), (
        "a stray .html file under a staged source must block the "
        "completion marker from ever being written -- mirrors the sibling "
        "project's 'this is a web mirror, not a dataset copy' guard"
    )


def test_clean_source_dir_reaches_the_marker(tmp_path):
    """Sanity check on the same call-site pattern: a genuinely clean source
    directory must NOT be blocked -- the marker is written normally."""
    d = _clean_source_dir(tmp_path)
    marker = d / ".staging_complete"

    script = (
        f'if ! verify_no_html_mirror "{d}"; then exit 1; fi\n'
        f'touch "{marker}"\n'
    )
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists()


def test_lib_is_not_meant_to_be_executed_directly_only_sourced():
    """Sanity check that the file is plain sourceable bash (no shebang-driven
    top-level side effects) -- executing it directly should do nothing
    harmful and exit 0 (it only defines a function)."""
    result = subprocess.run(["bash", str(LIB)], capture_output=True, text=True, check=False)
    assert result.returncode == 0


# --- challenge_source_pairs: the single source of truth ---------------------

def test_challenge_source_pairs_is_the_documented_six(tmp_path):
    """Sanity check that the registry itself is exactly the six documented
    pairs, in the documented order -- everything below relies on this."""
    result = _run_bash("challenge_source_pairs", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines() == ALL_SIX_PAIRS


# --- filter_sources: real selection/validation logic, no text assertions ---

def _pairs_arg() -> str:
    """The six real pairs, individually quoted, for splicing into a bash
    call as separate positional arguments."""
    return " ".join(f'"{p}"' for p in ALL_SIX_PAIRS)


def test_filter_sources_selects_exactly_the_requested_sources_and_no_others(tmp_path):
    """The core requirement: a space-separated filter must select EXACTLY
    the named sources -- not more (e.g. accidentally matching a prefix) and
    not fewer (e.g. dropping one of the two requested)."""
    script = f'filter_sources "cpsc georgia" {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    selected = result.stdout.strip().splitlines()
    assert selected == ["cpsc_2018:cpsc", "georgia:georgia"], (
        f"expected exactly the cpsc and georgia pairs and nothing else, got {selected!r}"
    )


def test_filter_sources_accepts_a_comma_separated_list_too(tmp_path):
    script = f'filter_sources "cpsc,georgia" {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines() == ["cpsc_2018:cpsc", "georgia:georgia"]


def test_filter_sources_single_key_selects_only_that_one_source(tmp_path):
    """Regression guard against a substring-match bug: "cpsc" must not also
    pull in "cpsc_extra" (they share a prefix)."""
    script = f'filter_sources "cpsc" {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines() == ["cpsc_2018:cpsc"], (
        "filter_sources('cpsc', ...) must select only cpsc, not cpsc_extra too"
    )


def test_filter_sources_unrecognised_key_fails_loudly_and_names_valid_keys(tmp_path):
    """A typo in ECGCONTAM_CHALLENGE_SOURCES must FAIL, not silently stage
    zero sources and exit 0 looking like a successful (merely empty) run --
    and the error must name the valid keys so the fix is obvious."""
    script = f'filter_sources "cpsc,bogus_typo" {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode != 0, (
        "filter_sources must fail on an unrecognised key, not exit 0 with "
        f"partial/empty output (stdout was {result.stdout!r})"
    )
    assert result.stdout.strip() == "", (
        "no sources should be printed at all once an unrecognised key is "
        "found -- a partial selection would look like a successful, "
        "just-smaller-than-expected run"
    )
    assert "bogus_typo" in result.stderr
    for key in ALL_SIX_KEYS:
        assert key in result.stderr, (
            f"error message does not name valid key {key!r} -- "
            f"stderr was: {result.stderr!r}"
        )


def test_filter_sources_empty_filter_selects_all_six_in_order(tmp_path):
    """Behaviour preservation: ECGCONTAM_CHALLENGE_SOURCES unset (an empty
    filter string) must select every source, in the original order -- a
    plain, non-array run of stage_challenge2021.sh must keep staging all
    six sequentially exactly as it did before this task."""
    script = f'filter_sources "" {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines() == ALL_SIX_PAIRS


def test_filter_sources_result_feeds_the_real_registry_not_just_a_fixture(tmp_path):
    """End-to-end sanity check that filter_sources works against the REAL
    challenge_source_pairs() output (not just the ALL_SIX_PAIRS fixture
    list above, which could drift from the real registry unnoticed)."""
    script = 'filter_sources "ningbo" $(challenge_source_pairs)'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines() == ["ningbo:ningbo"]


# --- source_key_for_index: SLURM_ARRAY_TASK_ID -> source key ---------------

def test_source_key_for_index_maps_the_first_index_correctly(tmp_path):
    """Both-ends-of-the-range check, low end: index 0 must map to the FIRST
    pair's registry key (chapman), matching how SLURM assigns array task 0
    to the first --array element."""
    script = f'source_key_for_index 0 {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "chapman"


def test_source_key_for_index_maps_the_last_index_correctly(tmp_path):
    """Both-ends-of-the-range check, high end: index 5 (n=6, 0-based) must
    map to the LAST pair's registry key (ptbxl) -- an off-by-one here would
    either crash or silently pick the wrong (second-to-last) source."""
    script = f'source_key_for_index 5 {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ptbxl"


def test_source_key_for_index_every_index_maps_to_the_matching_key(tmp_path):
    """Belt-and-suspenders over the whole range, not just the two ends."""
    for i, expected_key in enumerate(ALL_SIX_KEYS):
        script = f'source_key_for_index {i} {_pairs_arg()}'
        result = _run_bash(script, cwd=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == expected_key, (
            f"index {i} mapped to {result.stdout.strip()!r}, expected {expected_key!r}"
        )


def test_source_key_for_index_out_of_range_index_fails(tmp_path):
    """n=6 pairs means valid indices are 0-5; index 6 (exactly one past the
    end -- the classic off-by-one) must fail loudly, not silently stage
    nothing or wrap around to index 0."""
    script = f'source_key_for_index 6 {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode != 0, (
        "source_key_for_index must fail for an out-of-range index, not "
        f"exit 0 (stdout was {result.stdout!r})"
    )
    assert result.stdout.strip() == "", "no key should be printed for an out-of-range index"
    assert "out of range" in result.stderr
    assert "0-5" in result.stderr, (
        f"error message does not name the valid range 0-5 -- stderr was: {result.stderr!r}"
    )


def test_source_key_for_index_negative_index_fails(tmp_path):
    """A negative index is also out of range and must fail the same way,
    not be accepted as some kind of Python-style "from the end" index."""
    script = f'source_key_for_index -1 {_pairs_arg()}'
    result = _run_bash(script, cwd=tmp_path)

    assert result.returncode != 0
    assert result.stdout.strip() == ""


def test_source_key_for_index_one_past_the_last_valid_index_still_fails(tmp_path):
    """Explicit boundary check immediately adjacent to the last VALID index
    (5): index 6 must fail even though 5 succeeds -- catches an off-by-one
    where the range check uses `-gt` instead of `-ge`."""
    ok = _run_bash(f'source_key_for_index 5 {_pairs_arg()}', cwd=tmp_path)
    bad = _run_bash(f'source_key_for_index 6 {_pairs_arg()}', cwd=tmp_path)

    assert ok.returncode == 0 and ok.stdout.strip() == "ptbxl"
    assert bad.returncode != 0
