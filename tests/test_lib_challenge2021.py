"""Real control-flow tests for scripts/slurm/lib_challenge2021.sh's
`verify_no_html_mirror`.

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
"""
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = REPO_ROOT / "scripts" / "slurm" / "lib_challenge2021.sh"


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
