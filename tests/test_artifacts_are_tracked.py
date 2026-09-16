"""Every artifact a test or the paper reads must be IN the repository.

`.gitignore` ignores `results/e2/*`, `results/e3/*` and `results/e4/*` wholesale
and re-admits files one name at a time. That is the right default -- those
directories also hold sweep outputs and scratch -- but it fails silently in one
direction: a new artifact is ignored unless somebody remembers to allowlist it,
`git add -A` says nothing, and the tests that read it `pytest.skip` on a clean
clone rather than failing.

That is exactly what happened to E6. The paper's ST-MEM section, its abstract
and its reproducibility tolerance were all written against
`probes_st_mem_xresnet1d101.json`, `placebo_st_mem_xresnet1d101.json`,
`controls_st_mem.json` and `determinism_diag.json`, and all four were ignored.
A clean clone would have had a paper citing numbers no file in the repository
contained, and every guard on them would have skipped.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent

# Artifacts the paper quotes or a guard asserts against. Adding a number to the
# paper means adding its source here.
REQUIRED = [
    "results/e1/summary.json",
    "results/e2/probes.json",
    "results/e2/probes_xresnet1d101.json",
    "results/e2/probes_st_mem_xresnet1d101.json",
    "results/e3/identity.json",
    "results/e4/controls.json",
    "results/e4/controls_st_mem.json",
    "results/e4/placebo.json",
    "results/e4/placebo_xresnet1d101.json",
    "results/e4/placebo_st_mem_xresnet1d101.json",
    # E9, the comparator decomposition (Table: which half did it).
    "results/e2/probes_small_strong_b32.json",
    "results/e2/probes_small_strong_b128.json",
    "results/e4/placebo_small_strong_b32.json",
    "results/e4/placebo_small_strong_b128.json",
    "results/e4/placebo_st_mem_small_strong_b32.json",
    "results/e4/placebo_st_mem_small_strong_b128.json",
    "results/e4/determinism_diag.json",
    "results/e4/dropped_records.json",
    "results/e10/near_duplicates.json",
    "results/e11/matched_shift.json",
]


def _tracked() -> set[str]:
    out = subprocess.run(["git", "ls-files", "results"], cwd=REPO,
                         capture_output=True, text=True, check=True)
    return set(out.stdout.split())


def _referenced_artifacts() -> dict[str, set[str]]:
    """Every results/*.json path mentioned in the tests, the scripts or the
    paper, and where each was mentioned.

    THE HAND-MAINTAINED LIST ABOVE FAILS THE SAME WAY .gitignore DOES. It only
    contains what somebody remembered to add, which is why it did not catch
    the three determinism artifacts the paper's cuDNN table was written
    against -- they were ignored, `git add -A` said nothing, and REQUIRED did
    not know about them. Deriving the set removes the step that depends on
    memory.
    """
    import re
    pattern = re.compile(r"results/[A-Za-z0-9_./-]+\.json")
    found: dict[str, set[str]] = {}
    roots = [REPO / "tests", REPO / "scripts", REPO / "paper" / "main.tex"]
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for f in files:
            try:
                text = f.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            for m in pattern.finditer(text):
                found.setdefault(m.group(0), set()).add(
                    f.relative_to(REPO).as_posix())
    return found


# Directories under results/ that are legitimately not in the repository.
# Everything else on disk must be tracked. Adding an entry here is a claim
# that the contents are regenerable scratch, not a result.
SCRATCH_PREFIXES = (
    "results/cache/",        # prediction cache: GBs of .npz, rebuilt on demand
    "results/embeddings/",
    "results/prepared/",
    "results/logs/",
    "results/figures/",      # tracked as PDFs, not JSON
)


def test_no_artifact_on_disk_is_untracked():
    """Fail CLOSED: every results JSON on disk is tracked, or the tree is wrong.

    The two checks above both ask "is what we reference present?" and both
    depend on somebody having written the reference down in a form the check
    can see. That is not enough, and this file's own history proves it twice:
    REQUIRED missed four E6 artifacts, and the derived scan misses the three
    determinism artifacts because the tests that read them build their paths
    as `root / "determinism_diag_strong.json"` rather than as a literal
    "results/..." string.

    This asks the opposite question, which needs no reference at all: is
    anything sitting on disk that a clean clone would not get? A new artifact
    now fails loudly and has to be classified -- allowlisted in .gitignore, or
    declared scratch above -- instead of silently working for whoever
    generated it and vanishing for everyone else.
    """
    results = REPO / "results"
    if not results.exists():
        pytest.skip("no results tree in this checkout")
    tracked = _tracked()
    stray = []
    for path in sorted(results.rglob("*.json")):
        rel = path.relative_to(REPO).as_posix()
        if any(rel.startswith(prefix) for prefix in SCRATCH_PREFIXES):
            continue
        if rel not in tracked:
            stray.append(rel)
    assert not stray, (
        "these result files exist on disk but are not in the repository, so a "
        "clean clone does not have them:\n  " + "\n  ".join(stray) +
        "\n\n.gitignore ignores results/e2, e3 and e4 wholesale and re-admits "
        "files one name at a time, so a new artifact is ignored by default. "
        "Either allowlist it there, or add its directory to SCRATCH_PREFIXES "
        "if it really is regenerable scratch.")


def test_no_referenced_artifact_is_silently_ignored():
    """The generalisation of the test below: anything the repository names, the
    repository must contain -- or must not have on disk either.

    A path that exists on disk, is referenced somewhere, and is NOT tracked is
    the exact failure this file exists for: it works for whoever generated it
    and vanishes for everybody else.
    """
    tracked = _tracked()
    offenders = []
    for path, where in sorted(_referenced_artifacts().items()):
        on_disk = (REPO / path).exists()
        if on_disk and path not in tracked:
            offenders.append(f"{path}  (referenced by {', '.join(sorted(where))})")
    assert not offenders, (
        "these artifacts exist on disk and are referenced, but are not tracked "
        "-- .gitignore allowlists results/e2, e3 and e4 one name at a time, so "
        "a new one is ignored by default:\n  " + "\n  ".join(offenders))


def test_every_artifact_the_paper_depends_on_is_tracked():
    tracked = _tracked()
    missing = [p for p in REQUIRED if p not in tracked]
    assert not missing, (
        "these artifacts are read by the paper or by a guard but are not in "
        "the repository:\n  " + "\n  ".join(missing)
        + "\n\n.gitignore ignores results/e2, e3 and e4 wholesale and re-admits "
          "files by name. Add a `!` line for each, or a clean clone has a paper "
          "citing numbers no file contains.")


def test_every_required_artifact_exists_on_disk():
    absent = [p for p in REQUIRED if not (REPO / p).exists()]
    assert not absent, (
        "tracked but missing from the working tree: " + ", ".join(absent))


@pytest.mark.parametrize("path", REQUIRED)
def test_each_required_artifact_is_readable_json(path):
    import json
    json.loads((REPO / path).read_text())


def test_the_prediction_cache_is_never_tracked():
    """The mirror-image rule. The cache is derived, regenerable and large --
    code15's entry runs to hundreds of MB -- and it was committed once already."""
    cached = sorted(p for p in _tracked() if p.startswith("results/cache/"))
    assert not cached, (
        "prediction-cache entries are tracked:\n  " + "\n  ".join(cached)
        + "\nThey are derived data, not artifacts.")
