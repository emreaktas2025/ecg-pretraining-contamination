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
