"""The paper's anonymity switch, and the arXiv package's refusals.

paper/main.tex's header asserts that the real author block can live in the
file permanently because tmlr.sty discards it unless [preprint] or [accepted]
is set -- and then says, honestly, "it does not yet, because nothing checks
that claim automatically". This is that check.

It matters in one direction far more than the other. If the claim is WRONG and
somebody acts on it, a real name reaches a double-blind review build and the
submission is rejected without review. Verified empirically once (a sentinel
author name is absent from the default build and present in the [preprint]
one); pinned structurally here, so a re-vendored tmlr.sty cannot quietly
change it.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
STY = REPO / "paper" / "tmlr.sty"
TEX = REPO / "paper" / "main.tex"


def test_the_default_build_ignores_the_author_block_entirely():
    """The load-bearing property. In the non-accepted branch tmlr.sty must
    print a fixed anonymous line and must NOT reference \\@author -- if it
    referenced it, a real author block in the file would leak into review."""
    sty = STY.read_text()
    # The conditional nests (\if@accepted > \if@preprint), so a non-greedy
    # match to the first \fi finds the INNER branch. Anchor on the anonymous
    # line itself and take the statement it sits in: everything from the
    # \else that precedes it to the \fi that closes it.
    idx = sty.index("Anonymous authors")
    anon = sty[sty.rindex("\\else", 0, idx):sty.index("\\fi", idx)]
    assert "Anonymous authors" in anon
    assert "\\@author" not in anon, (
        "the non-accepted branch references \\@author, so a real author block "
        "in main.tex WOULD leak into a double-blind review build. The comment "
        "in main.tex's header saying otherwise is now false and must change "
        "before any real name is added.")


def test_preprint_implies_accepted_so_one_option_de_anonymises():
    sty = STY.read_text()
    assert re.search(r"\\DeclareOption\{preprint\}\{\s*\\@preprinttrue\s*"
                     r"\\@acceptedtrue", sty), (
        "[preprint] no longer implies [accepted], so it would not reach the "
        "branch that prints the real author block")


def test_the_submitted_paper_carries_no_options():
    """Whatever else changes, the file under review must be anonymous."""
    src = TEX.read_text()
    assert "\\usepackage{tmlr}" in src, (
        "paper/main.tex does not load tmlr.sty with no options -- if this is "
        "now [preprint] or [accepted], the review build is de-anonymised")


def test_the_arxiv_packager_refuses_an_anonymous_preprint():
    """A preprint exists to establish priority, which needs a name. The
    packager must refuse the placeholder rather than produce a paper that
    claims nothing."""
    script = REPO / "scripts" / "make_arxiv_package.py"
    proc = subprocess.run([sys.executable, str(script)],
                          capture_output=True, text=True, cwd=REPO)
    assert proc.returncode != 0
    assert "anonymous placeholder" in (proc.stdout + proc.stderr)


def test_every_figure_the_paper_includes_exists():
    """arXiv builds in a flat tree with no parent directory, so the
    ../results/figures paths cannot survive. The packager flattens them; this
    asserts the sources are all there to flatten."""
    src = TEX.read_text()
    refs = sorted(set(re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)))
    assert refs, "the paper includes no figures, which is unexpected"
    missing = [r for r in refs if not (REPO / "paper" / r).resolve().exists()]
    if missing and not (REPO / "results" / "figures").exists():
        pytest.skip("figures not generated in this tree")
    assert not missing, f"missing figure sources: {missing}"
    assert all(r.startswith("../") for r in refs), (
        "a figure path is no longer relative-to-parent; make_arxiv_package.py "
        "flattens by basename and would need revisiting")
