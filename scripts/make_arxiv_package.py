"""Build a self-contained arXiv submission from paper/ (gate G6).

WHY A SCRIPT AND NOT A tar COMMAND. Three things about paper/ make it
unsubmittable as it stands, and each is silent rather than loud:

  1. The figures live OUTSIDE the paper directory --
     ``\\includegraphics{../results/figures/gaps.pdf}``. arXiv builds in a flat
     unpacked tree with no parent, so every figure would simply be missing and
     the build would emit four "file not found" errors among hundreds of lines.
  2. The paper is ANONYMOUS by default. ``tmlr.sty`` discards the
     ``\\author`` block entirely unless ``[preprint]`` or ``[accepted]`` is set
     (verified: with a sentinel author name, the default build shows
     "Anonymous authors" and not the sentinel; the ``[preprint]`` build shows
     the sentinel and not "Anonymous authors"). A preprint built without the
     option is an anonymous preprint, which defeats the purpose of posting one.
  3. arXiv does not run bibtex on a ``.bib``; it wants the ``.bbl``.

WHAT THIS REFUSES TO DO. It will not package a preprint whose author block is
still the anonymous placeholder. The entire purpose of gate G6 is to establish
priority, and priority requires a name. Failing here is better than uploading
a paper that claims nothing.

It also refuses to package a paper with unresolved references or a missing
figure, both of which are only visible in the log and both of which would
otherwise reach arXiv's build queue instead of this terminal.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
ANON_MARKERS = ("Anonymous Author", "anonymous@example.com",
                "Withheld for double-blind review")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="output directory (default: build/arxiv)")
    ap.add_argument("--allow-anonymous", action="store_true",
                    help="package even with the placeholder author block. For "
                         "testing the build only -- an anonymous preprint "
                         "establishes no priority.")
    args = ap.parse_args()

    out = pathlib.Path(args.out) if args.out else REPO / "build" / "arxiv"
    src = (PAPER / "main.tex").read_text()

    if not args.allow_anonymous:
        leaked = [m for m in ANON_MARKERS if m in src]
        if leaked:
            raise SystemExit(
                "refusing to package: paper/main.tex still carries the "
                f"anonymous placeholder ({', '.join(leaked)}).\n"
                "Gate G6 exists to establish priority and priority needs a "
                "name. Replace the \\author block with the real one -- it is "
                "safe to keep it there permanently, because tmlr.sty discards "
                "it unless [preprint] or [accepted] is set, which is verified "
                "by tests/test_paper_build.py.")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # Style and bibliography files, plus the .bbl arXiv actually reads.
    for name in ("tmlr.sty", "tmlr.bst", "fancyhdr.sty", "refs.bib", "main.bbl"):
        f = PAPER / name
        if f.exists():
            shutil.copy2(f, out / name)
    if not (out / "main.bbl").exists():
        raise SystemExit(
            "paper/main.bbl is missing. arXiv does not run bibtex on a .bib; "
            "build the paper locally first (pdflatex, bibtex, pdflatex x2).")

    # Figures, flattened into the package and the paths rewritten to match.
    figures = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)))
    rewritten = src
    for ref in figures:
        source = (PAPER / ref).resolve()
        if not source.exists():
            raise SystemExit(f"figure {ref} resolves to {source}, which does "
                             f"not exist -- the paper cannot build anywhere.")
        flat = source.name
        shutil.copy2(source, out / flat)
        rewritten = rewritten.replace(ref, flat)

    # [preprint]: de-anonymised, no "Reviewed on OpenReview" line.
    if "\\usepackage[preprint]{tmlr}" not in rewritten:
        rewritten = rewritten.replace("\\usepackage{tmlr}",
                                      "\\usepackage[preprint]{tmlr}")
    (out / "main.tex").write_text(rewritten)

    # Build it here, so a failure lands in this terminal and not arXiv's queue.
    for _ in range(2):
        proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"],
                              cwd=out, capture_output=True, text=True)
    log = (out / "main.log").read_text(errors="replace")
    problems = [line for line in log.splitlines()
                if "Undefined control sequence" in line
                or "LaTeX Warning: Reference" in line
                or "LaTeX Warning: Citation" in line
                or "not found" in line.lower()]
    if proc.returncode != 0 or problems:
        raise SystemExit("the packaged paper does not build cleanly:\n  "
                         + "\n  ".join(problems[:12] or ["pdflatex failed"]))

    pdf = out / "main.pdf"
    print(f"built {pdf} ({pdf.stat().st_size // 1024} KB)")
    if not args.allow_anonymous:
        text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                              text=True).stdout
        if "Anonymous authors" in text:
            raise SystemExit(
                "the built PDF still says 'Anonymous authors' -- the "
                "[preprint] option did not take effect. Do not upload this.")
    keep = sorted(p.name for p in out.iterdir()
                  if p.suffix in (".tex", ".sty", ".bst", ".bbl", ".pdf")
                  and p.name != "main.pdf")
    print("package contents:", ", ".join(keep))
    print(f"\ntar it with:  tar czf arxiv.tar.gz -C {out} " + " ".join(keep))


if __name__ == "__main__":
    main()
