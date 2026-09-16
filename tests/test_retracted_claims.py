"""A standing guard against retracted claims reappearing in the repository.

WHY THIS FILE EXISTS. Five separate claims in this project were retracted after
being found wrong, and every one of them was later found still sitting in some
corner the retraction had missed: a figure caption, a SLURM header, the
abstract, an appendix's own duplicate of the contributions list. In each case
the retraction was correct and thorough in the place the author was looking,
and incomplete everywhere else. Grepping by hand found them one at a time, four
sweeps apart, which is not a process.

A paper about other people's documentation practice cannot ship a retracted
claim. This test makes each retraction permanent: once a claim is listed here,
it cannot come back without a test failure that says what was wrong with it and
which commit retracted it.

HOW TO USE IT. When you retract a claim, add a ``Retraction`` below in the same
commit. When a scan hits a place where the string is legitimate -- most often
the passage that *describes* the error, which the paper should keep making --
add that file to ``allowed_in`` with a reason, rather than weakening the
pattern. A pattern loose enough to pass everywhere guards nothing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# Everything a reader or reviewer could see, plus the source that produces it.
# Excludes .venv, .git, __pycache__ and results/ (artifacts record what a run
# actually produced, including superseded runs -- rewriting those would be
# falsifying the record, which is the opposite of the point).
SCANNED_GLOBS = (
    "paper/*.tex",
    "paper/*.bib",
    "src/**/*.py",
    "scripts/**/*.py",
    "scripts/**/*.sh",
    "tests/**/*.py",
    "*.md",
    "docs/**/*.md",
)


@dataclass(frozen=True)
class Retraction:
    """One claim that was found wrong, and must not reappear."""

    pattern: str
    what: str          # the claim, as it was stated
    why: str           # why it is wrong
    retracted_in: str  # the commit that retracted it
    allowed_in: dict[str, str] = field(default_factory=dict)
    """Path suffix -> why the string is legitimate there.

    The common case is a passage that reports the error on purpose. The paper
    says "an earlier draft reported a 50% non-disclosure rate; that was our
    error"; deleting that sentence would hide the correction rather than make
    it.

    Prefer the LINE-level marker below to a whole-file exemption. Exempting a
    file is blunt: PLAN.md both states current facts and records superseded
    ones, so exempting it for +0.0581 would stop guarding the half that
    matters.
    """


# `retracted-ok: <reason>` exempts the line it appears on. `retracted-ok(N):
# <reason>` also exempts the next N lines, for prose that names an error across
# a paragraph. The count is EXPLICIT on purpose: an open-ended block marker
# would quietly swallow whatever was appended after it, which is exactly how
# the five original retractions survived. The reason is required -- an
# unexplained exemption is a retracted claim wearing a badge.
#
# Written as a comment in whatever the host format is: <!-- ... --> in
# Markdown, % in LaTeX, # in Python.
LINE_EXEMPTION_RE = re.compile(
    r"retracted-ok(?:\((?P<span>\d{1,2})\))?:\s*(?P<reason>[^\n]{12,})")
MAX_EXEMPTION_SPAN = 12


def _exempt_lines(lines: list[str]) -> set[int]:
    """0-indexed line numbers exempted by a marker."""
    exempt: set[int] = set()
    for i, line in enumerate(lines):
        m = LINE_EXEMPTION_RE.search(line)
        if not m:
            continue
        exempt.add(i)
        span = int(m.group("span") or 0)
        assert span <= MAX_EXEMPTION_SPAN, (
            f"line {i + 1}: retracted-ok span of {span} is too broad; an "
            f"exemption that large is a file-level allowlist in disguise"
        )
        exempt.update(range(i + 1, i + 1 + span))
    return exempt


RETRACTIONS = (
    Retraction(
        pattern=r"identical to run_probes\.py by construction",
        what=(
            "the placebo self-check is identical to the real arm by "
            "construction, so its output is the licence for reading the "
            "placebo"
        ),
        why=(
            "It is not an identity and the two committed artifacts disagree: "
            "probes.json's gap is 0.07374205408489719 and "
            "placebo_selfcheck.json's is 0.07403278289526517. Six of seven "
            "datasets and both probe arms are bit-identical -- the whole "
            "2.9e-04 is chapman's supervised comparator, which is NOT "
            "deterministic. Over three passes in one process (job 1887291) "
            "chapman's macro-AUROC came back 0.965889 / 0.959279 / 0.963701 "
            "while ptbxl returned the same number three times, cuDNN having "
            "chosen a nondeterministic convolution kernel for one shape and "
            "not the other. The check is now a derived tolerance of 0.0011016 "
            "ENFORCED by run_placebo.py --self-check-against, rather than a "
            "sentence asserting something that was never true."
        ),
        retracted_in="HEAD",
        allowed_in={
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"does not require a reader to agree with us about which\s+comparator is sound",
        what=(
            "that the real-minus-placebo difference staying flat across four "
            "comparators is an empirical robustness result, and a stronger "
            "statement than 'no effect survives a sound comparator'"
        ),
        why=(
            "It is an ALGEBRAIC IDENTITY, not a finding. advantage = probe - "
            "comparator, and a real arm and its placebo share the comparator "
            "EXACTLY -- that is what makes it a control. So in "
            "gap_real - gap_placebo every comparator term cancels and only the "
            "two probe arms survive, and the probe is a logistic regression on "
            "frozen embeddings that no comparator setting reaches. Verified on "
            "the SPH arms, where the two comparators give 0.037600189786 and "
            "0.037600189786 -- identical to sixteen significant figures, with "
            "identical per-dataset probe differences. The small wobble in the "
            "primary estimand's four values (+0.0022, +0.0027, +0.0034, "
            "+0.0010) is not comparator sensitivity either: it is "
            "like_for_like_advantage restricting to the class intersection "
            "scorable by BOTH arms, so a comparator that can score a different "
            "class set shifts which classes the mean runs over. Presenting an "
            "identity as a replication is the exact practice this paper is "
            "about. The comparator-invariance is still worth stating -- as a "
            "DERIVED property of the placebo-corrected estimator, which is a "
            "better argument than four accidental agreements -- but never as "
            "evidence gathered across comparators."
        ),
        retracted_in="HEAD",
        allowed_in={"tests/test_retracted_claims.py": "this guard"},
    ),
    Retraction(
        pattern=r"\b0\.528\b",
        what="the EEG comparator's matched clinical task decoded at 0.528",
        why=(
            "That figure appears nowhere in Zare (2026). The verified numbers "
            "are 0.527 (LaBraM) to 0.568 (REVE) against 0.734 for a classical "
            "comparator, and the model must be named. refs.bib has carried an "
            "explicit DO NOT QUOTE note on 0.528 since 2026-08-29."
        ),
        retracted_in="9330f05",
        allowed_in={
            "paper/refs.bib": "the DO NOT QUOTE note itself names the figure",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"Edoardo-BS",
        what="HuBERT-ECG's checkpoint is Edoardo-BS/hubert-ecg-base",
        why=(
            "That id 307-redirects and was never loaded. The checkpoint this "
            "project actually probes is Edoardo-Coppola/hubert-ecg-base, which "
            "is what models/registry.py passes to from_pretrained. Reporting a "
            "checkpoint nobody loaded makes the run unreproducible."
        ),
        retracted_in="refs.bib note, 2026-08-29",
        allowed_in={
            "paper/refs.bib": "the correction note names the wrong id",
            "docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md":
                "a dated planning record; it documents the id being wrong",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"non-disclosure rate (?:of |is |was )?(?:0\.5\b|50\\?%)|"
                r"\b50\\?% non-disclosure\b",
        what="half the cells in the contamination map are undisclosed",
        why=(
            "Every one of the five mapped models states its pretraining corpus "
            "in a primary source. The non-disclosure rate is ZERO. The map "
            "marked HuBERT-ECG undisclosed because its preprint returns HTTP "
            "403 to automated retrieval -- our error, not the authors'. In a "
            "paper about disclosure practice this is the worst possible claim "
            "to get wrong."
        ),
        retracted_in="6da04ca",
        allowed_in={
            "paper/main.tex": "app:map reports the error on purpose",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"\+?0\.0581\b",
        what="the contamination gap is +0.0581",
        why=(
            "A superseded run on uncorrected Ningbo labels. The corrected "
            "original-comparator gap is +0.0737, and it is itself an artifact "
            "of comparator collapse rather than a finding: the random-init "
            "placebo reproduces 97% of it. The reportable result under a sound "
            "comparator is +0.0066 against a placebo of +0.0056."
        ),
        retracted_in="370bec8",
        allowed_in={
            "tests/test_retracted_claims.py": "this guard",
            # These carry it as a fixture value or as narrative about the
            # superseded run, not as the project's reported result.
            "tests/test_run_placebo.py": "fixture value for the superseded run",
            "tests/test_figures.py": "fixture value for the superseded run",
            "tests/test_run_probes.py": "narrates the leave-one-out diagnosis",
            "scripts/run_probes.py": "docstring recording why LODO was added",
            "scripts/run_placebo.py": "docstring recording the falsification test",
            "scripts/diagnose_baseline.py": "the script that diagnosed it",
        },
    ),
    Retraction(
        pattern=r"\bnine\b(?=[^.]{0,80}\b(?:databases|sources|datasets)\b)",
        what="PhysioNet/CinC 2021 pools nine previously separate databases",
        why=(
            "It pools EIGHT: CPSC, CPSC-Extra, StPetersburg, PTB, PTB-XL, "
            "Georgia, Chapman-Shaoxing, Ningbo. Measured from "
            "data/dx_mapping_scored.csv and the staged v1.0.3 tree, not "
            "quoted. 'Nine' also broke the paper's own arithmetic: nine minus "
            "the two ECG-FM excludes is seven, not the six we report."
        ),
        retracted_in="refs.bib note",
        allowed_in={
            "paper/refs.bib": "the correction note states the old count",
            "docs/superpowers/plans/2026-08-26-ecg-pretraining-contamination.md":
                "a dated planning record; it preserves what was believed then",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"\b131,149\b",
        what="PhysioNet 2021 totals 131,149 annotated recordings",
        why=(
            "Taken from a CinC proceedings PDF for v1.0.2, not the v1.0.3 "
            "release this project staged, and that paper may tally databases "
            "differently from the training tree. Unverified against the "
            "primary source, so it is quoted nowhere."
        ),
        retracted_in="refs.bib note",
        allowed_in={
            "paper/refs.bib": "the note explains why the figure is unused",
            "PLAN.md": "the dated pre-registration records what was believed then",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"(?:map (?:for|over|of) the )?two ECG\s+foundation models|"
                r"contamination map (?:for|over) two\b",
        what="a contamination map for the two ECG foundation models we can probe",
        why=(
            "The map covers FIVE models: ECG-FM, HuBERT-ECG, ST-MEM, MERL and "
            "ECGFounder. Two is the number whose checkpoints load, which is a "
            "different claim and belongs in Methods, not in the contributions."
        ),
        retracted_in="828ce57, and again in 7d0c127",
        allowed_in={"tests/test_retracted_claims.py": "this guard"},
    ),
    Retraction(
        pattern=r"bootstrap (?:does |can )?se(?:e|es) between-dataset|"
                r"see BETWEEN-dataset variability|"
                r"sees? between-corpus variability",
        what=("a two-dataset held-out arm lets the patient-level bootstrap "
              "see between-dataset variability, so its interval is wider"),
        why=(
            "The bootstrap resamples patients WITHIN each dataset and never "
            "resamples the datasets themselves, so arm length buys no "
            "between-corpus variability at all. Averaging two dataset-level "
            "advantages is, if anything, LESS variable than taking one -- "
            "Var(mean) is (1/k^2) * sum(Var_i), which shrinks in k unless the "
            "added datasets are far noisier. ST-MEM's interval is wider "
            "because CPSC-Extra and Georgia are small and class-sparse, not "
            "because its arm is longer. The observation was right and the "
            "mechanism was invented; it mattered because it was offered as a "
            "partial cure for the study's most important limitation, and the "
            "limitation is in fact not addressed by arm length at any length."
        ),
        retracted_in="the commit adding this entry",
        allowed_in={"tests/test_retracted_claims.py": "this guard"},
    ),
    Retraction(
        pattern=r"[Tt]his is cuDNN selecting|"
                r"is cuDNN selecting a nondeterministic",
        what=("the comparator's run-to-run nondeterminism IS cuDNN selecting "
              "a nondeterministic convolution kernel per tensor shape"),
        why=(
            "diagnose_determinism.py established THAT the comparator is "
            "bit-irreproducible on chapman and exact on ptbxl. It never "
            "varied cudnn.deterministic or use_deterministic_algorithms, so "
            "it tested nothing about the cause. The dataset-specific "
            "signature is consistent with the cuDNN hypothesis and does not "
            "discriminate it from any other source of nondeterminism. That "
            "script's own docstring called it a hypothesis and said the "
            "project does not report hypotheses as findings; the paper "
            "reported it as one. The +/-0.0011 tolerance is derived from the "
            "measured spread and does not depend on the explanation, so "
            "nothing numeric changed -- only the claim."
        ),
        retracted_in="the commit adding this entry",
        allowed_in={
            "scripts/diagnose_determinism.py":
                "the docstring states the hypothesis and says it is one",
            "tests/test_retracted_claims.py": "this guard",
        },
    ),
    Retraction(
        pattern=r"class-intersection effect rather than a comparator|"
                r"on the primary arms, where it does\s+move",
        what=("the residual variation in Delta - Delta_placebo across "
              "comparators is a class-intersection effect -- the advantage "
              "averages over classes scorable by both arms, and a different "
              "comparator scores a different class set"),
        why=(
            "Measured, and false. The classes scorable by both arms are "
            "IDENTICAL under the reference and strong comparators on every "
            "dataset, and the comparator term the difference of advantages "
            "leaves behind is exactly zero "
            "(results/diagnostics/cancellation_diag.json). The comparator's "
            "holdout is GroupShuffleSplit(random_state=seed), which does not "
            "depend on arch, recipe, epochs or batch size, so the class set "
            "could not have moved. The real cause is that the identity needs "
            "both arms scored against the same comparator FIT: recomputed "
            "from shared cached predictions the corrected advantages are "
            "identical to 8 d.p. across both comparators, while the "
            "separately-fitted committed artifacts deviate -- by exactly zero "
            "on five of six in-corpus datasets and by -0.0035 on Chapman, the "
            "one dataset whose comparator is not bit-reproducible. "
            "WHAT MAKES THIS THE WORST OF THE DAY'S FOUR: the paragraph said "
            "we had checked it. We had checked the SPH half, where the "
            "explanation holds, and asserted the primary half, where it does "
            "not."
        ),
        retracted_in="the commit adding this entry",
        allowed_in={"tests/test_retracted_claims.py": "this guard"},
    ),
)


def _scanned_files() -> list[Path]:
    seen: dict[Path, None] = {}
    for pattern in SCANNED_GLOBS:
        for path in REPO.glob(pattern):
            if path.is_file() and ".venv" not in path.parts:
                seen[path] = None
    return sorted(seen)


def _rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def test_the_scan_actually_reaches_the_paper_and_the_source():
    """A guard that silently scans nothing passes forever.

    Globs are easy to get subtly wrong -- a renamed directory, a moved paper --
    and the failure mode is invisible: the suite stays green while guarding
    nothing. So assert the corpus this test claims to cover is really there.
    """
    scanned = {_rel(p) for p in _scanned_files()}
    for required in ("paper/main.tex", "paper/refs.bib", "PLAN.md",
                     "DONE_STATE.md", "src/ecgcontam/corpora.py"):
        assert required in scanned, f"{required} is not being scanned"
    assert len(scanned) > 40, f"only {len(scanned)} files scanned; globs look wrong"


@pytest.mark.parametrize("retraction", RETRACTIONS,
                         ids=[r.what[:40] for r in RETRACTIONS])
def test_a_retracted_claim_has_not_come_back(retraction: Retraction):
    regex = re.compile(retraction.pattern)
    hits: list[str] = []
    for path in _scanned_files():
        rel = _rel(path)
        if any(rel.endswith(allowed) for allowed in retraction.allowed_in):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()
        exempt = _exempt_lines(lines)
        for i, line in enumerate(lines):
            if regex.search(line) and i not in exempt:
                hits.append(f"  {rel}:{i + 1}: {line.strip()[:110]}")

    assert not hits, (
        f"\nRETRACTED CLAIM HAS REAPPEARED\n"
        f"  claim:        {retraction.what}\n"
        f"  why it is wrong: {retraction.why}\n"
        f"  retracted in: {retraction.retracted_in}\n"
        f"found in:\n" + "\n".join(hits) +
        "\n\nIf this occurrence is legitimate -- a passage that reports the "
        "error on purpose -- mark THAT LINE with a `retracted-ok: <reason>` "
        "comment, or, if the whole file is a record of superseded work, add it "
        "to that Retraction's allowed_in with a reason. Do not loosen the "
        "pattern."
    )


def test_every_line_exemption_carries_a_reason():
    """An exemption with no reason is a retracted claim wearing a badge.

    The regex requires >=12 characters after the colon, so this test is really
    checking the inverse: that nobody wrote a bare `retracted-ok` that the
    regex ignored, leaving them believing a line was exempt when it is not.
    """
    bare = re.compile(r"retracted-ok(?:\(\d{1,2}\))?(?!\s*(?:\(\d{1,2}\))?:\s*\S)")
    offenders = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path.name == "test_retracted_claims.py":
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if bare.search(line):
                offenders.append(f"  {_rel(path)}:{lineno}")
    assert not offenders, (
        "`retracted-ok` with no reason does not exempt anything -- the scan "
        "still fails on these lines and the author will not know why:\n"
        + "\n".join(offenders))


def test_every_retraction_documents_why_and_where():
    """A retraction with no reason is folklore, and folklore gets overridden.

    The failure message is the only place a future reader learns why a string
    is banned, so an empty ``why`` makes this whole file useless at the moment
    it fires.
    """
    for r in RETRACTIONS:
        assert r.what and r.why and r.retracted_in, r.pattern
        assert len(r.why) > 60, f"{r.pattern}: reason too thin to act on"
        for path_suffix, reason in r.allowed_in.items():
            assert reason, f"{r.pattern}: {path_suffix} allowed with no reason"


def test_no_unfilled_markers_survive_in_the_paper_source():
    """The paper's own rule: a compiled PDF containing TODO must not ship.

    main.tex defines \\resultTODO, \\needscite and \\verifyTODO so that an
    unfilled placeholder is impossible to miss in a rendered PDF. That only
    works if something checks before submission rather than after.
    """
    tex = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
    body = "\n".join(line for line in tex.splitlines()
                     if not line.lstrip().startswith("%"))
    for macro in (r"\resultTODO{", r"\needscite{", r"\verifyTODO{"):
        # The \newcommand definitions are the only permitted occurrences.
        uses = body.count(macro) - body.count(r"\newcommand{" + macro[:-1] + "}")
        assert uses <= 0, f"{macro} still used in paper/main.tex ({uses} uses)"

    bib = (REPO / "paper" / "refs.bib").read_text(encoding="utf-8")
    fields = "\n".join(line for line in bib.splitlines()
                       if not line.lstrip().startswith("%"))
    assert "TODO" not in fields, (
        "refs.bib has a TODO in a printed field. plainnat prints `note`, so a "
        "TODO there renders into the bibliography."
    )


# ---------------------------------------------------------------------------
# Per-encoder drop counts, pinned to the artifact that produced them.
#
# The paper reported "nineteen records" as though it were a property of the
# study. It is ECG-FM's. ST-MEM drops 83 from the same files, because the crop
# window differs -- and the two five-second encoders drop byte-identical sets
# while both are strict subsets of the nine-second one's. A paper about other
# people's reporting cannot report one encoder's figure as the study's, and a
# number that was wrong once is exactly the kind that drifts back.
# ---------------------------------------------------------------------------

def test_the_paper_reports_per_encoder_drop_counts_that_match_the_artifact():
    import json
    root = REPO
    art = root / "results" / "e4" / "dropped_records.json"
    if not art.exists():
        pytest.skip("results/e4/dropped_records.json not generated in this tree")
    d = json.loads(art.read_text())

    assert d["mismatches"] == [], (
        "the two known drop mechanisms no longer account for the extracted "
        "counts; the paper's data-handling paragraph is describing something "
        "that is not what ran")

    per = {m: sum(v["per_model"][m]["non_finite_drops"]
                  for v in d["datasets"].values())
           for m in d["native_fs"]}
    assert per["ecg_fm"] == 19
    assert per["hubert_ecg"] == 19
    assert per["st_mem"] == 83
    assert sum(v["n_with_non_finite_raw"] for v in d["datasets"].values()) == 103

    # Only Ningbo and Georgia are affected; the paper says so explicitly.
    affected = {k for k, v in d["datasets"].items() if v["n_with_non_finite_raw"]}
    assert affected == {"ningbo", "georgia"}

    # The nesting claim: identical five-second sets, strict subsets of ST-MEM's.
    for ds in affected:
        n = d["nesting"][ds]
        assert "ecg_fm==hubert_ecg" in n["identical_pairs"]
        assert "ecg_fm<st_mem" in n["strict_subsets"]

    # Whitespace-collapsed, because LaTeX source is line-wrapped and a phrase
    # that happens to straddle a break is not a different phrase.
    tex = re.sub(r"\s+", " ", (root / "paper" / "main.tex").read_text())
    for figure in ("$103$ records carry a non-finite raw sample",
                   "drop $19$", "drops $83$", "$4.4\\times$ as many"):
        assert figure in tex, f"the paper no longer states {figure!r}"


def test_the_papers_st_mem_numbers_match_the_artifacts():
    """Gate G2's result, pinned. Two models, and a placebo that excludes zero.

    The placebo half is the one that matters most: the paper's central
    methodological claim now rests on a random-init control REPORTING an
    effect, and a number that drifted here would take the claim with it.
    """
    import json
    real = REPO / "results" / "e2" / "probes_st_mem_xresnet1d101.json"
    plac = REPO / "results" / "e4" / "placebo_st_mem_xresnet1d101.json"
    if not (real.exists() and plac.exists()):
        pytest.skip("ST-MEM artifacts not present in this tree")

    m = json.loads(real.read_text())["models"]["st_mem"]
    s = json.loads(plac.read_text())["placebo"]

    assert m["ci"]["covers_zero"] is True, (
        "ST-MEM's real arm is reported in the paper as a pre-registered null")
    assert s["ci"]["covers_zero"] is False, (
        "the paper's sharpest claim is that ST-MEM's PLACEBO excludes zero; if "
        "it no longer does, that passage is wrong")

    # The partition: a two-dataset held-out arm is the whole point of E6.
    assert set(m["in_corpus"]) == {"chapman", "ningbo", "code15"}
    assert set(m["held_out"]) == {"cpsc_extra", "georgia"}
    assert set(s["in_corpus"]) == set(m["in_corpus"])
    assert set(s["held_out"]) == set(m["held_out"])

    tex = re.sub(r"\s+", " ", (REPO / "paper" / "main.tex").read_text())
    for stated, actual in (("-0.0062", m["gap"]), ("+0.0389", s["gap"])):
        assert stated in tex, f"the paper no longer states {stated}"
        assert abs(float(stated) - actual) < 5e-5, (
            f"the paper states {stated} but the artifact says {actual:+.6f}")

    # The real-minus-placebo difference, and its scale against the measured
    # reproducibility tolerance -- the paper leans on that comparison twice.
    diff = m["gap"] - s["gap"]
    assert abs(diff - (-0.0451)) < 5e-5
    det = REPO / "results" / "e4" / "determinism_diag.json"
    if det.exists():
        tol = json.loads(det.read_text())["implied_estimand_tolerance"]
        assert abs(diff) > 20 * tol, (
            "the paper calls ST-MEM's difference forty times the tolerance")
        assert 0.0010 < tol, (
            "the paper says ECG-FM's +0.0010 sits INSIDE the tolerance; if the "
            "tolerance has fallen below it that sentence is now false")


def test_the_comparator_decomposition_matches_its_artifacts():
    """E9 / gate G3, pinned.

    Two claims rest on this table and they are different in kind. The first is
    attribution -- the recipe, not the architecture, produced the retracted
    +0.0737 -- and it could drift with a re-run. The second is the paper's
    strongest general statement: that real-minus-placebo is flat and small at
    EVERY comparator, including the one whose interval excludes zero. If any
    arm's difference grows, that sentence stops being true.
    """
    import json
    steps = [
        ("results/e2/probes.json", "results/e4/placebo.json"),
        ("results/e2/probes_small_strong_b32.json",
         "results/e4/placebo_small_strong_b32.json"),
        ("results/e2/probes_small_strong_b128.json",
         "results/e4/placebo_small_strong_b128.json"),
        ("results/e2/probes_xresnet1d101.json",
         "results/e4/placebo_xresnet1d101.json"),
    ]
    if not all((REPO / a).exists() and (REPO / b).exists() for a, b in steps):
        pytest.skip("decomposition artifacts not present in this tree")

    reals, diffs = [], []
    for pf, lf in steps:
        r = json.loads((REPO / pf).read_text())["models"]["ecg_fm"]["gap"]
        pl = json.loads((REPO / lf).read_text())["placebo"]["gap"]
        reals.append(r)
        diffs.append(r - pl)

    # Attribution: the recipe step carries almost all of the fall.
    total = reals[-1] - reals[0]
    recipe = reals[1] - reals[0]
    assert recipe / total > 0.90, (
        f"the paper attributes 96% of the fall to the recipe; this tree says "
        f"{100 * recipe / total:.0f}%")

    # The load-bearing claim: the difference does not move.
    assert max(abs(d) for d in diffs) < 0.005, (
        f"real-minus-placebo is no longer flat across comparators: {diffs}. "
        f"The paper's strongest general statement depends on it.")
    for stated, actual in zip(("+0.0022", "+0.0027", "+0.0034", "+0.0010"), diffs):
        assert abs(float(stated) - actual) < 5e-5, (
            f"the paper's table states {stated}, artifact says {actual:+.6f}")


def test_st_mem_placebo_excludes_zero_at_every_comparator():
    """Table: ST-MEM at three comparators.

    The paper's answer to "isn't that just the comparator you preferred?" is
    that the placebo excludes zero at all three and the difference is constant
    to within 0.002. Both halves are asserted: a real arm that stopped covering
    zero, or a placebo that started covering it, would each break the passage.
    """
    import json
    rows = [
        ("results/e2/probes_small_strong_b32.json",
         "results/e4/placebo_st_mem_small_strong_b32.json"),
        ("results/e2/probes_small_strong_b128.json",
         "results/e4/placebo_st_mem_small_strong_b128.json"),
        ("results/e2/probes_st_mem_xresnet1d101.json",
         "results/e4/placebo_st_mem_xresnet1d101.json"),
    ]
    if not all((REPO / a).exists() and (REPO / b).exists() for a, b in rows):
        pytest.skip("ST-MEM three-comparator artifacts not present")

    diffs = []
    for pf, lf in rows:
        r = json.loads((REPO / pf).read_text())["models"]["st_mem"]
        pl = json.loads((REPO / lf).read_text())["placebo"]
        assert r["ci"]["covers_zero"] is True, f"{pf}: real arm no longer null"
        assert pl["ci"]["covers_zero"] is False, (
            f"{lf}: the placebo no longer excludes zero, which is the whole "
            f"claim of that table")
        assert set(r["in_corpus"]) == {"chapman", "ningbo", "code15"}
        assert set(r["held_out"]) == {"cpsc_extra", "georgia"}
        diffs.append(r["gap"] - pl["gap"])

    assert max(diffs) - min(diffs) < 0.002, (
        f"the paper says the difference is constant to within 0.002; "
        f"spread is now {max(diffs) - min(diffs):.4f} over {diffs}")
    for stated, actual in zip((-0.0448, -0.0466, -0.0451), diffs):
        assert abs(stated - actual) < 5e-5


def test_the_papers_sph_numbers_match_the_artifacts():
    """Section: a second held-out corpus.

    Every number the SPH section states, against the four artifacts it states
    them from. The section is the only place in the paper reporting a
    comparator-free quantity that is not near zero, so it is the one most
    likely to be quietly wrong and the one a reviewer will check first.

    The abstract quotes the same two numbers and is checked here too, because
    an abstract that drifted from its own section would be the exact failure
    this file exists for.
    """
    import json
    files = {
        "reference real": "results/sph/replication.json",
        "reference placebo": "results/sph/replication_placebo.json",
        "strong real": "results/sph/replication_xresnet1d101.json",
        "strong placebo": "results/sph/replication_placebo_xresnet1d101.json",
    }
    if not all((REPO / f).exists() for f in files.values()):
        pytest.skip("SPH replication artifacts not present")

    gaps, stated = {}, {
        "reference real": (+0.0692, +0.0626, +0.0763, False),
        "reference placebo": (+0.0316, +0.0228, +0.0404, False),
        "strong real": (+0.0032, -0.0027, +0.0094, True),
        "strong placebo": (-0.0344, -0.0429, -0.0256, False),
    }
    for name, rel in files.items():
        node = json.loads((REPO / rel).read_text())["replication"]
        assert node["posthoc"] is True, (
            f"{rel} no longer declares itself post-hoc; the section's first "
            f"claim about it is that it is")
        assert set(node["posthoc_held_out"]) == {"sph"}
        point, lo, hi, covers = stated[name]
        ci = node["ci"]
        assert abs(ci["point"] - point) < 5e-5, f"{name}: {ci['point']:+.6f}"
        assert abs(ci["lo"] - lo) < 5e-5 and abs(ci["hi"] - hi) < 5e-5
        assert ci["covers_zero"] is covers, (
            f"{name}: the paper's table says covers_zero={covers}")
        gaps[name] = node["replication_gap"]

    # +0.0376 at BOTH comparators is the section's headline and the numerical
    # evidence for the identity derived in the decomposition section.
    ref = gaps["reference real"] - gaps["reference placebo"]
    strong = gaps["strong real"] - gaps["strong placebo"]
    assert abs(ref - strong) < 1e-12, (
        f"the comparator no longer cancels: {ref!r} vs {strong!r}. The paper "
        f"derives that it must, so a failure here is a bug in the pipeline, "
        f"not a new empirical result.")
    assert abs(ref - 0.0376) < 5e-5, f"stated +0.0376, artifact {ref:+.6f}"

    # ... against +0.0022 on the pre-registered held-out corpus, which is the
    # comparison both the section and the abstract turn on.
    probes = json.loads((REPO / "results/e2/probes.json").read_text())
    placebo = json.loads((REPO / "results/e4/placebo.json").read_text())
    code15 = (probes["models"]["ecg_fm"]["gap"] - placebo["placebo"]["gap"])
    assert abs(code15 - 0.0022) < 5e-5, f"stated +0.0022, artifact {code15:+.6f}"
    assert ref > 15 * code15, (
        "the paper says SPH is some seventeen times CODE-15%; if that ratio "
        "collapsed the section would be making a claim it cannot support")

    # Per-dataset: SPH lowest of seven, and the two leave-one-out values.
    real = json.loads((REPO / files["reference real"]).read_text())["replication"]
    plac = json.loads((REPO / files["reference placebo"]).read_text())["replication"]
    corrected = {}
    for arm in ("in_corpus", "posthoc_held_out"):
        for ds in real[arm]:
            corrected[ds] = real[arm][ds] - plac[arm][ds]
    assert min(corrected, key=corrected.get) == "sph"
    assert abs(corrected["sph"] - 0.0519) < 5e-4
    in_corpus = {k: v for k, v in corrected.items() if k != "sph"}
    largest = sorted(in_corpus, key=in_corpus.get, reverse=True)[:2]
    for drop, want in zip(largest, (0.0311, 0.0326)):
        rest = [v for k, v in in_corpus.items() if k != drop]
        assert abs(sum(rest) / len(rest) - corrected["sph"] - want) < 5e-4, (
            f"leave-one-out dropping {drop}")

    # THE ABSTRACT MUST SURVIVE A READER WITH A CALCULATOR. It quotes the
    # strong comparator's real arm and placebo; anyone subtracting them gets
    # +0.0010, so the abstract must not then name a single comparator-free
    # value of +0.0022, which belongs to a different comparator. It quotes the
    # range instead, and this pins the range's endpoints to the artifacts.
    corrected = {}
    for name, rp, pp in (
            ("reference", "results/e2/probes.json", "results/e4/placebo.json"),
            ("small_strong_32", "results/e2/probes_small_strong_b32.json",
             "results/e4/placebo_small_strong_b32.json"),
            ("small_strong_128", "results/e2/probes_small_strong_b128.json",
             "results/e4/placebo_small_strong_b128.json"),
            ("strong", "results/e2/probes_xresnet1d101.json",
             "results/e4/placebo_xresnet1d101.json")):
        if not ((REPO / rp).exists() and (REPO / pp).exists()):
            continue
        corrected[name] = (
            json.loads((REPO / rp).read_text())["models"]["ecg_fm"]["gap"]
            - json.loads((REPO / pp).read_text())["placebo"]["gap"])
    if len(corrected) == 4:
        assert abs(min(corrected.values()) - 0.0010) < 5e-5
        assert abs(max(corrected.values()) - 0.0034) < 5e-5
        # The abstract's own arithmetic: strong real minus strong placebo.
        assert abs(corrected["strong"] - 0.0010) < 5e-5, (
            "the abstract quotes +0.0066 against +0.0056; their difference "
            "must be the low end of the range it then states")

    text = (REPO / "paper" / "main.tex").read_text()
    assert "+0.0376" in text
    assert "$+0.0010$ to $+0.0034$" in text, (
        "the abstract must give the comparator-free quantity as a range on "
        "CODE-15%, not a single value belonging to one comparator")


def test_the_ningbo_collapse_is_attributed_to_the_recipe_by_an_intervention():
    """The paper says the reference comparator's collapse on Ningbo is caused
    by the training loop rather than the data, and cites the recipe-only arm
    as the intervention that isolates it.

    That arm holds the architecture at SmallResNet1d and the batch size at 32
    and changes only the recipe, so if the collapse survived it the claim
    would be unsupported -- and the paper would be doing exactly what it was
    caught doing three times elsewhere: naming a mechanism consistent with a
    result instead of one tested against it.

    Pinned with the confounded number too. Under the strong comparator the
    same dataset also recovers, but that arm changes the architecture as well
    and cannot carry the claim; the paper says so, and this asserts the
    distinction is real rather than rhetorical.
    """
    import json
    ref = REPO / "results/e2/probes.json"
    recipe_only = REPO / "results/e2/probes_small_strong_b32.json"
    strong = REPO / "results/e2/probes_xresnet1d101.json"
    if not all(p.exists() for p in (ref, recipe_only, strong)):
        pytest.skip("comparator decomposition artifacts not present")

    def ningbo(path):
        d = json.loads(path.read_text())
        node = d["baselines"].get("ecg_fm", d["baselines"])
        return float(node["ningbo"]["macro"]), d["comparator"]

    collapsed, c_ref = ningbo(ref)
    recovered, c_rec = ningbo(recipe_only)
    also, c_str = ningbo(strong)

    # The intervention must change the recipe AND NOTHING ELSE.
    assert c_ref["arch"] == c_rec["arch"] == "small"
    assert c_ref["batch_size"] == c_rec["batch_size"] == 32
    assert c_ref["recipe"] == "original" and c_rec["recipe"] == "strong"

    assert abs(collapsed - 0.6052) < 5e-4, collapsed
    assert abs(recovered - 0.9846) < 5e-4, recovered
    assert recovered - collapsed > 0.3, (
        "the recipe-only arm no longer recovers Ningbo, so the paper's causal "
        "claim has lost the intervention that supports it")

    # And the confounded arm really is confounded.
    assert c_str["arch"] != c_ref["arch"] and c_str["batch_size"] != 32
    assert abs(also - 0.993) < 1e-3

    text = (REPO / "paper" / "main.tex").read_text()
    assert "0.9846" in text, (
        "the paper must quote the arm that isolates the claim, not only the "
        "confounded one")


# --------------------------------------------------------------------------
# Every four-decimal number the Results and Limitations sections state is
# either read straight out of an artifact or is a DIFFERENCE of two artifact
# values. There is no third category, and a number in a third category is
# either stale or invented.
#
# The sweep below establishes that mechanically; the table under it pins the
# derived ones, which the sweep cannot check because a difference appears in
# no file by construction. Between them there is no number in the paper's
# empirical sections that nothing is watching.
# --------------------------------------------------------------------------

def _results_section(text: str) -> str:
    start = text.index(r"\section{Results}")
    end = text.index(r"\section{The contamination map in full}")
    body = text[start:end]
    return "\n".join("" if l.strip().startswith("%") else l.split("%")[0]
                     for l in body.split("\n"))


def _artifact_floats() -> set:
    import json
    vals = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, float) or (isinstance(o, int)
                                      and not isinstance(o, bool)):
            vals.add(float(o))

    for path in (REPO / "results").rglob("*.json"):
        try:
            walk(json.loads(path.read_text()))
        except Exception:
            continue
    return vals


# Each entry names a number the paper states, and the computation over
# artifacts that produces it. A plain difference of two gaps covers most of
# them; the SPH per-dataset quantities do not fit that shape, so an entry
# carries a callable rather than a pair of filenames.
def _node(rel: str) -> dict:
    import json
    d = json.loads((REPO / "results" / rel).read_text())
    for key in ("placebo", "replication"):
        if key in d:
            return d[key]
    return d["models"]["ecg_fm"]


def _gap(rel: str) -> float:
    node = _node(rel)
    return float(node.get("gap", node.get("replication_gap")))


def _stmem_gap(rel: str) -> float:
    import json
    d = json.loads((REPO / "results" / rel).read_text())
    node = d["placebo"] if "placebo" in d else d["models"]["st_mem"]
    return float(node["gap"])


def _corrected_per_dataset(real_rel: str, placebo_rel: str) -> dict:
    """Per-dataset real-minus-placebo advantage, which is comparator-free."""
    r, p = _node(real_rel), _node(placebo_rel)
    out = {}
    for arm in ("in_corpus", "held_out", "posthoc_held_out"):
        for ds in r.get(arm, {}):
            out[ds] = float(r[arm][ds]) - float(p[arm][ds])
    return out


def _sph_corrected():
    return _corrected_per_dataset("sph/replication.json",
                                  "sph/replication_placebo.json")


def _sph_leave_one_out(rank: int) -> float:
    """SPH's gap on the comparator-free arm with the rank-th largest
    in-corpus dataset dropped. rank 0 is the largest."""
    c = _sph_corrected()
    held = c.pop("sph")
    drop = sorted(c, key=c.get, reverse=True)[rank]
    rest = [v for k, v in c.items() if k != drop]
    return sum(rest) / len(rest) - held


DERIVED = [
    # (stated, label, needed artifacts, computation)
    (-0.0671, "decomposition: total fall",
     ["e2/probes_xresnet1d101.json", "e2/probes.json"],
     lambda: _gap("e2/probes_xresnet1d101.json") - _gap("e2/probes.json")),
    (-0.0643, "decomposition: recipe only",
     ["e2/probes_small_strong_b32.json", "e2/probes.json"],
     lambda: _gap("e2/probes_small_strong_b32.json") - _gap("e2/probes.json")),
    (-0.0082, "decomposition: architecture",
     ["e2/probes_xresnet1d101.json", "e2/probes_small_strong_b128.json"],
     lambda: _gap("e2/probes_xresnet1d101.json")
     - _gap("e2/probes_small_strong_b128.json")),
    (0.0053, "decomposition: batch size",
     ["e2/probes_small_strong_b128.json", "e2/probes_small_strong_b32.json"],
     lambda: _gap("e2/probes_small_strong_b128.json")
     - _gap("e2/probes_small_strong_b32.json")),

    # The label-budget negative control on our own design: the fractional arms
    # swing tenfold, the equal-count arms are flat.
    (-0.0715, "fractional 1%",
     ["e2/probes_xresnet1d101_lf01.json", "e4/placebo_xresnet1d101_lf01.json"],
     lambda: _gap("e2/probes_xresnet1d101_lf01.json")
     - _gap("e4/placebo_xresnet1d101_lf01.json")),
    (-0.0220, "fractional 5%",
     ["e2/probes_xresnet1d101_lf05.json", "e4/placebo_xresnet1d101_lf05.json"],
     lambda: _gap("e2/probes_xresnet1d101_lf05.json")
     - _gap("e4/placebo_xresnet1d101_lf05.json")),
    (-0.0070, "fractional 10%",
     ["e2/probes_xresnet1d101_lf10.json", "e4/placebo_xresnet1d101_lf10.json"],
     lambda: _gap("e2/probes_xresnet1d101_lf10.json")
     - _gap("e4/placebo_xresnet1d101_lf10.json")),
    (-0.0913, "equal count 100",
     ["e2/probes_xresnet1d101_n100.json", "e4/placebo_xresnet1d101_n100.json"],
     lambda: _gap("e2/probes_xresnet1d101_n100.json")
     - _gap("e4/placebo_xresnet1d101_n100.json")),
    (-0.0876, "equal count 300",
     ["e2/probes_xresnet1d101_n300.json", "e4/placebo_xresnet1d101_n300.json"],
     lambda: _gap("e2/probes_xresnet1d101_n300.json")
     - _gap("e4/placebo_xresnet1d101_n300.json")),
    (-0.0814, "equal count 1000",
     ["e2/probes_xresnet1d101_n1000.json", "e4/placebo_xresnet1d101_n1000.json"],
     lambda: _gap("e2/probes_xresnet1d101_n1000.json")
     - _gap("e4/placebo_xresnet1d101_n1000.json")),

    # ST-MEM: real minus placebo at two of its three comparators.
    (-0.0448, "st_mem corrected, small/strong/32",
     ["e2/probes_small_strong_b32.json",
      "e4/placebo_st_mem_small_strong_b32.json"],
     lambda: _stmem_gap("e2/probes_small_strong_b32.json")
     - _stmem_gap("e4/placebo_st_mem_small_strong_b32.json")),
    (-0.0451, "st_mem corrected, xresnet1d101/strong/128",
     ["e2/probes_st_mem_xresnet1d101.json",
      "e4/placebo_st_mem_xresnet1d101.json"],
     lambda: _stmem_gap("e2/probes_st_mem_xresnet1d101.json")
     - _stmem_gap("e4/placebo_st_mem_xresnet1d101.json")),

    # The comparator-free quantity on each held-out corpus, and the SPH
    # per-dataset numbers the section quotes.
    (0.0022, "code15 corrected, reference comparator",
     ["e2/probes.json", "e4/placebo.json"],
     lambda: _gap("e2/probes.json") - _gap("e4/placebo.json")),
    (0.0376, "sph corrected, reference comparator",
     ["sph/replication.json", "sph/replication_placebo.json"],
     lambda: _gap("sph/replication.json")
     - _gap("sph/replication_placebo.json")),
    (0.0669, "sph: smallest in-corpus corrected advantage",
     ["sph/replication.json", "sph/replication_placebo.json"],
     lambda: min(v for k, v in _sph_corrected().items() if k != "sph")),
    (0.1217, "sph: largest in-corpus corrected advantage",
     ["sph/replication.json", "sph/replication_placebo.json"],
     lambda: max(v for k, v in _sph_corrected().items() if k != "sph")),
    (0.0311, "sph: dropping the largest in-corpus dataset",
     ["sph/replication.json", "sph/replication_placebo.json"],
     lambda: _sph_leave_one_out(0)),
    (0.0326, "sph: dropping the second largest",
     ["sph/replication.json", "sph/replication_placebo.json"],
     lambda: _sph_leave_one_out(1)),
]


@pytest.mark.parametrize("stated,label,needs,compute", DERIVED,
                         ids=[row[1] for row in DERIVED])
def test_each_derived_number_is_the_computation_it_claims_to_be(
        stated, label, needs, compute):
    for rel in needs:
        if not (REPO / "results" / rel).exists():
            pytest.skip(f"{rel} not present in this tree")
    actual = compute()
    assert abs(actual - stated) < 5e-4, (
        f"{label}: the paper states {stated:+.4f}, the artifacts give "
        f"{actual:+.4f}")
    assert f"{abs(stated):.4f}" in _results_section(
        (REPO / "paper" / "main.tex").read_text()), (
        f"{label}: {stated:+.4f} is pinned here but no longer appears in the "
        f"paper. Either the claim was dropped -- in which case drop this "
        f"entry -- or the number moved and this table went stale.")


def test_no_number_in_the_paper_is_unaccounted_for():
    """The sweep. Every four-decimal number in Results and Limitations must be
    in an artifact or in the DERIVED table above.

    This is the check that would catch a number that is simply wrong: one
    copied from an older run, transcribed with a digit flipped, or written
    from memory. None of the per-claim tests above can catch that, because
    each of them only looks at the claims someone thought to pin.
    """
    import re
    body = _results_section((REPO / "paper" / "main.tex").read_text())
    stated = {m.group(0) for m in re.finditer(r"-?\d\.\d{4}\b", body)}
    if not (REPO / "results" / "e2" / "probes.json").exists():
        pytest.skip("artifacts not present in this tree")
    vals = _artifact_floats()
    derived = {abs(row[0]) for row in DERIVED}

    unaccounted = []
    for s in sorted(stated):
        x = abs(float(s))
        if any(abs(x - abs(v)) < 5e-5 for v in vals):
            continue
        if any(abs(x - d) < 5e-4 for d in derived):
            continue
        unaccounted.append(s)

    assert not unaccounted, (
        "these numbers appear in the paper's Results or Limitations but in no "
        "artifact and in no DERIVED entry:\n  " + "\n  ".join(unaccounted) +
        "\n\nEither the number is stale or invented, or it is a legitimate "
        "derived quantity that belongs in DERIVED with the computation that "
        "produces it. Do not delete the number to make this pass.")


# --------------------------------------------------------------------------
# E12: the paired intervals, and the two predictions they tested.
# --------------------------------------------------------------------------

E12 = REPO / "results" / "e12" / "corrected_ci.json"

CORRECTED = {
    "code15 / reference comparator": (+0.002753, -0.002056, +0.007864, True),
    "code15 / strong comparator":    (+0.002753, -0.002056, +0.007864, True),
    "sph / reference comparator":    (+0.037600, +0.030106, +0.044936, False),
    "sph / strong comparator":       (+0.037600, +0.030106, +0.044936, False),
    "st_mem / strong comparator":    (-0.044658, -0.060291, -0.030340, False),
    "sph widened / strong comparator": (+0.020177, +0.014508, +0.025402, False),
}


@pytest.mark.parametrize("name", sorted(CORRECTED))
def test_the_paired_intervals_match_the_artifact(name):
    import json
    if not E12.exists():
        pytest.skip("results/e12/corrected_ci.json not generated")
    got = json.loads(E12.read_text())["pairs"][name]
    point, lo, hi, covers = CORRECTED[name]
    assert abs(got["point"] - point) < 5e-6, got["point"]
    assert abs(got["lo"] - lo) < 5e-6 and abs(got["hi"] - hi) < 5e-6
    assert got["covers_zero"] is covers
    assert got["paired_replicates"] == got["b"] == 2000, (
        "a replicate undefined in either arm would mean the interval is not "
        "over the full bootstrap, and the paper does not say so")


def test_the_comparator_collapse_prediction_was_confirmed():
    """The prediction recorded before this result existed.

    The committed artifacts' corrected values spread across comparators --
    +0.0010, +0.0022, +0.0027, +0.0034 -- and the paper attributes that to
    comparator REFIT nondeterminism rather than to anything about the
    comparator's specification. The test is to rescore every arm through the
    shared prediction cache and see whether the spread survives.

    It must not. Two comparators differing in architecture, recipe and batch
    size must now produce the same number, because the comparator is gone
    from the quantity. A surviving spread of order 0.0024 would mean the
    explanation is wrong and needs retracting in its turn.
    """
    import json
    if not E12.exists():
        pytest.skip("results/e12/corrected_ci.json not generated")
    pairs = json.loads(E12.read_text())["pairs"]
    for corpus in ("code15", "sph"):
        a = pairs[f"{corpus} / reference comparator"]["point"]
        b = pairs[f"{corpus} / strong comparator"]["point"]
        assert abs(a - b) < 1e-15, (
            f"{corpus}: {a!r} vs {b!r}. The comparator has not cancelled, so "
            f"the refit explanation in the decomposition section is wrong.")


def test_a_longer_held_out_arm_tightens_the_interval():
    """The withdrawn claim, settled by measurement.

    An earlier version said a two-dataset held-out arm WIDENS the interval by
    letting the bootstrap see between-dataset variability. The bootstrap
    resamples patients, never datasets, and Var(mean over k) shrinks in k --
    so it should tighten. The widened arm shares a comparator and a corpus
    with the single-corpus SPH arm, which makes it the clean comparison.
    """
    import json
    if not E12.exists():
        pytest.skip("results/e12/corrected_ci.json not generated")
    pairs = json.loads(E12.read_text())["pairs"]
    one = pairs["sph / strong comparator"]
    two = pairs["sph widened / strong comparator"]
    w1, w2 = one["hi"] - one["lo"], two["hi"] - two["lo"]
    assert w2 < w1, (
        f"the two-corpus arm's interval ({w2:.4f}) is not tighter than the "
        f"one-corpus arm's ({w1:.4f}); the correction in the limitations "
        f"section predicted it would be")
    assert abs(w1 - 0.0148) < 5e-4 and abs(w2 - 0.0109) < 5e-4


def test_the_strong_comparator_reproducibility_was_measured():
    """The tolerance was derived at the reference comparator and applied to
    results from the strong one. Under the tuned recipe nondeterminism is MORE
    widespread, not less: two of two datasets tested are irreproducible, where
    the reference comparator had one of seven."""
    import json
    path = REPO / "results" / "e4" / "determinism_diag_strong.json"
    if not path.exists():
        pytest.skip("strong-comparator determinism artifact not present")
    d = json.loads(path.read_text())
    assert d["comparator"]["arch"] == "xresnet1d101"
    assert d["comparator"]["recipe"] == "strong"
    for ds in ("cpsc_extra", "cpsc"):
        assert d["per_dataset"][ds]["bit_identical"] is False, ds
    assert abs(d["per_dataset"]["cpsc_extra"]["macro_auroc_spread"]
               - 0.00684) < 5e-5
    # The paper says +/-0.0011 survives as the right order for this arm.
    assert abs(d["implied_estimand_tolerance"] - 0.00114) < 5e-5
