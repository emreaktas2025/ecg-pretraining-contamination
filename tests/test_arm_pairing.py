"""Every real arm in the SLURM corpus has a matched random-init placebo.

WHY THIS FILE EXISTS. The placebo, not the estimand, is the load-bearing part
of this study: under the weak comparator the real arm reports Delta = +0.0737
with a CI excluding zero and an encoder that has never seen an ECG reproduces
97% of it. A real arm read without its own control is therefore not a weak
result, it is the specific error this project exists to name.

Until now that discipline was enforced in exactly one place --
``test_label_budget.py`` parses ``label_budget_sweep.sh`` and checks its pairs.
Every other job script was covered by nothing but the habit of writing the two
invocations next to each other. ``e6_st_mem.sh`` is the case that exposed the
gap: it introduces a SECOND model, and a placebo that silently kept
``run_placebo.py``'s ``--model ecg_fm`` default would have produced a file
named ``placebo_st_mem_*.json`` containing ecg_fm's control. Nothing
downstream would have noticed -- the two artifacts are separate files with no
shared field to disagree on.

TWO RULES, AND WHY THE FIRST ONE IS CORPUS-WIDE RATHER THAN PER-FILE. A real
arm and its placebo do not have to live in the same script and historically do
not: ``baseline2.sh`` produced ``probes_xresnet1d101.json`` and
``rerun_strong.sh`` produced its placebo. Requiring them to share a file would
have meant exempting the scripts that produced the paper's reference arms,
and an invariant whose exemption list contains the important cases is not an
invariant. So the check is over the directory: every comparator configuration
that any script runs a real arm at must be run as a placebo somewhere, by a
model that arm actually covers.
"""
from __future__ import annotations

import pathlib
import re

SLURM = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "slurm"

# The comparator settings that must agree between an arm and its placebo. Not
# --out (the filenames are deliberately different) and not --epochs, which
# --min-steps overrides when it binds.
COMPARATOR_KEYS = ("--arch", "--recipe", "--batch-size",
                   "--label-patients", "--label-fraction", "--min-steps")

# argparse defaults, so an omitted flag compares equal to one passed
# explicitly. A pair that differs only in which side spelled the default out
# is a matched pair.
DEFAULTS = {"--arch": "small", "--recipe": "original", "--batch-size": "32",
            "--label-patients": None, "--label-fraction": "1.0",
            "--min-steps": None}

def runnable_models() -> set[str]:
    """The models a bare ``run_probes.py`` actually fits.

    Read from the codebase rather than hardcoded, because this is the set that
    decides how many real arms a single unnarrowed invocation produces -- and
    that set grows whenever a model is added to the registry.
    """
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
    from ecgcontam.corpora import CORPORA, is_e2_eligible
    from ecgcontam.models.registry import MODELS
    return {m for m in CORPORA
            if m in MODELS and is_e2_eligible(m)}


def _invocations(script: str) -> list[str]:
    """Command lines in one script, backslash continuations joined."""
    text = (SLURM / script).read_text()
    text = re.sub(r"\\\n\s*", " ", text)
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def _flags(line: str) -> dict[str, str]:
    toks = line.split()
    return {t: toks[i + 1] for i, t in enumerate(toks)
            if t.startswith("--") and i + 1 < len(toks)
            and not toks[i + 1].startswith("--")}


def _config(line: str) -> tuple:
    f = _flags(line)
    return tuple(f.get(k, DEFAULTS[k]) for k in COMPARATOR_KEYS)


def _scripts() -> list[str]:
    return sorted(p.name for p in SLURM.glob("*.sh"))


# run_sph_replication.py is a THIRD driver that produces a real arm, and this
# file did not know it existed. It computes the post-hoc SPH replication gap,
# and until 2026-09-13 it had no placebo path at all -- so a guard whose whole
# subject is "no arm without its control" was blind to an entire arm. It is
# treated here exactly like run_probes.py: a real arm when its two tags agree,
# a placebo when they differ.
SPH_DRIVER = "scripts/run_sph_replication.py"


def _is_sph_placebo(line: str) -> bool:
    f = _flags(line)
    return f.get("--fm-tag", "ecg_fm") != f.get("--baseline-tag", "ecg_fm")


def _estimand(line: str) -> str:
    """Which estimand an invocation computes.

    NOT just the comparator. The SPH driver's gap is a mean over six in-corpus
    datasets minus sph; the primary gap is a mean over six minus CODE-15%.
    They share a comparator and a model and are different quantities, so a
    placebo for one is not a control for the other.

    The first version of this rule matched on comparator and model alone and
    duly reported the unpaired SPH arm as covered, because placebo_diag.sh runs
    a default-comparator ecg_fm placebo for the PRIMARY estimand. A guard that
    accepts the wrong control is worse than one that accepts none, because it
    reads as a pass.
    """
    return "sph" if SPH_DRIVER in line else "primary"


def _calls(kind: str) -> list[tuple[str, str]]:
    """(script, line) for every invocation that produces an arm of this kind.

    ``probes`` is run_probes.py plus the SPH driver run with matching tags;
    ``placebo`` is run_placebo.py plus the SPH driver run with a random-init
    fm tag.
    """
    out = [(s, ln) for s in _scripts() for ln in _invocations(s)
           if f"scripts/run_{kind}.py" in ln]
    for s in _scripts():
        for ln in _invocations(s):
            if SPH_DRIVER not in ln:
                continue
            placebo = _is_sph_placebo(ln)
            if (kind == "placebo") == placebo:
                out.append((s, ln))
    return out


def _probe_models(line: str) -> set[str]:
    """Which models a real arm covers.

    ``--only-model`` is repeatable and only ever NARROWS; absent, run_probes.py
    iterates every mapped, eligible, runnable model -- so an unnarrowed call
    produces a real arm for EACH of them, and each of those needs its own
    placebo.

    This used to return a sentinel that any single placebo satisfied, which is
    a hole rather than a rule. E9 walked straight through it: its job scripts
    run `run_probes.py --arch small --recipe strong` with no --only-model, so
    they fitted ecg_fm AND st_mem, while the paired `run_placebo.py` names
    `--model ecg_fm` and covers only the first. The test passed; ST-MEM's two
    E9 arms have no control, and this project's own rule is that such an arm
    may not be read.
    """
    if SPH_DRIVER in line:
        # The SPH driver's gap arm is ecg_fm only -- hubert_ecg's row is
        # UNSTATED and partition_side refuses it, exactly as in E2.
        return {"ecg_fm"}
    toks = line.split()
    named = {toks[i + 1] for i, t in enumerate(toks)
             if t == "--only-model" and i + 1 < len(toks)}
    return named or runnable_models()


def test_the_scan_finds_the_scripts_it_claims_to_check():
    """A glob that matches nothing passes forever. Name the files that must be
    in the corpus, so a rename moves the test rather than disabling it."""
    scripts = _scripts()
    for required in ("e6_st_mem.sh", "baseline2.sh", "rerun_strong.sh",
                     "label_budget_sweep.sh", "run_experiments.sh",
                     "run_sph_replication.sh"):
        assert required in scripts, f"{required} is gone from scripts/slurm/"
    assert len(_calls("probes")) >= 5
    assert len(_calls("placebo")) >= 5


def test_every_real_arm_has_a_placebo_at_the_same_comparator():
    def _placebo_model(line: str) -> str:
        if SPH_DRIVER in line:
            return _flags(line).get("--baseline-tag", "ecg_fm")
        return _flags(line).get("--model", "ecg_fm")

    placebos = [(s, ln, _config(ln), _placebo_model(ln), _estimand(ln))
                for s, ln in _calls("placebo")]

    for script, line in _calls("probes"):
        want = _config(line)
        models = _probe_models(line)
        est = _estimand(line)
        covered = {m for s, _, cfg, m, e in placebos
                   if cfg == want and e == est}
        uncovered = sorted(models - covered)
        assert not uncovered, (
            f"{script} runs a real arm at "
            f"{dict(zip(COMPARATOR_KEYS, want))} for {sorted(models)} on the "
            f"{est!r} estimand, and {uncovered} have no matching placebo at "
            f"those settings anywhere in scripts/slurm/. A real arm without "
            f"its own "
            f"random-init control is the error the placebo exists to name, in "
            f"both directions: under one comparator ECG-FM reports "
            f"Delta=+0.0737 with a CI excluding zero and an encoder that has "
            f"never seen an ECG reproduces 97% of it, while ST-MEM's real arm "
            f"reports nothing and its placebo alone reports +0.0389 with a CI "
            f"excluding zero. Either way the arm alone is not readable.")


def test_a_placebo_never_mixes_one_models_control_into_anothers_arm():
    """``--model``, ``--baseline-tag`` and ``--fm-tag`` must name one model.

    ``--model`` supplies the in-corpus/held-out partition, ``--baseline-tag``
    decides whose prepared signals the comparator trains on, and ``--fm-tag``
    is the embedding directory read as the probe arm. They default to ecg_fm
    independently, so adding ``--fm-tag st_mem_randinit`` and forgetting the
    other two yields a file that looks like an ST-MEM placebo and is not: the
    two arms would have seen different inputs (250 Hz x 9 s against
    500 Hz x 5 s) and the comparison would be meaningless in a way no
    downstream field records.
    """
    for script, line in _calls("placebo"):
        f = _flags(line)
        model = (f.get("--baseline-tag", "ecg_fm") if SPH_DRIVER in line
                 else f.get("--model", "ecg_fm"))
        baseline = f.get("--baseline-tag", "ecg_fm")
        fm = f.get("--fm-tag", "ecg_fm_randinit")
        assert baseline == model, (
            f"{script}: --baseline-tag {baseline} against --model {model}. "
            f"The comparator would train on one model's prepared signals and "
            f"be scored against another model's partition.")
        # Two legitimate values. `<model>_randinit` is the placebo proper; a
        # bare `<model>` is the SELF-CHECK, which pushes the real embeddings
        # through the placebo harness to show the harness is not what produces
        # the gap (placebo_diag.sh). Anything else is a cross-model mix-up.
        assert fm in (model, f"{model}_randinit"), (
            f"{script}: --fm-tag {fm} belongs to neither {model} nor "
            f"{model}_randinit.")
