"""The self-check gate, which for most of this project's life was a comment.

``scripts/slurm/placebo_diag.sh`` asserted that running the placebo driver with
the pretrained tag is "identical to run_probes.py by construction" and called  retracted-ok: the docstring of the test replacing that claim
its output "the licence for reading the real placebo". Neither half held: it is
not an identity, and nothing checked it -- the number was printed for a human
to notice. These tests cover the gate that replaced it.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
run_placebo = importlib.import_module("run_placebo")


def _reference(tmp_path, gap: float) -> pathlib.Path:
    p = tmp_path / "probes.json"
    p.write_text(json.dumps({"models": {"ecg_fm": {"gap": gap}}}))
    return p


def test_a_gap_inside_the_tolerance_passes():
    """The case that actually happened: probes.json 0.07374205408489719 against
    placebo_selfcheck.json 0.07403278289526517, a difference of 2.9e-04. The
    harness was always fine; the claim about it was not."""
    tol = run_placebo.SELF_CHECK_TOLERANCE
    assert 0.00029072881036798 < tol, (
        "the observed self-check difference must sit inside the tolerance, or "
        "the committed artifacts do not pass their own gate")


def test_the_tolerance_is_the_measured_one(tmp_path):
    """Pinned to the measurement, so nobody can round it up to make a failure
    go away. chapman's macro-AUROC spread over three passes was 0.006610, and
    the estimand averages six in-corpus datasets."""
    art = (pathlib.Path(__file__).resolve().parent.parent
           / "results" / "e4" / "determinism_diag.json")
    if not art.exists():
        pytest.skip("results/e4/determinism_diag.json not generated in this tree")
    d = json.loads(art.read_text())
    assert run_placebo.SELF_CHECK_TOLERANCE == pytest.approx(
        d["implied_estimand_tolerance"], rel=1e-12), (
        "the tolerance in run_placebo.py has drifted from the artifact that "
        "derived it")
    assert d["per_dataset"]["chapman"]["bit_identical"] is False
    assert d["per_dataset"]["ptbxl"]["bit_identical"] is True


def test_a_gap_outside_the_tolerance_refuses(tmp_path):
    ref = _reference(tmp_path, 0.0737)
    with pytest.raises(SystemExit, match="SELF-CHECK FAILED"):
        run_placebo.assert_self_check({"gap": 0.0737 + 0.01}, ref, "ecg_fm")


def test_a_pass_records_what_it_compared(tmp_path):
    ref = _reference(tmp_path, 0.07374205408489719)
    v = run_placebo.assert_self_check(
        {"gap": 0.07403278289526517}, ref, "ecg_fm")
    assert v["passed"] is True
    assert v["abs_difference"] == pytest.approx(0.00029072881036798, rel=1e-6)
    assert v["tolerance"] == run_placebo.SELF_CHECK_TOLERANCE
    assert v["reference_gap"] == 0.07374205408489719


def test_a_reference_without_the_model_refuses_rather_than_passing(tmp_path):
    """Silence is the failure mode that matters: a reference artifact missing
    the model would otherwise let the gate report success having compared
    nothing."""
    p = tmp_path / "probes.json"
    p.write_text(json.dumps({"models": {"hubert_ecg": {"gap": 0.1}}}))
    with pytest.raises(SystemExit, match="has nothing to check against"):
        run_placebo.assert_self_check({"gap": 0.0737}, p, "ecg_fm")


def test_the_diagnostic_script_actually_enforces_the_gate():
    """A flag nobody passes is a gate nobody has."""
    sh = (pathlib.Path(__file__).resolve().parent.parent
          / "scripts" / "slurm" / "placebo_diag.sh").read_text()
    body = [l for l in sh.splitlines() if not l.strip().startswith("#")]
    joined = " ".join(body).replace("\\ ", " ")
    assert "--self-check-against" in joined, (
        "placebo_diag.sh runs the self-check without asserting it, which is "
        "the state this gate was written to replace")
    # The retracted phrase itself is policed by tests/test_retracted_claims.py,
    # which owns retracted claims and has the exemption mechanism for the
    # passages that quote one in order to withdraw it. Asserting it here too
    # would be a second guard that cannot be exempted.
