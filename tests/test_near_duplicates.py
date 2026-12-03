"""Protects: the near-duplicate search across datasets."""
from __future__ import annotations

import importlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
nd = importlib.import_module("run_near_duplicates")


def _beats(n_records, seed=0, leads=12, t=2500):
    """Synthetic 12-lead records with per-record shape, so two different
    records are genuinely different rather than noise around one template."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_records, leads, t), np.float32)
    grid = np.arange(t)
    for i in range(n_records):
        for l in range(leads):
            f = rng.uniform(0.5, 3.0)
            x[i, l] = (np.sin(2 * np.pi * f * grid / t * 8)
                       + 0.1 * rng.standard_normal(t))
    return x


def test_the_fingerprint_is_invariant_to_per_lead_gain_and_offset():
    """The point of z-scoring per lead. A source shipping millivolts against
    one shipping microvolts, or with a different baseline convention, must not
    look like a different tracing -- that is precisely the redistribution this
    search exists to catch."""
    x = _beats(4)
    rng = np.random.default_rng(1)
    gain = rng.uniform(0.2, 5.0, size=(4, 12, 1)).astype(np.float32)
    offset = rng.uniform(-50, 50, size=(4, 12, 1)).astype(np.float32)
    a = nd.fingerprint(x)
    b = nd.fingerprint(x * gain + offset)
    assert np.allclose(np.einsum("ij,ij->i", a, b), 1.0, atol=1e-4)


def test_different_records_are_not_near_one():
    f = nd.fingerprint(_beats(40, seed=3))
    s = f @ f.T
    off = s[~np.eye(len(s), dtype=bool)]
    assert off.max() < 0.99, (
        "distinct synthetic records reach near-1 similarity; the fingerprint "
        "cannot separate duplicates from non-duplicates")


LEVELS = {"duplicate": 0.99, "elevated": 0.7}


def test_cross_pairs_finds_a_planted_duplicate_and_reports_the_tail():
    a = nd.fingerprint(_beats(30, seed=5))
    other = _beats(30, seed=6)
    other[7] = _beats(30, seed=5)[3]          # a planted exact duplicate
    b = nd.fingerprint(other)
    r = nd.cross_pairs(a, b, LEVELS)
    assert (3, 7) in {(i, j) for i, j, _ in r["top"]}
    assert r["n_pairs"] == 30 * 30
    assert r["max_similarity"] > 0.999
    assert r["counts"]["duplicate"] == 1


def test_calibration_separates_same_patient_from_different_patient():
    """The threshold is only meaningful if the labelled positives it is
    calibrated against are actually separable. Two records per patient built as
    the same tracing plus noise stand in for the real PTB-XL case."""
    rng = np.random.default_rng(11)
    base = _beats(20, seed=12)
    x = np.repeat(base, 2, axis=0)
    x[1::2] += 0.05 * rng.standard_normal(x[1::2].shape).astype(np.float32)
    pid = np.repeat([f"p{i}" for i in range(20)], 2)
    cal = nd.calibrate_on_ptbxl(nd.fingerprint(x), pid, np.random.default_rng(0),
                                n_null=5000)
    assert cal["n_same_patient_pairs"] == 20
    assert cal["same_patient_separable"] is True


def test_the_reported_finding_is_what_the_committed_artifact_says():
    """The claim the paper makes off E10, pinned to the artifact.

    Two source pairs inside PhysioNet/CinC 2021 share byte-identical records;
    the held-out arm shares none with anything. Both halves matter and both are
    asserted, because the second is what licenses the paper's held-out claim at
    tracing scope rather than only at dataset-name scope.
    """
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "results" / "e10" / "near_duplicates.json")
    if not path.exists():
        pytest.skip("results/e10/near_duplicates.json not generated in this tree")
    d = json.loads(path.read_text())

    assert d["calibration"]["same_patient_separable"] is False, (
        "the paper reports that this fingerprint cannot see same-patient "
        "redistribution; if calibration now succeeds, that limitation is "
        "wrong and the claim must be widened, not left as it is")
    assert d["total_verified_duplicate"] == d["total_duplicate_pairs"], (
        "every pair counted at the duplicate level must also have been "
        "re-checked on the signals; a count larger than the verified set is "
        "not reportable")
    assert d["total_degenerate_collision"] == 0

    dup = {k: v["counts"]["duplicate"] for k, v in d["pairs"].items()
           if v["counts"]["duplicate"]}
    assert set(dup) == {"cpsc|cpsc_extra", "chapman|ningbo"}
    assert dup["cpsc|cpsc_extra"] == 352
    assert dup["chapman|ningbo"] == 71

    for key, v in d["pairs"].items():
        if "code15" not in key:
            continue
        assert v["counts"]["duplicate"] == 0, (
            f"{key} now contains a duplicate-level pair. The held-out arm "
            f"sharing a tracing with an in-corpus source would undercut the "
            f"estimand directly and cannot pass silently.")

    for key in ("cpsc|cpsc_extra", "chapman|ningbo"):
        ver = d["pairs"][key]["verified"]
        assert all(h["prepared_identical"] for h in ver)
        assert max(h["max_abs_difference"] for h in ver) == 0.0
