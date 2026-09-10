"""E10: the fingerprint, and the two claims that rest on it.

The near-duplicate search is a null-result generator: it will almost certainly
report zero cross-dataset duplicates, and a zero is only worth as much as the
method's demonstrated sensitivity. So the tests here are mostly about whether
the fingerprint can SEE the things it claims to rule out.
"""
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


def test_a_record_is_its_own_nearest_neighbour_at_similarity_one():
    f = nd.fingerprint(_beats(5))
    s = f @ f.T
    assert np.allclose(np.diag(s), 1.0, atol=1e-5)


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


def test_a_constant_lead_does_not_poison_the_whole_fingerprint():
    """Some Challenge records carry a flat lead. Dividing by a zero standard
    deviation would make that lead NaN, and a NaN anywhere in a 768-dimensional
    fingerprint makes every similarity involving that record NaN -- which would
    silently remove the record from the search rather than reporting it."""
    x = _beats(3)
    x[1, 4, :] = 7.0
    f = nd.fingerprint(x)
    assert np.isfinite(f).all()
    assert np.isclose(np.linalg.norm(f[1]), 1.0, atol=1e-5)


def test_an_all_constant_record_is_zero_rather_than_nan():
    x = np.full((1, 12, 2500), 3.0, np.float32)
    f = nd.fingerprint(x)
    assert np.isfinite(f).all()
    assert np.allclose(f, 0.0)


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


def test_the_kept_hits_are_the_most_similar_ones_not_the_first_seen():
    """The first version collected hits in encounter order and capped the list,
    so chapman|ningbo reported a maximum of 1.0000005 while the stored sample
    topped out at 0.70 -- the artifact recorded that a duplicate existed and
    gave no way to find it."""
    a = nd.fingerprint(_beats(60, seed=31))
    other = _beats(60, seed=32)
    other[55] = _beats(60, seed=31)[58]        # duplicate placed LAST
    b = nd.fingerprint(other)
    r = nd.cross_pairs(a, b, {"duplicate": 0.99, "elevated": -1.0}, keep=5)
    assert len(r["top"]) == 5
    sims = [v for _, _, v in r["top"]]
    assert sims == sorted(sims, reverse=True)
    assert r["top"][0][:2] == (58, 55), (
        "the single most similar pair must survive truncation")


def test_cross_pairs_reports_the_maximum_even_when_nothing_clears_the_bar():
    """A null has to be reportable as more than a count of zero. The maximum
    similarity actually observed is what says whether the search came close."""
    a = nd.fingerprint(_beats(20, seed=7))
    b = nd.fingerprint(_beats(20, seed=8))
    r = nd.cross_pairs(a, b, {"duplicate": 0.999, "elevated": 0.999})
    assert r["counts"]["duplicate"] == 0
    assert 0.0 < r["max_similarity"] < 0.999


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


def test_calibration_reports_failure_when_the_positives_are_not_separable():
    """The case that actually occurred on real PTB-XL. Two recordings of one
    heart at different times are not phase-aligned, so a phase-sensitive
    fingerprint reads them as unrelated -- and the verdict must say so rather
    than handing back a threshold derived from noise."""
    x = _beats(40, seed=17)
    pid = np.repeat([f"p{i}" for i in range(20)], 2)   # pairing is arbitrary
    cal = nd.calibrate_on_ptbxl(nd.fingerprint(x), pid, np.random.default_rng(0),
                                n_null=5000)
    assert cal["same_patient_separable"] is False


def test_calibration_refuses_a_source_with_no_repeated_patient():
    f = nd.fingerprint(_beats(6, seed=13))
    pid = np.array([f"p{i}" for i in range(6)])
    with pytest.raises(ValueError, match="no PTB-XL patient has two records"):
        nd.calibrate_on_ptbxl(f, pid, np.random.default_rng(0), n_null=100)


def test_the_fingerprint_cache_is_written_where_it_is_read(tmp_path, monkeypatch):
    """np.save appends ".npy" to any path whose name does not already end in
    it, so a temporary file called "<ds>.npy.tmp" is written as
    "<ds>.npy.tmp.npy" and the atomic rename then fails on a path that never
    existed. That took out the first E10 submission (job 1880349) after the
    fingerprint pass had already run."""
    prepared = tmp_path / "prepared" / "ecg_fm" / "toy"
    prepared.mkdir(parents=True)
    with open(prepared / "signals.npy", "wb") as fh:
        np.save(fh, _beats(6, seed=21))
    monkeypatch.setattr(nd, "prepared_root", lambda: tmp_path / "prepared")

    cache = tmp_path / "fingerprints"
    cache.mkdir()
    out = nd.build_fingerprints("ecg_fm", "toy", cache)

    assert out.exists(), f"cache file missing; directory holds {list(cache.iterdir())}"
    assert not list(cache.glob("*.tmp*")), "a temporary file survived the write"
    f = np.load(out)
    assert f.shape == (6, 12 * nd.POOL)
    assert np.isfinite(f).all()

    # Second call must reuse the cache rather than re-reading the signals.
    (prepared / "signals.npy").unlink()
    assert nd.build_fingerprints("ecg_fm", "toy", cache) == out


def test_verification_separates_a_real_duplicate_from_a_degenerate_collision(
        tmp_path, monkeypatch):
    """A cosine of 1.0 is not yet a duplicate.

    The fingerprint zeroes any lead with zero variance, so a record whose leads
    are mostly flat contributes a mostly-zero vector and two such records can
    agree on the little that is left. Reporting that as record-level
    duplication between two PhysioNet sources -- in a paper about other
    people's data hygiene -- is the mistake this check exists to prevent.
    """
    a = _beats(3, seed=41)
    b = _beats(3, seed=42)
    b[0] = a[0]                      # a genuine duplicate

    # A degenerate pair: 11 flat leads each, and the one live lead shared.
    a[1][:] = 0.0
    b[1][:] = 0.0
    a[1, 3] = np.sin(np.linspace(0, 20, a.shape[-1]))
    b[1, 3] = 2.5 * np.sin(np.linspace(0, 20, b.shape[-1])) + 11.0

    for name, arr in (("dsa", a), ("dsb", b)):
        d = tmp_path / "prepared" / "ecg_fm" / name
        d.mkdir(parents=True)
        with open(d / "signals.npy", "wb") as fh:
            np.save(fh, arr)
    monkeypatch.setattr(nd, "prepared_root", lambda: tmp_path / "prepared")

    fa, fb = nd.fingerprint(a), nd.fingerprint(b)
    assert fa[1] @ fb[1] > 0.999, "the degenerate pair must LOOK like a duplicate"

    got = {v["a_index"]: v for v in nd.verify_duplicates(
        "ecg_fm", "dsa", "dsb", [(0, 0, 1.0), (1, 1, float(fa[1] @ fb[1]))])}
    assert got[0]["verdict"] == "duplicate"
    assert got[0]["prepared_identical"] is True
    assert got[1]["verdict"] == "degenerate-collision"
    assert got[1]["constant_leads_a"] == 11
    assert got[1]["max_abs_difference"] > 1.0


def test_verification_of_no_pairs_is_empty_not_an_error():
    assert nd.verify_duplicates("ecg_fm", "a", "b", []) == []


def test_every_duplicate_level_pair_is_collected_not_just_the_kept_top():
    """The count and the verified set have to be the same set.

    The first run reported "352 pairs at >= 0.99" for cpsc|cpsc_extra having
    re-checked 200 of them, because verification drew from the bounded top-K
    heap. A count that is larger than what was checked is a count nobody should
    put in a paper.
    """
    a = _beats(20, seed=61)
    other = _beats(20, seed=62)
    for k in range(12):                      # more duplicates than `keep`
        other[k] = a[k]
    b = nd.fingerprint(other)
    r = nd.cross_pairs(nd.fingerprint(a), b, LEVELS, keep=3)
    assert len(r["top"]) == 3, "the heap is still bounded"
    assert r["counts"]["duplicate"] == 12
    assert len(r["duplicates"]) == 12, (
        "the duplicate set must be exhaustive even when the top-K view is not")
    sims = [v for _, _, v in r["duplicates"]]
    assert sims == sorted(sims, reverse=True)


def test_an_implausible_number_of_duplicates_raises_instead_of_truncating(
        monkeypatch):
    monkeypatch.setattr(nd, "MAX_DUPLICATES", 5)
    a = _beats(12, seed=71)
    b = nd.fingerprint(a.copy())
    with pytest.raises(ValueError, match="willing to verify one by one"):
        nd.cross_pairs(nd.fingerprint(a), b, LEVELS)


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
