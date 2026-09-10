"""E11: the matched-shift control, and the two ways it could lie.

The analysis is cheap and reads artifacts nothing else validates, which is
exactly the shape of thing that produces a confident wrong answer. Two failure
modes are specific enough to test:

  1. An artifact written under a DIFFERENT partition. ``in_corpus`` and
     ``held_out`` are keys in the file, not properties of the data, so a
     placebo written when a dataset sat on the other side would be read here as
     though it agreed with today's map and would silently relabel pairs
     cross-arm or within-arm.
  2. A run that reads nothing. Every arm path missing is indistinguishable from
     an analysis that found nothing, and would write an artifact that looks
     completed.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
ms = importlib.import_module("run_matched_shift")


IDENTITY_ROWS = [
    {"model": "ecg_fm", "pair": "chapman|ningbo", "pipeline": "pca50",
     "identity_auroc": 0.56},
    {"model": "ecg_fm", "pair": "chapman|code15", "pipeline": "pca50",
     "identity_auroc": 0.98},
    {"model": "ecg_fm", "pair": "ningbo|code15", "pipeline": "pca50",
     "identity_auroc": 0.98},
    # A row for another model, which must not leak into ecg_fm's distances.
    {"model": "hubert_ecg", "pair": "chapman|ningbo", "pipeline": "pca50",
     "identity_auroc": 0.11},
    # A diagnosis row, which carries no "pair" at all.
    {"model": "ecg_fm", "dataset": "chapman", "pipeline": "pca50",
     "diagnosis_auroc": 0.97},
]


def _identity(tmp_path) -> pathlib.Path:
    p = tmp_path / "identity.json"
    p.write_text(json.dumps(IDENTITY_ROWS))
    return p


def test_distances_are_per_model_and_ignore_diagnosis_rows(tmp_path):
    d = ms.identity_distances(_identity(tmp_path), "ecg_fm")
    assert d[frozenset(("chapman", "ningbo"))] == 0.56
    assert len(d) == 3, "the hubert_ecg row and the diagnosis row must not enter"


def test_an_unknown_model_raises_rather_than_returning_nothing(tmp_path):
    with pytest.raises(KeyError, match="no pairwise identity rows"):
        ms.identity_distances(_identity(tmp_path), "st_mem")


def test_an_artifact_from_a_different_partition_is_refused(tmp_path):
    """code15 is held out for ecg_fm. A file claiming it in-corpus is a file
    written under another map, and reading it here would silently move pairs
    between the cross-arm and within-arm groups this whole analysis compares."""
    bad = tmp_path / "probes.json"
    bad.write_text(json.dumps({"models": {"ecg_fm": {
        "in_corpus": {"chapman": 0.02, "code15": 0.01},
        "held_out": {"ningbo": 0.39}}}}))
    with pytest.raises(ValueError, match="different partition"):
        ms.advantages(bad, "ecg_fm")


def test_a_wellformed_artifact_reads_both_shapes(tmp_path):
    probes = tmp_path / "probes.json"
    probes.write_text(json.dumps({"models": {"ecg_fm": {
        "in_corpus": {"chapman": 0.02, "ningbo": 0.39},
        "held_out": {"code15": 0.016}}}}))
    placebo = tmp_path / "placebo.json"
    placebo.write_text(json.dumps({"placebo": {
        "in_corpus": {"chapman": 0.02, "ningbo": 0.39},
        "held_out": {"code15": 0.016}}}))
    assert ms.advantages(probes, "ecg_fm") == ms.advantages(placebo, "ecg_fm")


def test_pairs_are_labelled_cross_arm_by_the_map_not_the_file(tmp_path):
    dist = ms.identity_distances(_identity(tmp_path), "ecg_fm")
    adv = {"chapman": 0.02, "ningbo": 0.39, "code15": 0.016}
    r = ms.analyse("ecg_fm", dist, adv)
    by_pair = {p["pair"]: p for p in r["pairs"]}
    assert by_pair["chapman|ningbo"]["cross_arm"] is False
    assert by_pair["chapman|code15"]["cross_arm"] is True
    # Pair names in the output are canonicalised to alphabetical order, so
    # identity.json's "ningbo|code15" is reported as "code15|ningbo". The
    # lookup itself is by frozenset and is unaffected by either ordering.
    assert by_pair["code15|ningbo"]["cross_arm"] is True


def test_the_matched_window_is_the_cross_arm_range(tmp_path):
    """Matching on the cross-arm RANGE rather than its median is what keeps
    every cross-arm pair in the comparison. A within-arm pair outside that
    range is not matched and must be excluded."""
    rows = IDENTITY_ROWS + [
        {"model": "ecg_fm", "pair": "chapman|georgia", "pipeline": "pca50",
         "identity_auroc": 0.60},   # inside  [0.98, 0.98]? no -- excluded
        {"model": "ecg_fm", "pair": "ningbo|georgia", "pipeline": "pca50",
         "identity_auroc": 0.98},   # exactly at the boundary -- included
        {"model": "ecg_fm", "pair": "code15|georgia", "pipeline": "pca50",
         "identity_auroc": 0.98},
    ]
    p = tmp_path / "id.json"
    p.write_text(json.dumps(rows))
    dist = ms.identity_distances(p, "ecg_fm")
    adv = {"chapman": 0.02, "ningbo": 0.39, "georgia": 0.04, "code15": 0.016}
    r = ms.analyse("ecg_fm", dist, adv)
    assert r["matched_distance_range"] == [0.98, 0.98]
    matched = {p["pair"] for p in r["pairs"]
               if not p["cross_arm"] and 0.98 <= p["identity_auroc"] <= 0.98}
    assert matched == {"georgia|ningbo"}
    assert r["within_arm_matched"]["n"] == 1


def test_the_reported_finding_is_what_the_committed_artifact_says():
    """The claim the paper makes off this analysis, pinned to the artifact.

    Every one of the six largest advantage differences under the weak
    comparator is a pair containing Ningbo, five of them WITHIN the in-corpus
    arm; and the two extremes of distance point the wrong way for a distance
    explanation -- chapman|ningbo is the least separable pair in the study and
    has the fourth-largest advantage difference, while chapman|ptbxl is among
    the most separable and has the smallest of all twenty-one.
    """
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "results" / "e11" / "matched_shift.json")
    if not path.exists():
        pytest.skip("results/e11/matched_shift.json not generated in this tree")
    r = json.loads(path.read_text())["arms"]["e2/probes.json"]
    assert r["n_pairs"] == 21
    assert r["spearman_distance_vs_advantage_diff"] < 0, (
        "the paper says distance does not predict advantage difference; a "
        "positive rank correlation would contradict that")
    top6 = r["pairs"][:6]
    assert all("ningbo" in p["pair"] for p in top6)
    assert sum(1 for p in top6 if not p["cross_arm"]) == 5
    assert r["largest_advantage_difference"]["cross_arm"] is False
    by_pair = {p["pair"]: p for p in r["pairs"]}
    assert by_pair["chapman|ningbo"]["identity_auroc"] < 0.60
    assert by_pair["chapman|ningbo"]["abs_advantage_diff"] > 0.30
    assert by_pair["chapman|ptbxl"]["identity_auroc"] > 0.99
    assert by_pair["chapman|ptbxl"]["abs_advantage_diff"] == min(
        p["abs_advantage_diff"] for p in r["pairs"])
