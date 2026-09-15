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


# --------------------------------------------------------------------------
# The corrected arm, and the SPH extension.
#
# The corrected arm exists because the paper's claim is placebo-corrected and
# therefore comparator-free, while every arm above carries whichever comparator
# produced it. Two things have to hold for that arm to mean anything, and both
# are failure modes rather than theorems about the code: the subtraction has to
# be between arms that shared a comparator, and the result has to actually be
# independent of which comparator that was.
# --------------------------------------------------------------------------

def _probes(path, comparator, in_corpus, held_out):
    path.write_text(json.dumps({
        "comparator": comparator,
        "models": {"ecg_fm": {"in_corpus": in_corpus, "held_out": held_out}}}))
    return path


def _placebo(path, comparator, in_corpus, held_out):
    path.write_text(json.dumps({
        "placebo": {"in_corpus": in_corpus, "held_out": held_out,
                    "provenance": dict(comparator, fm_tag="ecg_fm_randinit",
                                       baseline_tag="ecg_fm")}}))
    return path


WEAK = {"arch": "small", "recipe": "original", "epochs": 30, "batch_size": 32}
STRONG = {"arch": "xresnet1d101", "recipe": "strong", "epochs": 30,
          "batch_size": 128}


def test_the_corrected_arm_is_comparator_free(tmp_path):
    """The algebraic identity, at the level this script works in.

    advantage = probe - comparator, and a real arm and its placebo are scored
    against the SAME comparator by construction. So real minus placebo is
    probe_fm minus probe_randinit and the comparator is gone. Building the same
    probe arms against two different comparators must therefore produce the
    same corrected arm exactly -- not approximately.

    This is the test I did not have when I wrote into the paper that the
    stability of this quantity across comparators was an empirical robustness
    result. It is not a result. It is arithmetic, and it is worth a test so
    that nobody -- me included -- reports it as evidence again.
    """
    probe_fm = {"chapman": 0.50, "ningbo": 0.80}
    probe_rand = {"chapman": 0.30, "ningbo": 0.75}
    out_fm, out_rand = {"code15": 0.40}, {"code15": 0.36}

    corrected = []
    for name, comp, c in (("weak", WEAK, 0.11), ("strong", STRONG, 0.42)):
        # A comparator is a per-dataset constant subtracted from both arms.
        real = _probes(tmp_path / f"probes_{name}.json", comp,
                       {k: v - c for k, v in probe_fm.items()},
                       {k: v - c for k, v in out_fm.items()})
        plac = _placebo(tmp_path / f"placebo_{name}.json", comp,
                        {k: v - c for k, v in probe_rand.items()},
                        {k: v - c for k, v in out_rand.items()})
        corrected.append(ms.corrected_arm(real, plac, "ecg_fm"))

    assert corrected[0].keys() == corrected[1].keys()
    for ds in corrected[0]:
        assert corrected[0][ds] == pytest.approx(corrected[1][ds], abs=1e-12)
    assert corrected[0]["chapman"] == pytest.approx(0.20)
    assert corrected[0]["code15"] == pytest.approx(0.04)


def test_differencing_two_different_comparators_is_refused(tmp_path):
    """Subtracting a strong-comparator placebo from a weak-comparator real arm
    does not cancel a comparator; it subtracts one comparator from another and
    leaves the difference inside the number."""
    arms = {"in_corpus": {"chapman": 0.02}, "held_out": {"code15": 0.01}}
    real = _probes(tmp_path / "r.json", WEAK, arms["in_corpus"], arms["held_out"])
    plac = _placebo(tmp_path / "p.json", STRONG, arms["in_corpus"], arms["held_out"])
    with pytest.raises(ValueError, match="does not cancel the comparator"):
        ms.corrected_arm(real, plac, "ecg_fm")


def test_an_arm_with_no_recorded_comparator_cannot_be_paired(tmp_path):
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"models": {"ecg_fm": {
        "in_corpus": {"chapman": 0.02}, "held_out": {"code15": 0.01}}}}))
    plac = _placebo(tmp_path / "p.json", WEAK, {"chapman": 0.02}, {"code15": 0.01})
    with pytest.raises(KeyError, match="records no comparator"):
        ms.corrected_arm(bare, plac, "ecg_fm")


def test_the_replication_shape_is_read_and_still_partition_checked(tmp_path):
    """SPH's artifact spells its held-out arm ``posthoc_held_out``, recording
    that the corpus was chosen after the primary result was seen. The name
    differs; the authority over which side it sits on does not."""
    good = tmp_path / "replication.json"
    good.write_text(json.dumps({"replication": {
        "in_corpus": {"chapman": 0.02, "ningbo": 0.39},
        "posthoc_held_out": {"sph": 0.021}}}))
    assert ms.advantages(good, "ecg_fm") == {
        "chapman": 0.02, "ningbo": 0.39, "sph": 0.021}

    # sph is PRETRAINED for hubert_ecg -- the same file read under that model
    # would put an in-corpus dataset in the held-out arm.
    with pytest.raises(ValueError, match="different partition"):
        ms.advantages(good, "hubert_ecg")


def test_identity_sources_merge_but_conflicts_are_refused(tmp_path):
    """SPH's pairs live in the replication artifact because E3 ran before SPH
    was extractable. Merging is fine; two values for one pair is not, because
    it would mean two PCA fits being treated as one distance scale."""
    base = _identity(tmp_path)
    extra = tmp_path / "replication.json"
    extra.write_text(json.dumps({"replication": {}, "identity": [
        {"model": "ecg_fm", "pair": "chapman|sph", "pipeline": "pca50",
         "identity_auroc": 0.98}]}))
    merged = ms.identity_distances([base, extra], "ecg_fm")
    assert merged[frozenset(("chapman", "sph"))] == 0.98
    assert merged[frozenset(("chapman", "ningbo"))] == 0.56

    clash = tmp_path / "clash.json"
    clash.write_text(json.dumps({"identity": [
        {"model": "ecg_fm", "pair": "chapman|ningbo", "pipeline": "pca50",
         "identity_auroc": 0.77}]}))
    with pytest.raises(ValueError, match="cannot share one distance axis"):
        ms.identity_distances([base, clash], "ecg_fm")


def test_the_sph_finding_is_what_the_committed_artifact_says():
    """SPH, on the comparator-free arm, is NOT explained by distance.

    Two things are pinned, and they point in different directions on purpose.

    Against a distance explanation: the rank correlation between separability
    and advantage difference is negative; ptbxl|sph is the most separable pair
    in the table and carries a middling difference; ningbo|ptbxl is near-
    perfectly separable and carries the smallest difference of all twenty-one.

    For SPH being unusual: the two largest differences in the table are both
    cross-arm, which is not what CODE-15% does, where no cross-arm pair reaches
    the top six. That is descriptive -- twenty-one non-independent pairs, no
    p-value, and the pre-registration says so.
    """
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "results" / "e11" / "matched_shift_sph.json")
    if not path.exists():
        pytest.skip("results/e11/matched_shift_sph.json not generated")
    doc = json.loads(path.read_text())

    # The two corrected arms are built from different comparators and must
    # agree to floating point, which is the identity re-checked on real data.
    for v in doc["corrected_arm_residual"].values():
        assert v["max_abs_per_dataset"] < 1e-12

    name = next(k for k in doc["arms"] if k.startswith("corrected("))
    r = doc["arms"][name]
    assert r["n_pairs"] == 21
    assert r["spearman_distance_vs_advantage_diff"] < 0
    by_pair = {p["pair"]: p for p in r["pairs"]}
    assert by_pair["ptbxl|sph"]["identity_auroc"] > 0.999
    assert by_pair["ningbo|ptbxl"]["abs_advantage_diff"] == min(
        p["abs_advantage_diff"] for p in r["pairs"])
    assert all(p["cross_arm"] for p in r["pairs"][:2])
    assert r["cross_arm"]["median_abs_advantage_diff"] > \
        r["within_arm_matched"]["median_abs_advantage_diff"]


def test_code15_and_sph_disagree_on_the_corrected_arm():
    """The contrast that makes the SPH number worth reporting at all.

    On CODE-15% the cross-arm pairs are LESS different than the within-arm
    pairs matched to them; on SPH they are more, and they hold the top two
    ranks. Same model, same analysis, same comparator-free quantity.
    """
    root = pathlib.Path(__file__).resolve().parent.parent / "results" / "e11"
    a, b = root / "matched_shift.json", root / "matched_shift_sph.json"
    if not (a.exists() and b.exists()):
        pytest.skip("E11 artifacts not generated in this tree")

    def corrected(path):
        doc = json.loads(path.read_text())
        return doc["arms"][next(k for k in doc["arms"]
                                if k.startswith("corrected("))]

    code15, sph = corrected(a), corrected(b)
    assert (code15["cross_arm"]["median_abs_advantage_diff"]
            < code15["within_arm_matched"]["median_abs_advantage_diff"])
    assert (sph["cross_arm"]["median_abs_advantage_diff"]
            > sph["within_arm_matched"]["median_abs_advantage_diff"])
    assert not any(p["cross_arm"] for p in code15["pairs"][:6])

    # The exact figures the paper's SPH section quotes, so the prose cannot
    # drift away from the artifact it is quoting.
    for arm, cross, within in ((code15, 0.0180, 0.0348), (sph, 0.0299, 0.0238)):
        assert abs(arm["cross_arm"]["median_abs_advantage_diff"] - cross) < 5e-5
        assert abs(arm["within_arm_matched"]["median_abs_advantage_diff"]
                   - within) < 5e-5
    assert abs(sph["spearman_distance_vs_advantage_diff"] - (-0.20)) < 5e-3
    by_pair = {p["pair"]: p for p in sph["pairs"]}
    for pair, identity, diff in (("ptbxl|sph", 0.9998, 0.0213),
                                 ("ningbo|ptbxl", 0.9996, 0.0026),
                                 ("chapman|ningbo", 0.5627, 0.0199),
                                 ("cpsc_extra|sph", 0.8762, 0.0698),
                                 ("georgia|sph", 0.9710, 0.0623)):
        assert abs(by_pair[pair]["identity_auroc"] - identity) < 5e-5, pair
        assert abs(by_pair[pair]["abs_advantage_diff"] - diff) < 5e-5, pair
    # The least separable pair in the study sits mid-table, not at the bottom.
    ranks = [i for i, p in enumerate(sph["pairs"])
             if p["pair"] == "chapman|ningbo"]
    assert 5 <= ranks[0] <= 15, (
        f"chapman|ningbo is at rank {ranks[0] + 1} of {sph['n_pairs']}; the "
        f"paper calls it mid-table")
