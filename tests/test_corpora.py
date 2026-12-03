"""Protects: the contamination map: which model was pretrained on which dataset."""
import pytest

from ecgcontam.corpora import (
    CORPORA,
    Overlap,
    held_out_datasets,
    is_e2_eligible,
    is_in_corpus,
    unstated_rate,
)


def test_ecgfm_pretrained_on_every_challenge_source():
    # ECG-FM pretrains on PhysioNet 2021 v1.0.3, which IS these six datasets.
    for ds in ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia"]:
        assert is_in_corpus("ecg_fm", ds), ds


def test_code15_is_held_out_for_ecg_fm_and_in_corpus_for_hubert_ecg():
    """code15 is the held-out set for the ONE model the estimand is computed on,
    and is NOT held out in general.

    HuBERT-ECG's paper states it pretrains on the Ribeiro/CODE database except
    the predefined public test set; CODE-15% is a 15%-of-patients sample of CODE
    and is not that test set. So "held-out" is a property of a (model, dataset)
    pair here, never of the dataset alone, and any future model added to this
    map must be checked against code15 before the estimand is computed for it.
    """
    assert CORPORA["ecg_fm"]["code15"] is Overlap.NEITHER
    assert CORPORA["hubert_ecg"]["code15"] is Overlap.PRETRAINED


def test_held_out_is_nonempty_for_every_e2_eligible_model():
    """The E2 held-out guarantee only applies to models that are actually
    eligible for E2 -- i.e. models with at least one non-UNSTATED cell.

    hubert_ecg is excluded here by design, not worked around: its paper states
    it pretrained on every dataset in this study, code15 included, so it has no
    NEITHER cell and therefore no held-out arm.
    """
    for model, row in CORPORA.items():
        if not any(o is Overlap.NEITHER for o in row.values()):
            continue  # no held-out arm -- not E2-eligible
        assert held_out_datasets(model), f"{model} has no held-out set; E2 undefined"


def test_e2_eligibility_requires_both_in_corpus_and_held_out_data():
    """Encodes the project's E2 scope decision directly: a model is eligible
    for E2 iff it has at least one in-corpus dataset AND at least one
    held-out dataset. ecg_fm has both (documented corpus). hubert_ecg has
    neither (Controller Ruling R10: composition entirely UNSTATED) and must
    not be treated as E2-eligible anywhere downstream.
    """
    assert is_e2_eligible("ecg_fm")
    assert not is_e2_eligible("hubert_ecg")


def test_hubert_ecg_row_is_fully_pretrained_from_the_papers_own_methods():
    """Pins the corrected row, and guards against reverting to UNSTATED.

    The earlier reading marked every cell UNSTATED because medRxiv 403s to
    automated fetch. Retrieved by hand, the paper's "Methods -- Data and
    Preprocessing" lists the SSL corpus explicitly, and it contains every
    dataset in this study. UNSTATED is a claim about the authors' reporting;
    applying it to our own retrieval failure would have put a false
    non-disclosure charge into a paper about disclosure.
    """
    row = CORPORA["hubert_ecg"]
    assert set(row.values()) == {Overlap.PRETRAINED}
    assert not any(o is Overlap.UNSTATED for o in row.values())


def test_no_model_has_a_held_out_arm_it_did_not_earn():
    """Every NEITHER cell is a positive verification that the model's own paper
    excludes that dataset -- never the absence of evidence."""
    from ecgcontam.corpora import held_out_datasets
    # Two cells, each positively verified and at DIFFERENT strengths:
    #   code15  dataset-name scope -- absent from ECG-FM's stated corpus
    #   sph     RECORD scope -- absent from the authors' own split manifests
    #           (bowang-lab/ecg-fm @ 9f926f19), which enumerate every record
    #           behind the exact checkpoint we load
    # sph is POST-HOC and is excluded from the E2/E3/E4 drivers' pinned dataset
    # lists; being here means the cell is sourced, not that it is in the
    # pre-registered estimand.
    assert held_out_datasets("ecg_fm") == ["code15", "sph"]
    assert held_out_datasets("hubert_ecg") == []


def test_unstated_is_reported_not_assumed_absent():
    assert 0.0 <= unstated_rate() <= 1.0


def test_unknown_model_raises_rather_than_defaulting():
    with pytest.raises(KeyError):
        is_in_corpus("not_a_model", "ptbxl")


def test_partition_side_maps_pretrained_and_both_to_in_corpus():
    from ecgcontam.corpora import HELD_OUT, IN_CORPUS, partition_side
    assert partition_side("ecg_fm", "ptbxl") == IN_CORPUS      # PRETRAINED
    assert partition_side("ecg_fm", "mimic_iv_ecg") == IN_CORPUS   # BOTH
    assert partition_side("ecg_fm", "code15") == HELD_OUT      # NEITHER


def test_partition_side_refuses_unstated():
    """"We could not verify" is never "not in corpus". No model in the map is
    UNSTATED any more, so this uses a fixture row -- the guard must survive
    regardless of whether the current map happens to exercise it."""
    import ecgcontam.corpora as corpora_module
    from ecgcontam.corpora import partition_side
    corpora_module.CORPORA["_tmp_unstated"] = {"code15": Overlap.UNSTATED}
    try:
        with pytest.raises(ValueError, match="UNSTATED"):
            partition_side("_tmp_unstated", "code15")
    finally:
        del corpora_module.CORPORA["_tmp_unstated"]


def test_partition_side_refuses_evaluated_only():
    import ecgcontam.corpora as corpora_module
    from ecgcontam.corpora import Overlap, partition_side
    corpora_module.CORPORA["_tmp_eval_only"] = {"ptbxl": Overlap.EVALUATED}
    try:
        with pytest.raises(ValueError, match="EVALUATED"):
            partition_side("_tmp_eval_only", "ptbxl")
    finally:
        del corpora_module.CORPORA["_tmp_eval_only"]


def test_is_in_corpus_is_false_for_unstated_which_is_why_partition_side_exists():
    """Pins the trap: `not is_in_corpus(...)` is not `held out`."""
    import ecgcontam.corpora as corpora_module
    from ecgcontam.corpora import is_in_corpus
    corpora_module.CORPORA["_tmp_unstated"] = {"code15": Overlap.UNSTATED}
    try:
        assert not is_in_corpus("_tmp_unstated", "code15")   # UNSTATED, not NEITHER
    finally:
        del corpora_module.CORPORA["_tmp_unstated"]
