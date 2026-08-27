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


def test_code15_is_held_out_for_every_model():
    for model in CORPORA:
        assert not is_in_corpus(model, "code15"), model


def test_code15_is_never_pretrained_or_both_for_any_model():
    """code15 (CODE / CODE-15%) is the held-out set. It may legitimately be
    UNSTATED (Controller Ruling R10: hubert_ecg's Cardio-Learning corpus
    plausibly implicates the Ribeiro/CODE dataset, so we cannot assert it is
    NEITHER either) -- but it must never be marked as inside a model's
    pretraining corpus, since that is not supported by any source we have.
    """
    for model, row in CORPORA.items():
        assert row["code15"] not in (Overlap.PRETRAINED, Overlap.BOTH), model


def test_held_out_is_nonempty_for_every_e2_eligible_model():
    """The E2 held-out guarantee only applies to models that are actually
    eligible for E2 -- i.e. models with at least one non-UNSTATED cell.

    Under Controller Ruling R10, hubert_ecg's entire row is UNSTATED (its SSL
    pretraining composition is not verifiable from any accessible primary
    source), so it has no NEITHER cells and is excluded here by design, not
    worked around.
    """
    for model, row in CORPORA.items():
        if all(o is Overlap.UNSTATED for o in row.values()):
            continue  # no verified information at all -- not E2-eligible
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


def test_hubert_ecg_row_is_entirely_unstated_per_ruling_r10():
    """Pins the R10 finding: HuBERT-ECG's SSL pretraining composition could
    not be verified from any accessible primary source (medRxiv is
    Cloudflare-blocked; the authors' GitHub reproducibility/ splits document
    fine-tuning data, not the SSL pretraining corpus). Every cell -- including
    code15 -- stays UNSTATED. This is a deliberate, reported finding, not a
    placeholder to fill in later.
    """
    row = CORPORA["hubert_ecg"]
    assert set(row.values()) == {Overlap.UNSTATED}
    assert row["code15"] is Overlap.UNSTATED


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
    """"We could not verify" is never "not in corpus". Every hubert_ecg cell is
    UNSTATED by Controller Ruling R10, so this is a real row, not a fixture."""
    from ecgcontam.corpora import partition_side
    with pytest.raises(ValueError, match="UNSTATED"):
        partition_side("hubert_ecg", "code15")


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
    from ecgcontam.corpora import is_in_corpus
    assert not is_in_corpus("hubert_ecg", "code15")     # UNSTATED, not NEITHER
