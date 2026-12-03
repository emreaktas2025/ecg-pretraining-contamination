"""The E1 contamination map, as data.

Every cell is sourced from the model's own paper. Where the paper's primary
source is unreachable to automated fetch it must be retrieved by hand before a
cell may be called UNSTATED: that label is a claim about the AUTHORS' reporting,
and using it for our own retrieval failure would be a false accusation in a
paper whose subject is disclosure practice. The hubert_ecg row below is exactly
that mistake, caught and corrected. A cell we genuinely could not verify is
UNSTATED and is reported as such -- it is never silently treated as NEITHER.
"""
from enum import Enum


class Overlap(str, Enum):
    PRETRAINED = "pretrained"
    EVALUATED = "evaluated"
    BOTH = "both"
    NEITHER = "neither"
    UNSTATED = "unstated"


P, E, B, N, U = (Overlap.PRETRAINED, Overlap.EVALUATED,
                 Overlap.BOTH, Overlap.NEITHER, Overlap.UNSTATED)

CORPORA: dict[str, dict[str, Overlap]] = {
    # ECG-FM: "pretrained on PhysioNet 2021 v1.0.3 + MIMIC-IV-ECG v1.0",
    # PhysioNet 2021 v1.0.3 = CPSC, CPSC-Extra, PTB-XL, Georgia, Ningbo, Chapman.
    # This corpus is fully documented in the ECG-FM paper; every cell is stated.
    #
    # sph = NEITHER, and this is the STRONGEST absence claim in this map --
    # every other N cell is verified at DATASET-NAME scope, this one at RECORD
    # scope. The authors' own pretraining split manifests, shipped in
    # bowang-lab/ecg-fm at commit 9f926f19 (splits/meta_split_physionet.csv,
    # 86,029 records under challenge-2021/1.0.3's six retained sources;
    # splits/meta_split_mimic_iv_ecg.csv, 787,677 MIMIC-IV-ECG records),
    # enumerate every record behind mimic_iv_ecg_physionet_pretrained.pt --
    # the exact checkpoint models/registry.py loads -- and contain no SPH
    # record. Overlap is also temporally impossible: SPH was acquired
    # 2019-08..2020-08 (Liu et al., Sci Data 9:272, 2022), after the Challenge
    # sources were frozen.
    #
    # POST-HOC. SPH was selected AFTER the pre-registered primary estimand was
    # observed. It is absent from run_probes.py's and run_controls.py's pinned
    # DATASETS lists and enters only scripts/run_sph_replication.py. Being in
    # this map means the cell is SOURCED, not that it is in the estimand.
    "ecg_fm": {
        "ptbxl": P, "cpsc": P, "cpsc_extra": P, "chapman": P, "ningbo": P,
        "georgia": P, "mimic_iv_ecg": B, "code15": N, "sph": N,
    },

    # HuBERT-ECG. This row was UNSTATED under Controller Ruling R10 and is now
    # PRETRAINED throughout. The correction, not the original call, is the
    # finding.
    #
    # R10 rested on the medRxiv preprint being unreachable: it 403s to every
    # automated fetch, so the corpus was reconstructed from the authors' GitHub
    # instead. That reconstruction was CORRECT to refuse the repository's
    # reproducibility/ listing, which is fine-tuning splits and not the SSL
    # corpus. What it could not do was read the pretraining section, and
    # section 3 of the original plan said to pull the PDF manually for exactly that reason.
    # That step was skipped. Retrieved manually (v3, posted 2025-07-31), the
    # paper states the corpus outright, in "Methods -- Data and Preprocessing":
    #
    #   "HuBERT-ECG self-supervised pre-training leverages both public and
    #    access-on-demand 12-lead ECG datasets. These include the labelled and
    #    unlabelled partitions from Ribeiro (except the predefined, publicly
    #    available test-set), CPSC and CPSC-Extra, PTB and PTB-XL, the publicly
    #    available partition from Georgia, Chapman-Shaoxing and Ningbo First
    #    Hospital, the partition from the Tianchi Arrhythmia Competition,
    #    Shandong Provincial Hospital, and MIMIC-IV ECG."
    #
    # So the corpus was never undisclosed. "Unstated" recorded OUR retrieval
    # failure, and reporting it as non-disclosure would have been a false
    # accusation against these authors in a paper about disclosure practice.
    #
    # code15 is the consequential cell, and it is PRETRAINED:
    #   - "Ribeiro" is the CODE database (the paper's own Fig./results call it
    #     "a large-scale dataset (2.3 million ECGs, 6 conditions)").
    #   - CODE-15% is a stratified sample of 15% of CODE's PATIENTS (345,779
    #     exams / 233,770 patients).
    #   - The one CODE partition HuBERT-ECG excludes is "the predefined,
    #     publicly available test-set" -- CODE-test, 827 exams from different
    #     patients. CODE-15% is not that set.
    #   Therefore CODE-15%'s patients sit inside the CODE pool this model
    #   pretrained on. Our held-out dataset is in-corpus for this model.
    #
    # mimic_iv_ecg is PRETRAINED, not BOTH: the same section excludes MIMIC-IV
    # (and Ribeiro's unlabelled partition) from the fine-tuning phase.
    #
    # E2 eligibility is unchanged -- still False -- but for a stronger reason.
    # It was excluded for an unverifiable corpus; it is now excluded because it
    # has NO held-out dataset at all. Every dataset in this study is in its
    # pretraining corpus. is_e2_eligible needs no special case: the row simply
    # contains no NEITHER cell.
    #
    # Worth noting for the paper: the authors do not hide the overlap, they
    # defend it, arguing that SSL pre-training exposes no clinical labels and so
    # leaks nothing. That is a position to engage with, not a concealment.
    "hubert_ecg": {
    # sph = PRETRAINED. The Methods quote above lists "Shandong Provincial
    # Hospital" among the datasets self-supervised pre-training leverages, in
    # the same sentence and on the same footing as CPSC and Ningbo. It is a
    # stated pretraining source, so it is P.
    #
    # THIS DIFFERS FROM /scratch/maktas2/ml4h-sph-replication, which records
    # sph as UNSTATED for this model, and the difference is not a judgement
    # call -- that tree predates 6da04ca. Its whole hubert_ecg row is UNSTATED,
    # which is the RETRACTED state: the one that produced the false 0.5
    # non-disclosure rate before the preprint was retrieved by hand. Once the
    # corpus is read, every cell in this row including sph resolves, and its
    # extra signal (an `sph` FINE-TUNING split folder in the authors'
    # reproducibility/ listing) is consistent with P rather than evidence
    # against it -- fine-tuning on a dataset does not un-pretrain on it.
    #
    # Consequence, unchanged: this model still has no NEITHER cell anywhere,
    # so it still has no held-out arm and is still not E2-eligible. Adding SPH
    # does not rescue it.
        "ptbxl": P, "cpsc": P, "cpsc_extra": P, "chapman": P, "ningbo": P,
        "georgia": P, "mimic_iv_ecg": P, "code15": P, "sph": P,
    },

    # ST-MEM (ICLR 2024, arXiv 2402.09450). Pretraining corpus stated
    # exhaustively and it is three datasets: "we leverage the combined power of
    # all three datasets. These datasets consist of Chapman, Ningbo, and
    # CODE-15" / "This pre-training dataset comprises a total of 188,480 ECGs"
    # (Chapman 10,646 + Ningbo 34,905 + CODE-15 143,328, less 399 dropped).
    #
    # CODE-15 is 143,328 of those 188,480 -- 76% of the corpus -- and CODE-15%
    # is our held-out set. This is the second surveyed model to have pretrained
    # on it, after hubert_ecg.
    #
    # PTB-XL and CPSC2018 are downstream EVALUATION only, which is exactly the
    # in-corpus/held-out asymmetry this paper is about, in the other direction:
    # for ST-MEM those two benchmarks are genuinely external.
    # Its third eval set, PhysioNet2017, is single-lead and not a column here.
    "st_mem": {
        "ptbxl": E, "cpsc": E, "cpsc_extra": N, "chapman": P, "ningbo": P,
        "georgia": N, "mimic_iv_ecg": N, "code15": P, "sph": N,
    },

    # MERL (ICML 2024). Pretrained on MIMIC-IV-ECG waveform+report pairs and
    # nothing else, so no public benchmark in this table is in its pretraining
    # corpus. Evaluated on PTB-XL, CPSC2018 and CSN (Chapman-Shaoxing-Ningbo),
    # per the authors' repository; mimic_iv_ecg is therefore BOTH.
    #
    # CAVEAT on the N cells: the paper reports "the first benchmark across six
    # public ECG datasets" and the repository names four. We could not identify
    # the remaining two from a primary source, so georgia/cpsc_extra/code15 are
    # NEITHER on the strength of the PRETRAINING corpus being exhaustively
    # stated as MIMIC-IV-ECG -- which is the axis this map is about -- and NOT
    # on a verified claim that they are unevaluated.
    "merl": {
        "ptbxl": E, "cpsc": E, "cpsc_extra": N, "chapman": E, "ningbo": E,
        "georgia": N, "mimic_iv_ecg": B, "code15": N, "sph": N,
    },

    # ECGFounder (arXiv 2410.04133). The clean counter-example, and the reason
    # this table is not simply "everyone trains on everything": pretrained on
    # the Harvard-Emory ECG Database, 10,771,552 clinical 12-lead ECGs from a
    # single institution pair, which was private at the time of that preprint
    # (slated for release via bdsp.io). No public benchmark in this table is in
    # its pretraining corpus, so every column here is NEITHER except MIMIC-IV,
    # on which it is fine-tuned and evaluated for its downstream tasks.
    #
    # A private pretraining corpus is not a virtue in itself -- it trades
    # benchmark contamination for unverifiability, since no reader can audit
    # what HEEDB contains. It is contamination-free with respect to THIS table,
    # which is a narrower claim than being contamination-free.
    "ecgfounder": {
        "ptbxl": N, "cpsc": N, "cpsc_extra": N, "chapman": N, "ningbo": N,
        "georgia": N, "mimic_iv_ecg": E, "code15": N, "sph": N,
    },
}

_IN_CORPUS = {Overlap.PRETRAINED, Overlap.BOTH}


IN_CORPUS = "in_corpus"
HELD_OUT = "held_out"


def is_in_corpus(model: str, dataset: str) -> bool:
    """True iff the cell is PRETRAINED or BOTH.

    NOTE: ``not is_in_corpus(...)`` is NOT "held out" -- it is also True for
    UNSTATED and EVALUATED. Use ``partition_side`` for the E2 partition; this
    predicate is for descriptive lookups only.
    """
    return CORPORA[model][dataset] in _IN_CORPUS


def partition_side(model: str, dataset: str) -> str:
    """Which arm of the primary estimand this (model, dataset) cell belongs to.

    Returns ``"in_corpus"`` for PRETRAINED/BOTH and ``"held_out"`` for NEITHER.
    Raises for anything else.

    This exists because ``not is_in_corpus(...)`` silently sweeps UNSTATED into
    the held-out arm, inverting this project's own central rule: "we could not
    verify" must never be treated as "not in corpus" (see the hubert_ecg row's
    comment and spec section 5, E1 -- "'Unstated' is a finding, not a gap").
    An UNSTATED dataset in the held-out arm would let an unverified
    non-contamination claim set the paper's headline number.

    EVALUATED is refused for the same reason: it records that a model was
    benchmarked on a dataset, and says nothing either way about that dataset
    being in the pretraining corpus.
    """
    overlap = CORPORA[model][dataset]
    if overlap in _IN_CORPUS:
        return IN_CORPUS
    if overlap is Overlap.NEITHER:
        return HELD_OUT
    raise ValueError(
        f"cannot partition {model!r}/{dataset!r}: the E1 map records it as "
        f"{overlap.value.upper()}, and only PRETRAINED/BOTH (in-corpus) or "
        "NEITHER (held-out) define a side of the estimand. "
        + ("An UNSTATED cell means we could not verify the corpus from a "
           "primary source -- treating that as held-out would assert a "
           "non-contamination we cannot support. "
           if overlap is Overlap.UNSTATED else "")
        + f"Either verify the cell and set it in ecgcontam.corpora, or drop "
          f"{dataset!r} from this model's dataset list."
    )


def held_out_datasets(model: str) -> list[str]:
    return [ds for ds, o in CORPORA[model].items() if o is Overlap.NEITHER]


def is_e2_eligible(model: str) -> bool:
    """A model is eligible for E2 iff it has >=1 in-corpus dataset AND >=1
    held-out (NEITHER) dataset. A row that is entirely UNSTATED (e.g.
    hubert_ecg under Controller Ruling R10) has no held-out set and is
    therefore not eligible -- this is the project's scope decision, encoded
    here so it cannot be silently forgotten downstream.
    """
    row = CORPORA[model]
    has_in_corpus = any(o in _IN_CORPUS for o in row.values())
    has_held_out = any(o is Overlap.NEITHER for o in row.values())
    return has_in_corpus and has_held_out


def unstated_rate() -> float:
    cells = [o for row in CORPORA.values() for o in row.values()]
    return sum(o is Overlap.UNSTATED for o in cells) / len(cells)
