"""The E1 contamination map, as data.

Every cell is sourced from the model's own paper (or, where the paper's primary
source is unreachable to automated fetch, from an equally primary source such as
the authors' own repository). A cell we could not verify is UNSTATED and is
reported as such -- it is never silently treated as NEITHER.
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
    "ecg_fm": {
        "ptbxl": P, "cpsc": P, "cpsc_extra": P, "chapman": P, "ningbo": P,
        "georgia": P, "mimic_iv_ecg": B, "code15": N,
    },

    # HuBERT-ECG (Controller Ruling R10): every cell in this row is UNSTATED,
    # DELIBERATELY -- this is a documented finding, not an unfinished TODO.
    #
    # Why: HuBERT-ECG's SSL pretraining composition is not verifiable from any
    # accessible primary source.
    #   - The medRxiv preprint is Cloudflare-blocked (403 to every automated
    #     fetch); it cannot be consulted.
    #   - The authors' GitHub (Edoar-do/HuBERT-ECG, master branch) is an equally
    #     primary source and IS reachable. Its reproducibility/ directory lists
    #     per-dataset folders (chapman, cpsc, cpscExtra, georgia, hefei, ningbo,
    #     ptb, ptbxl, samitrop, sph) -- but that folder's own README states these
    #     are TRAIN/VAL/TEST splits used for FINE-TUNING, not the SSL pretraining
    #     corpus. Our probes run against the frozen SSL-pretrained checkpoint, so
    #     only the pretraining corpus can contaminate them -- fine-tuning splits
    #     are the wrong artifact to cite here, however tempting it is to reuse
    #     the names.
    #   - That same README names "the Ribeiro dataset" -- i.e. Ribeiro et al.,
    #     the CODE / CODE-15% dataset, our held-out set -- as "a significant
    #     part of Cardio-Learning", withheld under a data-use agreement. That
    #     alone rules out treating code15 as NEITHER for this model: it is
    #     plausibly IN the pretraining corpus, not out of it.
    #   - The abstract's 9.1M-ECG, four-country headline count gives no dataset
    #     list. The named public sets sum to roughly 200k -- nowhere near 9.1M --
    #     so the bulk of the corpus is simply unattributed. CODE alone is
    #     ~2.3M, which is consistent with (but does not confirm) it being a
    #     large fraction of the unattributed remainder.
    #
    # Net effect: code15 stays UNSTATED here, NOT NEITHER. Do not "fix" this by
    # setting it to NEITHER -- that would silently assert non-contamination we
    # cannot support, which is exactly the failure mode this map exists to
    # prevent. See test_corpora.py for the tests that pin this row and the E2
    # eligibility consequence.
    "hubert_ecg": {
        "ptbxl": U, "cpsc": U, "cpsc_extra": U, "chapman": U, "ningbo": U,
        "georgia": U, "mimic_iv_ecg": U, "code15": U,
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
