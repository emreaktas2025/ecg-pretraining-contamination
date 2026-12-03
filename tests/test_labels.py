"""Protects: the six diagnosis labels and their code mapping."""
from ecgcontam.labels import CLASSES, SNOMED_TO_CLASS, snomed_to_vector


def test_six_classes_in_fixed_order():
    assert CLASSES == ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]

def test_single_code_maps_to_one_hot():
    v = snomed_to_vector(["164889003"])          # atrial fibrillation
    assert v.shape == (6,)
    assert v[CLASSES.index("AF")] == 1.0
    assert v.sum() == 1.0

def test_multilabel_and_unknown_codes_ignored():
    v = snomed_to_vector(["164889003", "426177001", "999999999"])
    assert v[CLASSES.index("AF")] == 1.0
    assert v[CLASSES.index("SB")] == 1.0
    assert v.sum() == 2.0

def test_empty_is_all_negative_not_dropped():
    v = snomed_to_vector([])
    assert v.shape == (6,) and v.sum() == 0.0

def test_both_rbbb_codes_collapse_to_one_class():
    # Challenge 2021 merges RBBB with complete RBBB
    assert SNOMED_TO_CLASS["59118001"] == "RBBB"
    assert SNOMED_TO_CLASS["713427006"] == "RBBB"

import csv
import pathlib
import re


def test_codes_match_official_mapping():
    """The official Challenge file is the authority for every code we hard-code."""
    path = pathlib.Path("data/dx_mapping_scored.csv")
    official = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            official[row["SNOMEDCTCode"].strip()] = row["Dx"].strip()
    for code in SNOMED_TO_CLASS:
        assert code in official, f"{code} is not a scored Challenge code"


def test_equivalent_codes_are_both_mapped():
    """The Challenge merges some code pairs. If we map one, we must map the other.

    ``dx_mapping_scored.csv`` declares equivalences in its Notes column, e.g.
    "We score 733534002 and 164909002 as the same diagnosis". Mapping only one
    half of a pair silently labels the other half's records NEGATIVE, which is
    invisible in aggregate and dataset-specific: Ningbo is the only source with
    complete-LBBB records, so a missing 733534002 corrupts Ningbo's LBBB column
    and no other dataset's. That is precisely the shape of a difference the
    primary estimand would misread as contamination.
    """
    path = pathlib.Path("data/dx_mapping_scored.csv")
    equivalences: dict[str, set[str]] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            note = row["Notes"].strip()
            if not note:
                continue
            codes = set(re.findall(r"\b\d{6,}\b", note))
            for code in codes:
                equivalences.setdefault(code, set()).update(codes - {code})

    for code, cls in SNOMED_TO_CLASS.items():
        for twin in equivalences.get(code, set()):
            assert twin in SNOMED_TO_CLASS, (
                f"{code} maps to {cls} but its Challenge-equivalent {twin} is unmapped; "
                f"records coded {twin} are being labelled negative for {cls}"
            )
            assert SNOMED_TO_CLASS[twin] == cls, (
                f"{code} and {twin} are scored as the same diagnosis but map to "
                f"{cls} and {SNOMED_TO_CLASS[twin]}"
            )
