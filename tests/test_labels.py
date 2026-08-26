import numpy as np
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

import csv, pathlib

def test_codes_match_official_mapping():
    """The official Challenge file is the authority for every code we hard-code."""
    path = pathlib.Path("data/dx_mapping_scored.csv")
    official = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            official[row["SNOMEDCTCode"].strip()] = row["Dx"].strip()
    for code in SNOMED_TO_CLASS:
        assert code in official, f"{code} is not a scored Challenge code"
