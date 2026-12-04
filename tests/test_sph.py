"""Protects: the SPH loader, its exclusion from the primary analysis, and the baseline-cancels identity."""
import h5py
import numpy as np
import pandas as pd
import pytest

from ecgcontam.datasets.registry import DatasetSpec
from ecgcontam.datasets.sph import (
    AHA_TO_CLASS,
    aha_to_vector,
    load_sph,
    parse_primary_codes,
)
from ecgcontam.labels import CLASSES


def test_frozen_mapping_is_exactly_the_six_committed_codes():
    assert AHA_TO_CLASS == {"82": "1dAVb", "106": "RBBB", "104": "LBBB",
                            "22": "SB", "50": "AF", "21": "ST"}


def test_incomplete_rbbb_105_is_not_mapped():
    # CODE-15%'s RBBB is complete RBBB; SPH code 105 is "Incomplete
    # right bundle-branch block" and must stay outside the class space.
    assert "105" not in AHA_TO_CLASS
    assert aha_to_vector("105").tolist() == [0.0] * 6


def test_parse_strips_plus_joined_modifiers():
    # 346 = "With a rapid ventricular response" -- a modifier, never a class.
    assert parse_primary_codes("50+346") == {"50"}


def test_vector_maps_multi_statement_codes():
    v = aha_to_vector("82;104")
    assert v.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert v.dtype == np.float32


def test_vector_class_order_matches_labels_module():
    # The vector must be indexed by ecgcontam.labels.CLASSES, the one label
    # order every dataset in the study shares.
    assert CLASSES == ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
    assert aha_to_vector("106").tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert aha_to_vector("22").tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert aha_to_vector("50").tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert aha_to_vector("21").tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _write_sph(root, rows, length=5000, fill=None):
    """Write a minimal SPH staging layout: metadata.csv + records/<ID>.h5,
    each h5 holding an `ecg` dataset of shape (12, length) -- the layout the
    authors' example code reads (figshare 17914088: h5py.File(...)["ecg"]).
    """
    (root / "records").mkdir(parents=True, exist_ok=True)
    for i, (ecg_id, code, patient) in enumerate(rows):
        value = fill[i] if fill is not None else np.random.randn(12, length)
        with h5py.File(root / "records" / f"{ecg_id}.h5", "w") as fh:
            fh.create_dataset("ecg", data=np.asarray(value, dtype="f4"))
    pd.DataFrame({
        "ECG_ID": [r[0] for r in rows],
        "AHA_Code": [r[1] for r in rows],
        "Patient_ID": [r[2] for r in rows],
        "Age": [50] * len(rows),
        "Sex": ["M"] * len(rows),
        "N": [length] * len(rows),
        "Date": ["2020-01-01"] * len(rows),
    }).to_csv(root / "metadata.csv", index=False)


def test_load_sph_shapes_labels_and_patient_ids(tmp_path):
    _write_sph(tmp_path, [("A00001", "22;23", "S00001"),
                          ("A00002", "1", "S00002"),
                          ("A00003", "50+346", "S00001")])
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    batch = load_sph(spec, fs_out=100, seconds=10)

    assert batch.signals.shape == (3, 12, 1000)
    assert batch.dataset == "sph"
    # SB / all-negative / AF, in metadata row order.
    assert batch.labels[0].tolist() == [0, 0, 0, 1, 0, 0]
    assert batch.labels[1].tolist() == [0, 0, 0, 0, 0, 0]
    assert batch.labels[2].tolist() == [0, 0, 0, 0, 1, 0]
    # Namespaced real patient ids; A00001 and A00003 share a patient.
    assert list(batch.patient_ids) == ["sph:S00001", "sph:S00002", "sph:S00001"]


def test_load_sph_signal_label_alignment(tmp_path):
    # Distinguishable constant signals paired with distinguishable labels so
    # any row misalignment is caught (same shape as the code15 R5 test).
    _write_sph(tmp_path,
               [("A00002", "82", "S00002"), ("A00001", "106", "S00001")],
               fill=[np.full((12, 5000), 2.0), np.full((12, 5000), 1.0)])
    # fs_out == native_fs so constant fills pass through resampling untouched
    # (resample_poly's zero-padded FIR would otherwise ring at the edges).
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    batch = load_sph(spec, fs_out=500, seconds=10)
    # Row order is metadata.csv row order: A00002 first.
    assert np.allclose(batch.signals[0], 2.0)
    assert batch.labels[0].tolist() == [1, 0, 0, 0, 0, 0]
    assert np.allclose(batch.signals[1], 1.0)
    assert batch.labels[1].tolist() == [0, 1, 0, 0, 0, 0]


def test_sph_is_neither_for_ecgfm_and_pretrained_for_hubert():
    """UPDATED when this module was merged into the main repository.

    The version of this test that arrived with the SPH work asserted
    ``hubert_ecg`` sph is UNSTATED. That was correct WHEN IT WAS WRITTEN and is
    wrong now: it predates e6f9238, when the entire hubert_ecg row was UNSTATED
    because the preprint 403s to automated retrieval. Retrieved by hand, its
    Methods section lists "Shandong Provincial Hospital" among the datasets
    self-supervised pre-training leverages, alongside CPSC and Ningbo.

    The ecg_fm half is unchanged and is the load-bearing half: NEITHER, verified
    at record scope against the authors' own split manifests.
    """
    from ecgcontam.corpora import CORPORA, Overlap
    assert CORPORA["ecg_fm"]["sph"] is Overlap.NEITHER
    assert CORPORA["hubert_ecg"]["sph"] is Overlap.PRETRAINED


# scripts/ is not an importable package (same constraint test_run_probes.py
# documents), so load each script module directly from its file path.
import importlib.util
import pathlib

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sph_never_enters_the_primary_estimand_dataset_lists():
    """The pre-registered primary estimand was observed before SPH was
    selected (2026-08-30). SPH is post-hoc replication ONLY: the E2 driver's
    pinned dataset list -- and the E3/E4 drivers' -- must not contain it.
    If this test ever fails, someone has silently widened the primary
    estimand after result inspection; that is the exact failure mode the
    audit's stop rules exist to prevent. Widen results/sph instead.
    """
    for module in ("run_probes", "run_identity", "run_controls"):
        mod = _load_script(module)
        assert "sph" not in mod.DATASETS, (
            f"scripts/{module}.py includes 'sph' in its primary dataset "
            "list; SPH is post-hoc replication only")


def test_the_placebo_corrected_estimand_is_comparator_free():
    """An identity, pinned so it is never re-reported as a replication.

    advantage = probe - comparator, and a real arm and its placebo share the
    comparator exactly. So in gap_real - gap_placebo the comparator cancels and
    only the probe arms survive -- and the probe is a logistic regression on
    frozen embeddings that no comparator setting reaches.
    """
    import json
    root = pathlib.Path(__file__).resolve().parent.parent / "results" / "sph"
    pairs = [("replication.json", "replication_placebo.json"),
             ("replication_xresnet1d101.json",
              "replication_placebo_xresnet1d101.json")]
    if not all((root / f).exists() for p in pairs for f in p):
        pytest.skip("SPH arms not present in this tree")

    diffs, probe_only = [], []
    for rf, pf in pairs:
        R = json.loads((root / rf).read_text())["replication"]
        P = json.loads((root / pf).read_text())["replication"]
        diffs.append(R["replication_gap"] - P["replication_gap"])
        d_in = [R["in_corpus"][k] - P["in_corpus"][k] for k in R["in_corpus"]]
        d_out = (list(R["posthoc_held_out"].values())[0]
                 - list(P["posthoc_held_out"].values())[0])
        probe_only.append(sum(d_in) / len(d_in) - d_out)

    assert abs(diffs[0] - diffs[1]) < 1e-12, (
        "two comparators give different placebo-corrected gaps; either the "
        "comparator no longer cancels or an arm was not matched")
    for d, po in zip(diffs, probe_only):
        assert abs(d - po) < 1e-12, (
            "the difference of gaps is not reproduced by the probe arms alone, "
            "so the comparator did not cancel -- the two arms are not sharing "
            "one comparator and are not a matched pair")


