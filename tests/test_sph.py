"""SPH (Shandong Provincial Hospital) post-hoc replication corpus.

SPH enters this project ONLY as an explicitly post-hoc external replication
(captain-approved 2026-08-30, per the audit in the ml4h-second-holdout-fable-s3
report): the pre-registered primary estimand -- E2's in-corpus-minus-held-out
gap with CODE-15% as the sole held-out dataset -- was observed before SPH was
selected, so SPH must never enter it. The tests here pin that boundary as hard
as they pin the loader's correctness.

The frozen class mapping (committed before any SPH result was seen):
AHA 82 -> 1dAVb, 106 -> RBBB, 104 -> LBBB, 22 -> SB, 50 -> AF, 21 -> ST;
AHA 105 (INCOMPLETE right bundle-branch block) is deliberately unmapped,
because CODE-15%'s RBBB class is complete RBBB; `+`-attached modifier codes
(the 300-range) never contribute to class assignment; records with none of the
six classes are retained as all-negative.

Statement syntax (SPH paper, Liu et al. Sci Data 2022, and the authors' own
example code at figshare article 17914088): statements are separated by `;`,
and modifiers are joined to their primary statement with `+`. The authors'
`remove_nonprimary_code` keeps a token iff int(code) < 200 or >= 500 --
i.e. modifiers are exactly the 200..499 range -- and we implement that same
rule rather than "first token before '+'", so a primary code appearing after
a `+` join is still counted.
"""
import h5py
import numpy as np
import pandas as pd
import pytest

from ecgcontam.datasets.registry import DATASETS, DatasetSpec
from ecgcontam.datasets.sph import (
    AHA_TO_CLASS,
    aha_to_vector,
    load_sph,
    parse_primary_codes,
)
from ecgcontam.labels import CLASSES

# ---------------------------------------------------------------- mapping

def test_frozen_mapping_is_exactly_the_six_committed_codes():
    assert AHA_TO_CLASS == {"82": "1dAVb", "106": "RBBB", "104": "LBBB",
                            "22": "SB", "50": "AF", "21": "ST"}


def test_incomplete_rbbb_105_is_not_mapped():
    # CODE-15%'s RBBB is complete RBBB; SPH code 105 is "Incomplete
    # right bundle-branch block" and must stay outside the class space.
    assert "105" not in AHA_TO_CLASS
    assert aha_to_vector("105").tolist() == [0.0] * 6


def test_parse_splits_statements_on_semicolon():
    assert parse_primary_codes("22;23") == {"22", "23"}


def test_parse_strips_plus_joined_modifiers():
    # 346 = "With a rapid ventricular response" -- a modifier, never a class.
    assert parse_primary_codes("50+346") == {"50"}


def test_parse_keeps_primary_codes_appearing_after_a_plus_join():
    # The authors' own rule keeps every token with int(code) < 200 (or >= 500),
    # NOT just the first token of each statement. 60+104 is hypothetical but
    # the rule must not silently drop the 104.
    assert parse_primary_codes("60+104") == {"60", "104"}


def test_parse_modifier_range_is_200_to_499():
    assert parse_primary_codes("146+367") == {"146"}
    assert parse_primary_codes("60+340;82") == {"60", "82"}


def test_vector_maps_multi_statement_codes():
    v = aha_to_vector("82;104")
    assert v.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert v.dtype == np.float32


def test_vector_normal_ecg_is_all_negative_and_retained():
    assert aha_to_vector("1").tolist() == [0.0] * 6


def test_vector_class_order_matches_labels_module():
    # The vector must be indexed by ecgcontam.labels.CLASSES, the one label
    # order every dataset in the study shares.
    assert CLASSES == ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
    assert aha_to_vector("106").tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert aha_to_vector("22").tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert aha_to_vector("50").tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert aha_to_vector("21").tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


# ---------------------------------------------------------------- loader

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


def test_load_sph_retains_all_negative_records(tmp_path):
    _write_sph(tmp_path, [("A00001", "1", "S00001"),
                          ("A00002", "147", "S00002")])   # unmapped abnormality
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    batch = load_sph(spec, fs_out=100, seconds=10)
    assert batch.signals.shape[0] == 2          # neither record is dropped
    assert batch.labels.sum() == 0.0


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


def test_load_sph_center_crops_long_records(tmp_path):
    # SPH records run 10-60 s; the pipeline evaluates a fixed window.
    _write_sph(tmp_path, [("A00001", "1", "S00001")], length=7500)  # 15 s
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    batch = load_sph(spec, fs_out=500, seconds=10)
    assert batch.signals.shape == (1, 12, 5000)


def test_load_sph_limit_truncates_by_metadata_row_order(tmp_path):
    _write_sph(tmp_path, [("A00001", "1", "S00001"),
                          ("A00002", "1", "S00002"),
                          ("A00003", "1", "S00003")])
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    batch = load_sph(spec, fs_out=100, seconds=10, limit=2)
    assert batch.signals.shape[0] == 2
    assert list(batch.patient_ids) == ["sph:S00001", "sph:S00002"]
    assert load_sph(spec, fs_out=100, seconds=10, limit=0).signals.shape[0] == 0


def test_load_sph_raises_on_duplicate_ecg_id(tmp_path):
    _write_sph(tmp_path, [("A00001", "1", "S00001")])
    meta = pd.read_csv(tmp_path / "metadata.csv")
    pd.concat([meta, meta]).to_csv(tmp_path / "metadata.csv", index=False)
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    with pytest.raises(ValueError, match="duplicate ECG_ID"):
        load_sph(spec, fs_out=100, seconds=10)


def test_load_sph_raises_on_missing_record_file(tmp_path):
    _write_sph(tmp_path, [("A00001", "1", "S00001")])
    (tmp_path / "records" / "A00001.h5").unlink()
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    with pytest.raises((FileNotFoundError, KeyError, OSError)):
        load_sph(spec, fs_out=100, seconds=10)


def test_load_sph_drops_non_finite_record_below_threshold(tmp_path, caplog):
    # One NaN-poisoned record out of 150 (0.7% < the shared 1% threshold)
    # must be dropped by the SAME registry.drop_non_finite_records guard
    # every other loader uses, keeping signals/labels/patient_ids aligned.
    rows = [(f"A{i:05d}", "22" if i % 2 else "1", f"S{i:05d}")
            for i in range(1, 151)]
    fill = [np.random.randn(12, 5000) for _ in rows]
    fill[7][3, 100:160] = np.nan
    _write_sph(tmp_path, rows, fill=fill)
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    import logging
    with caplog.at_level(logging.INFO):
        batch = load_sph(spec, fs_out=100, seconds=10)
    assert batch.signals.shape[0] == 149
    assert len(batch.labels) == 149 and len(batch.patient_ids) == 149
    assert "sph" in caplog.text and "non-finite" in caplog.text
    # The dropped record is row index 7 = A00008 (label SB, odd i=8? no: i=8
    # is even -> "1"); alignment check: remaining labels still pair with
    # their patients -- A00009 (i=9, odd, SB) must still be SB.
    idx = list(batch.patient_ids).index("sph:S00009")
    assert batch.labels[idx].tolist() == [0, 0, 0, 1, 0, 0]


def test_load_sph_raises_when_non_finite_fraction_exceeds_threshold(tmp_path):
    rows = [(f"A{i:05d}", "1", f"S{i:05d}") for i in range(1, 11)]
    fill = [np.random.randn(12, 5000) for _ in rows]
    fill[0][0, 0] = np.nan                       # 1/10 = 10% > 1%
    _write_sph(tmp_path, rows, fill=fill)
    spec = DatasetSpec("sph", tmp_path, patient_ids_available=True, native_fs=500)
    with pytest.raises(ValueError, match="non-finite"):
        load_sph(spec, fs_out=100, seconds=10)


# ------------------------------------------------- registry / corpora cells

def test_sph_registered_with_real_patient_ids_at_500hz():
    # Name LISTING never needs ECGCONTAM_DATA (registry docstring) -- note
    # `list(DATASETS)`, not `"sph" in DATASETS`: Mapping.__contains__ calls
    # __getitem__, which resolves the data root and would raise here.
    assert "sph" in list(DATASETS)


def test_sph_spec_resolves_under_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ECGCONTAM_DATA", str(tmp_path))
    spec = DATASETS["sph"]
    assert spec.root == tmp_path / "sph"
    assert spec.patient_ids_available is True
    assert spec.native_fs == 500


def test_sph_is_neither_for_ecgfm_and_pretrained_for_hubert():
    """UPDATED when this module was merged into the main repository.

    The version of this test that arrived with the SPH work asserted
    ``hubert_ecg`` sph is UNSTATED. That was correct WHEN IT WAS WRITTEN and is
    wrong now: it predates 6da04ca, when the entire hubert_ecg row was UNSTATED
    because the preprint 403s to automated retrieval. Retrieved by hand, its
    Methods section lists "Shandong Provincial Hospital" among the datasets
    self-supervised pre-training leverages, alongside CPSC and Ningbo.

    The ecg_fm half is unchanged and is the load-bearing half: NEITHER, verified
    at record scope against the authors' own split manifests.
    """
    from ecgcontam.corpora import CORPORA, Overlap
    assert CORPORA["ecg_fm"]["sph"] is Overlap.NEITHER
    assert CORPORA["hubert_ecg"]["sph"] is Overlap.PRETRAINED


def test_sph_partitions_held_out_for_ecgfm_and_in_corpus_for_hubert():
    from ecgcontam.corpora import HELD_OUT, IN_CORPUS, partition_side
    assert partition_side("ecg_fm", "sph") == HELD_OUT
    assert partition_side("hubert_ecg", "sph") == IN_CORPUS


def test_sph_gives_ecgfm_a_second_held_out_dataset():
    """The reason this dataset is worth merging at all.

    The paper's most-flagged limitation is a held-out arm containing exactly
    one dataset, which makes the patient-level bootstrap unable to capture any
    between-dataset variability. SPH is the second, and it is a different KIND
    of second: Chinese hospital rather than Brazilian telehealth, so a drop that
    appears on both is much harder to attribute to distributional distance.
    """
    from ecgcontam.corpora import held_out_datasets
    assert set(held_out_datasets("ecg_fm")) == {"code15", "sph"}


def test_adding_sph_does_not_rescue_hubert_ecg():
    """It is PRETRAINED there, so the row still has no NEITHER cell.

    Pinned because a model gaining a column is exactly when someone might
    expect its eligibility to change, and here it must not.
    """
    from ecgcontam.corpora import held_out_datasets, is_e2_eligible
    assert held_out_datasets("hubert_ecg") == []
    assert not is_e2_eligible("hubert_ecg")


def test_verify_staging_checks_sph_layout(tmp_path, monkeypatch):
    # The staging gate must inventory sph from metadata.csv + records/*.h5
    # (not the challenge .hea path) and smoke-load through load_sph.
    _write_sph(tmp_path / "sph", [("A00001", "22", "S00001"),
                                  ("A00002", "1", "S00002")])
    monkeypatch.setenv("ECGCONTAM_DATA", str(tmp_path))
    verify_staging = _load_script("verify_staging")
    spec = DATASETS["sph"]
    report = verify_staging.check_dataset("sph", spec, limit=2)
    assert report["record_count"] == 2
    assert report["patient_count"] == 2
    assert report["sample_size"] == 2


def test_verify_staging_fails_sph_on_record_count_mismatch(tmp_path, monkeypatch):
    _write_sph(tmp_path / "sph", [("A00001", "22", "S00001"),
                                  ("A00002", "1", "S00002")])
    (tmp_path / "sph" / "records" / "A00002.h5").unlink()
    monkeypatch.setenv("ECGCONTAM_DATA", str(tmp_path))
    verify_staging = _load_script("verify_staging")
    with pytest.raises(verify_staging.DatasetCheckFailed, match="records/"):
        verify_staging.check_dataset("sph", DATASETS["sph"], limit=2)


# ------------------------------------- the post-hoc boundary, pinned hard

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


def test_replication_driver_targets_its_own_namespace():
    run_sph_replication = _load_script("run_sph_replication")
    assert run_sph_replication.OUT_SUBDIR == "sph"
    assert run_sph_replication.OUT_SUBDIR != "e2"


def test_replication_assembly_labels_result_posthoc():
    """Pure-function check of the replication assembly (mirrors
    test_run_probes' shape): given per-class scores for the six in-corpus
    datasets and sph, the result must carry the post-hoc label, keep sph out
    of any key named like the primary estimand, and compute the replication
    gap as mean(in-corpus advantage) - sph advantage.
    """
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result

    fm = {ds: {"1dAVb": 0.9, "macro": 0.9} for ds in
          ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "sph"]}
    base = {ds: {"1dAVb": 0.8, "macro": 0.8} for ds in fm}
    base["sph"] = {"1dAVb": 0.85, "macro": 0.85}

    result = assemble_replication_result("ecg_fm", fm, base)
    assert result["posthoc"] is True
    assert set(result["in_corpus"]) == {"ptbxl", "cpsc", "cpsc_extra",
                                        "chapman", "ningbo", "georgia"}
    assert set(result["posthoc_held_out"]) == {"sph"}
    assert result["replication_gap"] == pytest.approx(0.1 - 0.05)


def test_replication_assembly_refuses_a_model_sph_is_not_held_out_for():
    """UPDATED on merge, and the guarantee got STRONGER rather than weaker.

    The original test refused hubert_ecg because its row was UNSTATED and
    partition_side raised. Post-6da04ca that row is fully resolved and sph is
    PRETRAINED there, so the refusal now comes from the structural check that
    actually matters: the replication corpus must partition HELD_OUT for the
    model being measured. A model that pretrained on SPH can never acquire a
    replication gap from it, which is the property worth pinning -- the old
    test only pinned it for models we had failed to read.
    """
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result
    with pytest.raises(ValueError, match="must be verified held-out"):
        assemble_replication_result(
            "hubert_ecg",
            {"ptbxl": {"1dAVb": 0.9}, "sph": {"1dAVb": 0.9}},
            {"ptbxl": {"1dAVb": 0.8}, "sph": {"1dAVb": 0.8}})


def test_replication_assembly_still_refuses_a_genuinely_unstated_row():
    """The original guarantee, kept.

    partition_side refuses UNSTATED so an unverified cell can never enter
    either arm. No row is UNSTATED today, so this asserts the mechanism
    directly rather than through a model that happens to have one.
    """
    from ecgcontam.corpora import Overlap, partition_side
    import ecgcontam.corpora as corpora

    original = corpora.CORPORA["ecg_fm"]["sph"]
    corpora.CORPORA["ecg_fm"]["sph"] = Overlap.UNSTATED
    try:
        with pytest.raises(ValueError, match="UNSTATED"):
            partition_side("ecg_fm", "sph")
    finally:
        corpora.CORPORA["ecg_fm"]["sph"] = original


def test_the_replication_driver_loads_exactly_one_run_probes(monkeypatch):
    """Two module objects for one file is the bug this project keeps hitting.

    run_placebo.py does a bare `import run_probes`. If the SPH driver
    spec-loads a private copy, a caller patching one leaves the other
    untouched -- which is how a test fixture once read the real results tree
    while claiming a tmp one. The driver's own assertion fires on that, and
    this pins it from outside.
    """
    import importlib
    import sys
    scripts = str(pathlib.Path(__file__).resolve().parent.parent / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    for name in ("run_sph_replication", "run_placebo", "run_probes"):
        sys.modules.pop(name, None)
    sph = importlib.import_module("run_sph_replication")
    assert sph.run_probes is sys.modules["run_probes"]
    assert sph.run_placebo is sys.modules["run_placebo"]
    assert sph.run_placebo.run_probes is sph.run_probes


def test_the_replication_refuses_to_overwrite_the_reference_artifact():
    """Both comparators and both arms are reported. An artifact that silently
    replaced another would make that impossible to check -- and the arm most
    likely to be run second is the one whose number the paper needs."""
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parent.parent
    for extra in (["--arch", "xresnet1d101", "--recipe", "strong"],
                  ["--fm-tag", "ecg_fm_randinit"]):
        r = subprocess.run(
            [sys.executable, "scripts/run_sph_replication.py", *extra],
            cwd=root, capture_output=True, text=True)
        assert r.returncode != 0
        assert "refusing to overwrite replication.json" in r.stderr, r.stderr


def test_parity_rows_cover_only_models_with_sph_embeddings(tmp_path, monkeypatch):
    """The E6 bug again, in a third place: a set that grew when ST-MEM entered
    the registry, used by code written when it had two members. Here it killed
    the job AFTER the replication gap had been computed."""
    import importlib, sys
    scripts = str(pathlib.Path(__file__).resolve().parent.parent / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    sph = importlib.import_module("run_sph_replication")
    root = tmp_path / "embeddings"
    for tag in ("ecg_fm", "ecg_fm_randinit"):
        d = root / tag / "sph"
        d.mkdir(parents=True)
        (d / "embeddings.npy").write_bytes(b"x")
    # st_mem present but WITHOUT its random-init twin: still not usable.
    d = root / "st_mem" / "sph"
    d.mkdir(parents=True)
    (d / "embeddings.npy").write_bytes(b"x")
    monkeypatch.setattr(sph, "embeddings_root", lambda: root)
    have, missing = sph._models_with_sph_embeddings()
    assert "ecg_fm" in have
    assert "st_mem" in missing, (
        "a model with no random-init twin cannot supply control rows and must "
        "be reported as excluded, not silently dropped")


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


# --------------------------------------------------------------------------
# The widened held-out arm.
#
# A secondary sensitivity estimand: held-out arm = {code15, sph} rather than
# {sph}. Its purpose is the WIDTH of the bootstrap interval, which an arm of
# size one structurally cannot show, and it is a separate artifact from both
# the primary estimand and the replication. The failure that matters is not
# arithmetic -- it is this arm leaking into the pre-registered one.
# --------------------------------------------------------------------------

def test_the_widened_arm_holds_both_corpora_and_leaves_the_rest_in_corpus():
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result
    datasets = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia",
                "code15", "sph"]
    fm = {ds: {"1dAVb": 0.9, "macro": 0.9} for ds in datasets}
    base = {ds: {"1dAVb": 0.8, "macro": 0.8} for ds in datasets}
    base["sph"] = {"1dAVb": 0.85, "macro": 0.85}
    base["code15"] = {"1dAVb": 0.75, "macro": 0.75}

    result = assemble_replication_result("ecg_fm", fm, base,
                                         ["code15", "sph"])
    assert set(result["posthoc_held_out"]) == {"code15", "sph"}
    assert "code15" not in result["in_corpus"]
    assert result["posthoc"] is True, (
        "a widened arm is still post-hoc; it contains a corpus chosen after "
        "the primary result was seen")
    # mean in-corpus advantage 0.1, held-out arm mean of 0.05 and 0.15.
    assert result["replication_gap"] == pytest.approx(0.0)


def test_a_held_out_arm_short_of_a_requested_corpus_is_refused():
    """The quiet failure: sph scored, code15 requested but absent. Without
    this the driver reports a gap against {sph} while its metadata says
    {code15, sph}, and the artifact is self-inconsistent in a way nothing
    downstream would catch."""
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result
    with pytest.raises(ValueError, match="requested but not"):
        assemble_replication_result(
            "ecg_fm",
            {"ptbxl": {"1dAVb": 0.9}, "sph": {"1dAVb": 0.9}},
            {"ptbxl": {"1dAVb": 0.8}, "sph": {"1dAVb": 0.8}},
            ["code15", "sph"])


def test_an_in_corpus_dataset_cannot_be_moved_into_the_widened_arm():
    """The abuse this parameter invites: widen the arm until the gap says
    something. partition_side is still the authority."""
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result
    with pytest.raises(ValueError, match="must be verified held-out"):
        assemble_replication_result(
            "ecg_fm",
            {"ptbxl": {"1dAVb": 0.9}, "ningbo": {"1dAVb": 0.9},
             "sph": {"1dAVb": 0.9}},
            {"ptbxl": {"1dAVb": 0.8}, "ningbo": {"1dAVb": 0.8},
             "sph": {"1dAVb": 0.8}},
            ["ningbo", "sph"])


def test_the_default_arm_is_unchanged_by_the_new_parameter():
    """Every existing caller passes no held_out and must be unaffected."""
    assemble_replication_result = \
        _load_script("run_sph_replication").assemble_replication_result
    fm = {ds: {"1dAVb": 0.9} for ds in
          ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "sph"]}
    base = {ds: {"1dAVb": 0.8} for ds in fm}
    a = assemble_replication_result("ecg_fm", fm, base)
    b = assemble_replication_result("ecg_fm", fm, base, ["sph"])
    assert a == {k: v for k, v in b.items()}


def test_the_widened_arm_cannot_be_written_to_the_replication_artifact():
    """--out guarding, exercised through the parser rather than described.

    replication.json is the reference-comparator replication. A widened arm
    landing there would overwrite the result the paper's SPH section quotes.
    """
    import subprocess
    import sys as _sys
    script = (pathlib.Path(__file__).resolve().parent.parent / "scripts"
              / "run_sph_replication.py")
    proc = subprocess.run(
        [_sys.executable, str(script), "--held-out", "code15", "sph"],
        capture_output=True, text=True)
    assert proc.returncode != 0
    assert "widened held-out arm" in proc.stderr, proc.stderr


def test_a_widened_arm_without_sph_is_refused():
    """An arm of {code15} alone IS the primary estimand. This driver writing
    it would put a post-hoc namespace's fingerprints on the pre-registered
    result."""
    import subprocess
    import sys as _sys
    script = (pathlib.Path(__file__).resolve().parent.parent / "scripts"
              / "run_sph_replication.py")
    proc = subprocess.run(
        [_sys.executable, str(script), "--held-out", "code15",
         "--out", "replication_widened.json"],
        capture_output=True, text=True)
    assert proc.returncode != 0
    assert "does not contain" in proc.stderr, proc.stderr


def test_the_determinism_arms_isolate_the_flag_not_the_hardware():
    """The comparison that reinstated the cuDNN explanation.

    The first attempt ran the two arms as separate submissions and they
    landed on different GPU models. cuDNN selects kernels per device as well
    as per shape, so that comparison confounded the flag with the hardware
    and could not support the conclusion -- which is the same error the paper
    retracted three times over. This asserts the arms that DO support it
    share a GPU and differ in the flag.

    The original run is kept separately from the replication: the paper's
    +/-0.0011 tolerance is derived from the original's Chapman spread, and a
    rerun overwriting it would leave that number with nothing behind it.
    """
    import json
    root = pathlib.Path(__file__).resolve().parent.parent / "results" / "e4"
    base = root / "determinism_diag_replication.json"
    forced = root / "determinism_diag_forced.json"
    original = root / "determinism_diag.json"
    if not all(p.exists() for p in (base, forced, original)):
        pytest.skip("determinism diagnostic artifacts not present")

    b = json.loads(base.read_text())
    f = json.loads(forced.read_text())

    assert b["environment"]["gpu"] == f["environment"]["gpu"], (
        "the two arms ran on different GPUs; cuDNN picks kernels per device, "
        "so this pair cannot isolate the flag")
    assert b["environment"]["cudnn_deterministic"] is False
    assert f["environment"]["cudnn_deterministic"] is True
    # Autotuning must be off in BOTH, or it is a second thing that changed.
    assert b["environment"]["cudnn_benchmark"] is False
    assert f["environment"]["cudnn_benchmark"] is False

    assert b["per_dataset"]["chapman"]["bit_identical"] is False
    assert b["per_dataset"]["chapman"]["n_differing"] == 61500
    assert f["per_dataset"]["chapman"]["bit_identical"] is True
    assert f["per_dataset"]["chapman"]["n_differing"] == 0
    # PTB-XL is the control: exact in both, so the flag is not simply making
    # everything identical by changing what is computed.
    assert b["per_dataset"]["ptbxl"]["bit_identical"] is True
    assert f["per_dataset"]["ptbxl"]["bit_identical"] is True
    assert (b["per_dataset"]["ptbxl"]["macro_auroc_per_pass"][0]
            == f["per_dataset"]["ptbxl"]["macro_auroc_per_pass"][0]), (
        "forcing determinism changed PTB-XL's score, so it is not only "
        "removing nondeterminism -- it is computing something else")

    # The tolerance's own instability, which the paper now reports.
    o = json.loads(original.read_text())
    assert abs(o["per_dataset"]["chapman"]["macro_auroc_spread"] - 0.00661) < 5e-5
    assert abs(b["per_dataset"]["chapman"]["macro_auroc_spread"] - 0.00309) < 5e-5


def test_the_cancellation_identity_holds_only_for_a_shared_comparator_fit():
    """The condition on the paper's central derivation, measured.

    Delta - Delta_placebo is comparator-free because a real arm and its
    placebo share the comparator -- but "share" means the same FIT, not the
    same specification. Recomputed from one cached set of comparator
    predictions, every dataset's corrected advantage is identical under two
    comparators that differ in architecture, recipe and batch size. The
    committed primary artifacts were fitted separately and do not satisfy the
    condition, and their deviation sits on exactly the dataset whose
    comparator is not bit-reproducible.
    """
    import json
    d = pathlib.Path(__file__).resolve().parent.parent / "results"
    diag = d / "diagnostics" / "cancellation_diag.json"
    if not diag.exists():
        pytest.skip("cancellation diagnostic not present")
    comp = json.loads(diag.read_text())["comparators"]
    assert set(comp) == {"reference", "strong"}

    for tag, rows in comp.items():
        for ds, row in rows.items():
            assert row["sets_agree"], (
                f"{tag}/{ds}: the class intersection differs between the real "
                f"arm and its placebo, which would break the identity for a "
                f"reason the paper says does not apply")
            assert abs(row["comparator_residual"]) < 1e-12, (
                f"{tag}/{ds}: comparator residual {row['comparator_residual']}")

    # The identity itself: same number under two very different comparators.
    for ds in comp["reference"]:
        a = comp["reference"][ds]["corrected_from_cache"]
        b = comp["strong"][ds]["corrected_from_cache"]
        assert abs(a - b) < 1e-8, f"{ds}: {a!r} vs {b!r}"

    # And the committed artifacts deviate only where the comparator is not
    # reproducible. Chapman is that dataset; the rest must match exactly.
    probes = json.loads((d / "e2" / "probes.json").read_text())["models"]["ecg_fm"]
    placebo = json.loads((d / "e4" / "placebo.json").read_text())["placebo"]
    for ds, row in comp["reference"].items():
        committed = probes["in_corpus"][ds] - placebo["in_corpus"][ds]
        delta = committed - row["corrected_from_cache"]
        if ds == "chapman":
            assert abs(delta - (-0.00352311)) < 5e-6, delta
        else:
            assert abs(delta) < 1e-8, (
                f"{ds} deviates from the shared-fit value by {delta}; only "
                f"chapman should, since only chapman's comparator is "
                f"nondeterministic")
