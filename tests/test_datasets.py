"""Protects: the dataset loaders: signals, labels and patient IDs stay aligned."""
import numpy as np
import pytest
import wfdb

from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.ptbxl_meta import (
    build_ptbxl_patient_id_map,
)
from ecgcontam.datasets.registry import Batch, DatasetSpec
from ecgcontam.preprocess import STANDARD_LEADS


@pytest.fixture
def fake_challenge_record(tmp_path):
    sig = np.random.randn(5000, 12).astype(np.float32)   # wfdb wants (t, leads)
    # fmt is pinned to 16-bit explicitly: this wfdb version's automatic format
    # selection picks a format that overflows on this synthetic signal otherwise.
    wfdb.wrsamp("A0001", fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(tmp_path), fmt=["16"] * 12,
                comments=["Age: 61", "Sex: Male", "Dx: 164889003,426177001"])
    return tmp_path


def test_loads_signals_labels_and_patient_ids(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert isinstance(batch, Batch)
    assert batch.signals.shape == (1, 12, 1000)
    assert batch.labels.shape == (1, 6)
    assert batch.labels.sum() == 2.0                     # AF + SB
    assert batch.dataset == "fake"


import h5py
import pandas as pd

from ecgcontam.datasets.code15 import load_code15


def test_code15_uses_real_patient_ids_and_maps_six_columns(tmp_path):
    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([7, 8]))
        fh.create_dataset("tracings", data=np.random.randn(2, 4096, 12).astype("f4"))
    pd.DataFrame({
        "exam_id": [7, 8], "patient_id": [100, 100], "trace_file": ["part0.hdf5"] * 2,
        "1dAVb": [0, 0], "RBBB": [1, 0], "LBBB": [0, 0],
        "SB": [0, 1], "AF": [0, 0], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    batch = load_code15(spec, fs_out=100, seconds=10)
    assert batch.signals.shape == (2, 12, 1000)
    assert batch.labels.sum() == 2.0
    assert len(set(batch.patient_ids)) == 1     # two exams, one patient


def test_code15_signal_label_alignment_survives_shard_sort_order(tmp_path):
    """Regression test for the groupby/row-order misalignment bug (Controller Ruling R5).

    exams.csv lists rows for shard "part1.hdf5" BEFORE rows for "part0.hdf5", but
    pandas groupby("trace_file") iterates shards in SORTED order: part0 before part1.
    A loader that builds `labels` from `exams` row order but appends `signals` in
    groupby (sorted-shard) order will silently transpose the two blocks of signals
    relative to their labels. Each exam here carries a distinguishable constant
    signal value and a distinguishable one-hot label so any misalignment is caught.
    """
    # part0.hdf5 holds exam 20 (a constant-signal marker of 2.0)
    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([20]))
        fh.create_dataset("tracings", data=np.full((1, 4096, 12), 2.0, dtype="f4"))
    # part1.hdf5 holds exam 10 (a constant-signal marker of 1.0)
    with h5py.File(tmp_path / "part1.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([10]))
        fh.create_dataset("tracings", data=np.full((1, 4096, 12), 1.0, dtype="f4"))

    # Row order in exams.csv: exam 10 (part1) FIRST, exam 20 (part0) SECOND —
    # the opposite of groupby's sorted shard order (part0, part1).
    pd.DataFrame({
        "exam_id": [10, 20], "patient_id": [111, 222],
        "trace_file": ["part1.hdf5", "part0.hdf5"],
        "1dAVb": [1, 0], "RBBB": [0, 0], "LBBB": [0, 0],
        "SB": [0, 0], "AF": [0, 1], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    batch = load_code15(spec, fs_out=100, seconds=10)

    assert batch.signals.shape == (2, 12, 1000)
    # Row 0 is exam 10: signal constant 1.0, label one-hot at "1dAVb".
    assert np.allclose(batch.signals[0], 1.0)
    assert batch.labels[0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # Row 1 is exam 20: signal constant 2.0, label one-hot at "AF".
    assert np.allclose(batch.signals[1], 2.0)
    assert batch.labels[1].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _write_fake_wfdb_record(write_dir, record_name, dx="164889003,426177001"):
    """A minimal 12-lead WFDB record, matching the fake_challenge_record fixture."""
    sig = np.random.randn(5000, 12).astype(np.float32)
    wfdb.wrsamp(record_name, fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(write_dir), fmt=["16"] * 12,
                comments=["Age: 61", "Sex: Male", f"Dx: {dx}"])


def test_load_challenge_raises_when_patient_ids_available_but_no_map(tmp_path):
    _write_fake_wfdb_record(tmp_path, "HR00001")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    with pytest.raises(ValueError, match="ptbxl_fake"):
        load_challenge(spec, fs_out=100, seconds=10)   # no patient_id_map supplied


def test_load_challenge_uses_real_patient_ids_when_map_supplied(tmp_path):
    """Two Challenge records sharing one real patient -- the whole point of
    the ecg_id -> patient_id mapping (Controller Ruling R25)."""
    _write_fake_wfdb_record(tmp_path, "HR00001")
    _write_fake_wfdb_record(tmp_path, "HR00002")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    # Both ecg_ids (1, 2) belong to the same real patient. Keyed by ecg_id
    # (int) -- NOT by any filename_hr/filename_lr stem.
    patient_id_map = {1: "1000", 2: "1000"}

    batch = load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)

    assert batch.patient_ids.shape == (2,)
    assert set(batch.patient_ids) == {"ptbxl_fake:1000"}
    assert len(set(batch.patient_ids)) < len(batch.patient_ids)   # real repeat preserved


def test_build_ptbxl_patient_id_map_from_native_metadata(tmp_path):
    import pandas as pd
    pd.DataFrame({
        "ecg_id": [1, 2, 3],
        "patient_id": [1000, 1000, 2000],
        "filename_lr": ["records100/00000/00001_lr",
                        "records100/00000/00002_lr",
                        "records100/00000/00003_lr"],
        "filename_hr": ["records500/00000/00001_hr",
                        "records500/00000/00002_hr",
                        "records500/00000/00003_hr"],
    }).to_csv(tmp_path / "ptbxl_database.csv", index=False)

    mapping = build_ptbxl_patient_id_map(tmp_path / "ptbxl_database.csv")

    # Keyed by ecg_id (int) -- NOT by any filename_hr/filename_lr stem.
    assert mapping == {1: "1000", 2: "1000", 3: "2000"}


def _write_constant_wfdb_record(write_dir, record_name, value, dx):
    """A 12-lead WFDB record whose signal is a constant marker value, and
    whose Dx encodes a distinguishable label -- for detecting misalignment
    after a drop, not just checking shapes."""
    sig = np.full((5000, 12), float(value), dtype=np.float32)
    wfdb.wrsamp(record_name, fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(write_dir), fmt=["16"] * 12,
                comments=["Age: 61", "Sex: Male", f"Dx: {dx}"])


def test_load_challenge_drop_keeps_batch_index_aligned(tmp_path, monkeypatch):
    """A record whose ecg_id is absent from patient_id_map is dropped, and
    the surviving signals/labels/patient_ids stay aligned by position --
    getting this wrong is the same class of bug as the CODE-15% ordering
    defect (Controller Ruling R5)."""
    import ecgcontam.datasets.challenge as challenge_mod
    # HR00002 (ecg_id 2) is the dropped record; 1 unmappable / 3 records is
    # 33%, which would trip the real 1% threshold -- raise it here so this
    # test isolates ALIGNMENT, not the threshold guard (covered separately
    # by test_load_challenge_unmappable_fraction_exceeding_threshold_raises).
    monkeypatch.setattr(challenge_mod, "_UNMAPPABLE_DROP_THRESHOLD", 0.5)

    _write_constant_wfdb_record(tmp_path, "HR00001", 1.0, "164889003")            # AF
    _write_constant_wfdb_record(tmp_path, "HR00002", 2.0, "426177001")            # SB (dropped)
    _write_constant_wfdb_record(tmp_path, "HR00003", 3.0, "164889003,426177001")  # AF+SB

    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    patient_id_map = {1: "1000", 3: "2000"}   # ecg_id 2 has no entry -> dropped

    batch = load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)

    assert batch.signals.shape[0] == 2
    assert batch.patient_ids.shape == (2,)
    # Resampling leaves a brief filter-edge transient at the start/end of
    # each row (scipy resample_poly's boundary effect) even for a genuinely
    # constant input, so compare the interior of the row -- the median is
    # unaffected by a handful of edge samples either way.
    # Row 0 must be HR00001/ecg_id 1: constant signal 1.0, AF-only, patient 1000.
    assert np.median(batch.signals[0]) == pytest.approx(1.0, abs=1e-3)
    assert batch.patient_ids[0] == "ptbxl_fake:1000"
    # Row 1 must be HR00003/ecg_id 3: constant signal 3.0, AF+SB, patient 2000.
    # If the drop instead removed a different record, or shifted labels/pids
    # relative to signals, this row's signal/label/patient combination would
    # not match any single original record.
    assert np.median(batch.signals[1]) == pytest.approx(3.0, abs=1e-3)
    assert batch.patient_ids[1] == "ptbxl_fake:2000"
    from ecgcontam.labels import CLASSES
    af_idx, sb_idx = CLASSES.index("AF"), CLASSES.index("SB")
    assert batch.labels[0, af_idx] == 1.0 and batch.labels[0, sb_idx] == 0.0
    assert batch.labels[1, af_idx] == 1.0 and batch.labels[1, sb_idx] == 1.0


# --- Controller Ruling R26a: non-finite records, wired end-to-end ----------
#
# Root cause (measured on real staged data, see registry.py's
# `drop_non_finite_records` docstring): a handful of NaN samples in the RAW
# source signal survives staging, then poisons the entire PREPARED signal
# once resampled -- not a model artifact. These tests wire the shared
# `drop_non_finite_records` guard through the real loaders, with the same
# "distinguishable constant signal + distinguishable label" fixture style as
# `test_load_challenge_drop_keeps_batch_index_aligned` and CODE-15%'s
# `test_code15_signal_label_alignment_survives_shard_sort_order`, so a wrong
# drop (dropping the wrong record, or misaligning signals/labels/patient_ids
# relative to each other) is caught, not just the surviving count.

def _wfdb_rdrecord_with_injected_fault(monkeypatch, target_stem, value, fault):
    """Monkeypatch `wfdb.rdrecord` (as imported into `ecgcontam.datasets.challenge`)
    so the record named `target_stem` comes back with one sample of its
    p_signal set to `fault` (np.nan or np.inf). Every other record loads
    completely unmodified, straight off real WFDB files written by
    `_write_constant_wfdb_record` -- only the disk I/O boundary is faked, the
    rest of `load_challenge` (including the drop_non_finite_records call)
    runs for real."""
    import ecgcontam.datasets.challenge as challenge_mod
    real_rdrecord = wfdb.rdrecord

    def fake_rdrecord(record_name, *a, **kw):
        rec = real_rdrecord(record_name, *a, **kw)
        if record_name.endswith(target_stem):
            rec.p_signal = rec.p_signal.copy()
            rec.p_signal[0, 0] = fault
        return rec

    monkeypatch.setattr(challenge_mod.wfdb, "rdrecord", fake_rdrecord)


def test_load_challenge_drops_record_with_single_nan_sample_and_stays_aligned(
        tmp_path, monkeypatch):
    """A single NaN sample (not a whole lead, not a whole record) in one
    record's prepared signal drops only that record; the rest of the batch
    survives, index-aligned."""
    import ecgcontam.datasets.registry as registry_mod
    # 1/3 records dropped = 33%, which would trip the real 1% threshold --
    # raise it here so this test isolates the DROP+ALIGNMENT behaviour, not
    # the threshold guard (covered by test_load_challenge_raises_when_non_finite_fraction_exceeds_threshold).
    # The threshold constant lives on ecgcontam.datasets.registry (shared by
    # both loaders), not on the challenge module.
    monkeypatch.setattr(registry_mod, "_NON_FINITE_DROP_THRESHOLD", 0.5)

    _write_constant_wfdb_record(tmp_path, "A0001", 1.0, "164889003")            # AF
    _write_constant_wfdb_record(tmp_path, "A0002", 2.0, "426177001")            # SB (gets the NaN)
    _write_constant_wfdb_record(tmp_path, "A0003", 3.0, "164889003,426177001")  # AF+SB
    _wfdb_rdrecord_with_injected_fault(monkeypatch, "A0002", np.nan, "nan")

    spec = DatasetSpec(name="fake", root=tmp_path, patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)

    assert batch.signals.shape[0] == 2
    assert batch.patient_ids.shape == (2,)
    assert np.isfinite(batch.signals).all()
    # Row 0 must be A0001: constant signal 1.0, AF-only, patient A0001.
    assert np.median(batch.signals[0]) == pytest.approx(1.0, abs=1e-3)
    assert batch.patient_ids[0] == "fake:A0001"
    # Row 1 must be A0003 (A0002 was dropped): constant signal 3.0, AF+SB.
    # If the drop instead removed a different record, or shifted
    # labels/patient_ids relative to signals, this row's signal/label/patient
    # combination would not match any single original record.
    assert np.median(batch.signals[1]) == pytest.approx(3.0, abs=1e-3)
    assert batch.patient_ids[1] == "fake:A0003"
    from ecgcontam.labels import CLASSES
    af_idx, sb_idx = CLASSES.index("AF"), CLASSES.index("SB")
    assert batch.labels[0, af_idx] == 1.0 and batch.labels[0, sb_idx] == 0.0
    assert batch.labels[1, af_idx] == 1.0 and batch.labels[1, sb_idx] == 1.0


