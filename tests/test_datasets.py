import numpy as np
import pytest
import wfdb

from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.ptbxl_meta import build_ptbxl_patient_id_map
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


def test_records_become_their_own_patients_when_ids_absent(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert len(set(batch.patient_ids)) == len(batch.patient_ids)


def test_limit_truncates(fake_challenge_record):
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    assert load_challenge(spec, 100, 10, limit=0).signals.shape[0] == 0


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


def test_code15_raises_on_exam_id_missing_from_shard(tmp_path):
    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1]))
        fh.create_dataset("tracings", data=np.random.randn(1, 4096, 12).astype("f4"))
    pd.DataFrame({
        "exam_id": [1, 2], "patient_id": [100, 100], "trace_file": ["part0.hdf5"] * 2,
        "1dAVb": [0, 0], "RBBB": [0, 0], "LBBB": [0, 0],
        "SB": [0, 0], "AF": [0, 0], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    with pytest.raises((KeyError, OSError, ValueError)):
        load_code15(spec, fs_out=100, seconds=10)


def test_code15_raises_on_duplicate_exam_id(tmp_path):
    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([1]))
        fh.create_dataset("tracings", data=np.random.randn(1, 4096, 12).astype("f4"))
    # Two CSV rows both claim exam_id 1.
    pd.DataFrame({
        "exam_id": [1, 1], "patient_id": [100, 101], "trace_file": ["part0.hdf5"] * 2,
        "1dAVb": [0, 0], "RBBB": [0, 0], "LBBB": [0, 0],
        "SB": [0, 0], "AF": [0, 0], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    with pytest.raises(ValueError, match="duplicate exam_id"):
        load_code15(spec, fs_out=100, seconds=10)


def _write_fake_wfdb_record(write_dir, record_name, dx="164889003,426177001"):
    """A minimal 12-lead WFDB record, matching the fake_challenge_record fixture."""
    sig = np.random.randn(5000, 12).astype(np.float32)
    wfdb.wrsamp(record_name, fs=500, units=["mV"] * 12, sig_name=STANDARD_LEADS,
                p_signal=sig, write_dir=str(write_dir), fmt=["16"] * 12,
                comments=["Age: 61", "Sex: Male", f"Dx: {dx}"])


def test_load_challenge_raises_when_patient_ids_available_but_no_map(tmp_path):
    _write_fake_wfdb_record(tmp_path, "00001_hr")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    with pytest.raises(ValueError, match="ptbxl_fake"):
        load_challenge(spec, fs_out=100, seconds=10)   # no patient_id_map supplied


def test_load_challenge_uses_real_patient_ids_when_map_supplied(tmp_path):
    _write_fake_wfdb_record(tmp_path, "00001_hr")
    _write_fake_wfdb_record(tmp_path, "00002_hr")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    # Both records belong to the same real patient.
    patient_id_map = {"00001_hr": "1000", "00002_hr": "1000"}

    batch = load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)

    assert batch.patient_ids.shape == (2,)
    assert set(batch.patient_ids) == {"ptbxl_fake:1000"}
    assert len(set(batch.patient_ids)) < len(batch.patient_ids)   # real repeat preserved


def test_load_challenge_patient_ids_available_false_still_synthesizes(fake_challenge_record):
    # Existing False behaviour is unaffected by the new patient_id_map parameter.
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert batch.patient_ids[0] == "fake:A0001"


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

    assert mapping == {
        "00001_hr": "1000",
        "00002_hr": "1000",
        "00003_hr": "2000",
    }


def test_load_challenge_wired_end_to_end_with_ptbxl_meta_builder(tmp_path):
    """The mapping builder's output plugs directly into load_challenge."""
    import pandas as pd
    _write_fake_wfdb_record(tmp_path, "00001_hr")
    _write_fake_wfdb_record(tmp_path, "00002_hr")
    pd.DataFrame({
        "ecg_id": [1, 2],
        "patient_id": [1000, 1000],
        "filename_lr": ["records100/00000/00001_lr", "records100/00000/00002_lr"],
        "filename_hr": ["records500/00000/00001_hr", "records500/00000/00002_hr"],
    }).to_csv(tmp_path / "ptbxl_database.csv", index=False)

    patient_id_map = build_ptbxl_patient_id_map(tmp_path / "ptbxl_database.csv")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)

    assert len(set(batch.patient_ids)) == 1
    assert batch.patient_ids.shape == (2,)
