import numpy as np
import pytest
import wfdb

from ecgcontam.datasets.challenge import load_challenge
from ecgcontam.datasets.ptbxl_meta import (
    build_ptbxl_patient_id_map,
    parse_challenge_ptbxl_stem,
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


def test_old_filename_stem_keyed_map_is_pinned_dead(tmp_path):
    """Regression pin for Controller Ruling R25's motivating bug: a map keyed
    by PTB-XL's native filename_hr/filename_lr stem (e.g. '00001_hr') must NOT
    satisfy a lookup against a Challenge-redistribution 'HR00001' record --
    that exact mismatch is what made 21837/21837 staged records fail. Every
    record in this fixture is therefore unmappable under the old-style key,
    which the drop-threshold guard turns into a loud raise rather than a
    silent (and misleadingly 'working') empty batch."""
    _write_fake_wfdb_record(tmp_path, "HR00001")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    old_style_map = {"00001_hr": "1000"}   # old (broken) key: native filename stem

    with pytest.raises(ValueError, match="ptbxl_fake"):
        load_challenge(spec, fs_out=100, seconds=10, patient_id_map=old_style_map)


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

    # Keyed by ecg_id (int) -- NOT by any filename_hr/filename_lr stem.
    assert mapping == {1: "1000", 2: "1000", 3: "2000"}


def test_parse_challenge_ptbxl_stem_maps_hr00001_to_ecg_id_1():
    assert parse_challenge_ptbxl_stem("HR00001") == 1
    assert parse_challenge_ptbxl_stem("HR21837") == 21837


def test_parse_challenge_ptbxl_stem_raises_on_malformed_stem():
    for bad in ["00001_hr", "HRabc", "hr00001", "HR", "HR-1", "records500_00001"]:
        with pytest.raises(ValueError, match="HR"):
            parse_challenge_ptbxl_stem(bad)


def test_load_challenge_raises_on_malformed_stem_rather_than_skipping(tmp_path):
    """A stem that isn't shaped like 'HR' + digits is an error, not something
    silently dropped -- silently skipping malformed stems is exactly how a
    wholesale key mismatch would hide (Controller Ruling R25)."""
    _write_fake_wfdb_record(tmp_path, "weird_name")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    with pytest.raises(ValueError, match="HR"):
        load_challenge(spec, fs_out=100, seconds=10, patient_id_map={1: "1000"})


def test_load_challenge_wired_end_to_end_with_ptbxl_meta_builder(tmp_path):
    """The mapping builder's output plugs directly into load_challenge."""
    import pandas as pd
    _write_fake_wfdb_record(tmp_path, "HR00001")
    _write_fake_wfdb_record(tmp_path, "HR00002")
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


def test_load_challenge_unmappable_fraction_exceeding_threshold_raises(tmp_path):
    """More than 1% of a batch's records being unmappable is the signature
    of a broken mapping, not orphan records -- raise loudly rather than
    dropping (Controller Ruling R25). This is the exact shape of the bug
    this ruling fixes: with the wrong key, ALL records are unmappable."""
    _write_fake_wfdb_record(tmp_path, "HR00001")
    _write_fake_wfdb_record(tmp_path, "HR00002")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    patient_id_map = {1: "1000"}   # ecg_id 2 unmappable: 1/2 = 50% > 1% threshold

    with pytest.raises(ValueError, match="ptbxl_fake") as exc_info:
        load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)
    msg = str(exc_info.value)
    assert "1/2" in msg
    assert "50" in msg   # the fraction is named, not just "some records failed"


def test_load_challenge_below_threshold_drop_is_logged(tmp_path, monkeypatch, caplog):
    """Below the drop threshold, dropped records are logged at INFO level
    (dataset, count, and the specific ecg_ids) so the drop is visible and
    reproducible rather than invisible."""
    import ecgcontam.datasets.challenge as challenge_mod
    # Patch the threshold up so this small fixture's drop fraction (1/4 =
    # 25%) stays "below threshold" without needing ~100 synthetic records to
    # exercise the real 1% cutoff -- the RAISE-path test above already
    # exercises the real 1% threshold value directly.
    monkeypatch.setattr(challenge_mod, "_UNMAPPABLE_DROP_THRESHOLD", 0.5)

    _write_fake_wfdb_record(tmp_path, "HR00001")
    _write_fake_wfdb_record(tmp_path, "HR00002")
    _write_fake_wfdb_record(tmp_path, "HR00003")
    _write_fake_wfdb_record(tmp_path, "HR00004")
    spec = DatasetSpec(name="ptbxl_fake", root=tmp_path,
                       patient_ids_available=True, native_fs=500)
    patient_id_map = {1: "1000", 2: "1000", 3: "1000"}   # ecg_id 4 unmappable

    with caplog.at_level("INFO", logger="ecgcontam.datasets.challenge"):
        batch = load_challenge(spec, fs_out=100, seconds=10, patient_id_map=patient_id_map)

    assert batch.signals.shape[0] == 3   # the unmappable record was dropped, not kept
    assert "dropping 1/4" in caplog.text
    assert "ptbxl_fake" in caplog.text
    assert "[4]" in caplog.text   # the specific dropped ecg_id is named, not just a count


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


def test_load_challenge_drops_record_with_inf_sample_too(tmp_path, monkeypatch):
    """Do not check only for NaN -- an Inf sample must be dropped as well."""
    import ecgcontam.datasets.registry as registry_mod
    monkeypatch.setattr(registry_mod, "_NON_FINITE_DROP_THRESHOLD", 0.5)

    _write_constant_wfdb_record(tmp_path, "A0001", 1.0, "164889003")
    _write_constant_wfdb_record(tmp_path, "A0002", 2.0, "426177001")
    _wfdb_rdrecord_with_injected_fault(monkeypatch, "A0002", np.inf, "inf")

    spec = DatasetSpec(name="fake", root=tmp_path, patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)

    assert batch.signals.shape[0] == 1
    assert np.isfinite(batch.signals).all()
    assert batch.patient_ids[0] == "fake:A0001"


def test_load_challenge_raises_when_non_finite_fraction_exceeds_threshold(tmp_path, monkeypatch):
    """More than 1% of a batch's records having a non-finite prepared signal
    is the signature of a wholesale failure, not orphan corrupted samples --
    raise loudly, naming the dataset and the fraction (Controller Ruling
    R26a), rather than silently dropping."""
    _write_constant_wfdb_record(tmp_path, "A0001", 1.0, "164889003")
    _write_constant_wfdb_record(tmp_path, "A0002", 2.0, "426177001")
    _wfdb_rdrecord_with_injected_fault(monkeypatch, "A0002", np.nan, "nan")

    spec = DatasetSpec(name="fake", root=tmp_path, patient_ids_available=False, native_fs=500)
    with pytest.raises(ValueError, match="fake") as exc_info:
        load_challenge(spec, fs_out=100, seconds=10)   # 1/2 = 50% > 1% threshold
    msg = str(exc_info.value)
    assert "1/2" in msg
    assert "50" in msg


def test_load_challenge_below_threshold_non_finite_drop_is_logged(tmp_path, monkeypatch, caplog):
    """Below the drop threshold, the drop is logged at INFO level (dataset,
    count, sample record ids) so it is visible and reproducible."""
    import ecgcontam.datasets.registry as registry_mod
    monkeypatch.setattr(registry_mod, "_NON_FINITE_DROP_THRESHOLD", 0.5)

    _write_constant_wfdb_record(tmp_path, "A0001", 1.0, "164889003")
    _write_constant_wfdb_record(tmp_path, "A0002", 2.0, "426177001")
    _write_constant_wfdb_record(tmp_path, "A0003", 3.0, "164889003")
    _write_constant_wfdb_record(tmp_path, "A0004", 4.0, "426177001")
    _wfdb_rdrecord_with_injected_fault(monkeypatch, "A0004", np.nan, "nan")

    spec = DatasetSpec(name="fake", root=tmp_path, patient_ids_available=False, native_fs=500)
    with caplog.at_level("INFO", logger="ecgcontam.datasets.registry"):
        batch = load_challenge(spec, fs_out=100, seconds=10)

    assert batch.signals.shape[0] == 3
    assert "dropping 1/4" in caplog.text
    assert "fake" in caplog.text
    assert "A0004" in caplog.text


def test_load_challenge_fully_finite_batch_has_no_drops(fake_challenge_record):
    """A fully-finite batch is unaffected by the R26a guard -- same
    behaviour as before it existed."""
    spec = DatasetSpec(name="fake", root=fake_challenge_record,
                       patient_ids_available=False, native_fs=500)
    batch = load_challenge(spec, fs_out=100, seconds=10)
    assert batch.signals.shape[0] == 1
    assert np.isfinite(batch.signals).all()


def test_load_code15_drops_record_with_nan_sample_and_stays_aligned(tmp_path, monkeypatch):
    """Same guard, wired through the OTHER loader (CODE-15%), whose
    signal/label/patient_id alignment already has its own regression history
    (Controller Ruling R5) -- the non-finite drop must not reintroduce that
    class of bug."""
    import h5py
    import pandas as pd

    import ecgcontam.datasets.registry as registry_mod
    from ecgcontam.datasets.code15 import load_code15
    monkeypatch.setattr(registry_mod, "_NON_FINITE_DROP_THRESHOLD", 0.5)

    with h5py.File(tmp_path / "part0.hdf5", "w") as fh:
        fh.create_dataset("exam_id", data=np.array([7, 8]))
        tracings = np.stack([
            np.full((4096, 12), 1.0, dtype="f4"),
            np.full((4096, 12), 2.0, dtype="f4"),
        ])
        # A sample near the very start/end of the raw signal gets trimmed
        # away by prepare()'s center_crop (400 Hz, 4096 raw samples -> 100 Hz
        # resampled -> 1000 of 1024 samples kept, dropping ~12 off each
        # edge) before it would ever reach the finite check -- placing the
        # fault mid-signal is what makes it survive resampling AND cropping,
        # matching how a real mid-record dropout actually poisons the
        # prepared signal.
        tracings[1, 2048, 0] = np.nan   # exam 8 gets a single NaN sample
        fh.create_dataset("tracings", data=tracings)
    pd.DataFrame({
        "exam_id": [7, 8], "patient_id": [100, 200], "trace_file": ["part0.hdf5"] * 2,
        "1dAVb": [1, 0], "RBBB": [0, 0], "LBBB": [0, 0],
        "SB": [0, 1], "AF": [0, 0], "ST": [0, 0],
    }).to_csv(tmp_path / "exams.csv", index=False)

    spec = DatasetSpec("code15", tmp_path, patient_ids_available=True, native_fs=400)
    batch = load_code15(spec, fs_out=100, seconds=10)

    assert batch.signals.shape[0] == 1
    assert np.isfinite(batch.signals).all()
    assert np.median(batch.signals[0]) == pytest.approx(1.0, abs=1e-3)
    assert batch.patient_ids[0] == "code15:100"
    assert batch.labels[0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # 1dAVb, exam 7's label
