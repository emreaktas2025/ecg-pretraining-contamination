"""Tests for Controller Ruling R24: ecgcontam.datasets.registry.DATASETS
must resolve its root against $ECGCONTAM_DATA at ACCESS time, not freeze it
at import time, and must fail with a clear, specific error naming the
variable when it is unset -- never silently resolve a wrong/nonexistent
default the way the old hardcoded `SCRATCH = Path("/scratch/<lab>/ecgcontam")`
constant did.
"""
import pathlib

import numpy as np
import pytest

from ecgcontam.datasets.registry import (
    DATA_ENV_VAR,
    DATASETS,
    DatasetSpec,
    data_root,
    drop_non_finite_records,
)

# "sph" is registered (loadable) but deliberately absent from the E2/E3/E4
# drivers' pinned dataset lists -- it is the post-hoc replication corpus.
ALL_NAMES = {"ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia",
             "code15", "sph"}


def test_data_root_raises_a_named_error_when_unset(monkeypatch):
    monkeypatch.delenv(DATA_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=DATA_ENV_VAR):
        data_root()


def test_data_root_resolves_to_the_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    assert data_root() == tmp_path


def test_dataset_access_raises_the_same_named_error_when_unset(monkeypatch):
    monkeypatch.delenv(DATA_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=DATA_ENV_VAR):
        _ = DATASETS["ptbxl"]


def test_dataset_names_are_enumerable_without_the_env_var_set(monkeypatch):
    """Knowing WHICH datasets exist (sorted(DATASETS)/set(DATASETS)) must not
    require ECGCONTAM_DATA -- only resolving a root does.
    extract_embeddings.py's argparse `choices=sorted(DATASETS)` depends on
    this at parse time, before any dataset is actually used, and
    verify_staging.py depends on it to enumerate every name even when
    the variable turns out to be unset."""
    monkeypatch.delenv(DATA_ENV_VAR, raising=False)
    assert set(DATASETS) == ALL_NAMES
    assert sorted(DATASETS) == sorted(ALL_NAMES)
    assert len(DATASETS) == 8


def test_setting_the_env_var_changes_where_datasets_points_after_import(monkeypatch, tmp_path):
    """The regression that matters (Controller Ruling R24): DATASETS must
    read $ECGCONTAM_DATA at ACCESS time, not freeze it at import time.
    ecgcontam.datasets.registry is already imported by the time this test
    runs (module import is cached) -- if root resolution were frozen at
    import (e.g. DATASETS rebuilt as a plain dict computed once, reading
    data_root() a single time at module load), changing the env var here
    between the two calls below would have no effect on the second one, and
    this test would fail."""
    root_a = tmp_path / "a"
    monkeypatch.setenv(DATA_ENV_VAR, str(root_a))
    assert DATASETS["ptbxl"].root == root_a / "challenge2021" / "ptbxl"

    root_b = tmp_path / "b"
    monkeypatch.setenv(DATA_ENV_VAR, str(root_b))
    assert DATASETS["ptbxl"].root == root_b / "challenge2021" / "ptbxl"
    assert DATASETS["code15"].root == root_b / "code15"
    # And root_a's resolution from the first call must not have "stuck" --
    # confirms nothing cached the first Path.
    assert DATASETS["ptbxl"].root != root_a / "challenge2021" / "ptbxl"


def test_all_seven_datasets_resolve_under_the_env_var_root(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    expected_fragments = {
        "ptbxl": "challenge2021/ptbxl", "cpsc": "challenge2021/cpsc",
        "cpsc_extra": "challenge2021/cpsc_extra", "chapman": "challenge2021/chapman",
        "ningbo": "challenge2021/ningbo", "georgia": "challenge2021/georgia",
        "code15": "code15",
    }
    for name, fragment in expected_fragments.items():
        assert DATASETS[name].root == tmp_path / pathlib.Path(fragment)


def test_dataset_spec_fields_are_unchanged_by_r24(monkeypatch, tmp_path):
    """R24 only changes root resolution timing -- patient_ids_available and
    native_fs are reviewed/frozen and must be untouched."""
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    assert DATASETS["ptbxl"].patient_ids_available is True
    assert DATASETS["ptbxl"].native_fs == 500
    assert DATASETS["code15"].patient_ids_available is True
    assert DATASETS["code15"].native_fs == 400
    for name in ["cpsc", "cpsc_extra", "chapman", "ningbo", "georgia"]:
        assert DATASETS[name].patient_ids_available is False
        assert DATASETS[name].native_fs == 500


def test_unknown_dataset_name_raises_key_error_without_needing_the_env_var(monkeypatch):
    monkeypatch.delenv(DATA_ENV_VAR, raising=False)
    with pytest.raises(KeyError):
        DATASETS["not_a_real_dataset"]


def test_datasets_is_a_mapping_supporting_dict_like_access(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    assert "ptbxl" in DATASETS
    assert "not_a_real_dataset" not in DATASETS
    assert set(DATASETS.keys()) == set(DATASETS)
    assert isinstance(DATASETS["ptbxl"], DatasetSpec)


# --- Controller Ruling R26a: drop_non_finite_records -----------------------
#
# `drop_non_finite_records` is the shared guard both `load_challenge` and
# `load_code15` call before stacking their final Batch -- these tests hit it
# directly (no WFDB/HDF5 fixtures needed) for exhaustive coverage of the
# drop/threshold/logging behaviour; tests/test_datasets.py separately covers
# it wired end-to-end through the real loaders.

def _sig(value: float) -> np.ndarray:
    return np.full((12, 10), float(value), dtype=np.float32)


def _finite_batch(n: int):
    """`n` distinct, index-identifiable finite records -- record `i` has
    constant signal value `i`, label `f"label_{i}"`, patient id `f"pid_{i}"`,
    and record id `f"rec_{i}"`."""
    signals = [_sig(i) for i in range(n)]
    labels = [f"label_{i}" for i in range(n)]
    pids = [f"pid_{i}" for i in range(n)]
    record_ids = [f"rec_{i}" for i in range(n)]
    return signals, labels, pids, record_ids


def test_drop_non_finite_records_drops_nan_row_and_keeps_survivors_aligned():
    # 200 records, exactly one non-finite -- 0.5%, comfortably under the
    # real 1% threshold, so this test exercises the DROP+ALIGNMENT behaviour
    # without needing to touch the threshold at all.
    signals, labels, pids, record_ids = _finite_batch(200)
    bad_idx = 87
    signals[bad_idx] = signals[bad_idx].copy()
    signals[bad_idx][0, 0] = np.nan

    kept_signals, kept_labels, kept_pids = drop_non_finite_records(
        signals, labels, pids, record_ids, "fake_dataset")

    assert len(kept_signals) == 199
    # Survivors keep their ORIGINAL pairing -- e.g. rec_0's signal (constant
    # 0.0) still pairs with label_0/pid_0, not just the right count or the
    # right multiset. Check the two records flanking the dropped one.
    assert np.array_equal(kept_signals[bad_idx - 1], signals[bad_idx - 1])
    assert kept_labels[bad_idx - 1] == f"label_{bad_idx - 1}"
    assert kept_pids[bad_idx - 1] == f"pid_{bad_idx - 1}"
    # bad_idx itself must be gone: position bad_idx in the survivors list is
    # now what used to be at bad_idx + 1.
    assert kept_labels[bad_idx] == f"label_{bad_idx + 1}"
    assert kept_pids[bad_idx] == f"pid_{bad_idx + 1}"
    assert np.array_equal(kept_signals[bad_idx], signals[bad_idx + 1])
    assert f"label_{bad_idx}" not in kept_labels


def test_drop_non_finite_records_drops_inf_row_too():
    """Do not check only for NaN -- Inf is just as unusable downstream."""
    signals, labels, pids, record_ids = _finite_batch(200)
    bad_idx = 42
    signals[bad_idx] = signals[bad_idx].copy()
    signals[bad_idx][3, 5] = np.inf

    kept_signals, kept_labels, kept_pids = drop_non_finite_records(
        signals, labels, pids, record_ids, "fake_dataset")

    assert len(kept_signals) == 199
    assert f"label_{bad_idx}" not in kept_labels
    assert f"pid_{bad_idx}" not in kept_pids
    assert kept_labels[bad_idx] == f"label_{bad_idx + 1}"   # survivors shift up by one
    assert np.array_equal(kept_signals[bad_idx], signals[bad_idx + 1])


def test_drop_non_finite_records_raises_over_threshold_naming_dataset_and_fraction():
    """1/2 = 50% is far past the 1% threshold -- the signature of a
    wholesale failure, not a handful of legitimately corrupted samples."""
    signals = [_sig(1.0), _sig(2.0)]
    signals[1] = signals[1].copy()
    signals[1][0, 0] = np.nan
    labels, pids, record_ids = ["a", "b"], ["pa", "pb"], ["ra", "rb"]

    with pytest.raises(ValueError, match="fake_dataset") as exc_info:
        drop_non_finite_records(signals, labels, pids, record_ids, "fake_dataset")
    msg = str(exc_info.value)
    assert "1/2" in msg
    assert "50" in msg   # the fraction is named, not just "some records failed"


def test_drop_non_finite_records_below_threshold_is_logged(monkeypatch, caplog):
    """Below the drop threshold, dropped records are logged at INFO level
    (dataset, count, and the specific record ids) so the drop is visible and
    reproducible rather than invisible."""
    import ecgcontam.datasets.registry as registry_mod
    # Patch the threshold up so this small fixture's drop fraction (1/4 =
    # 25%) stays "below threshold" without needing ~100 synthetic records --
    # the real 1% threshold is exercised directly by the raise-path test above.
    monkeypatch.setattr(registry_mod, "_NON_FINITE_DROP_THRESHOLD", 0.5)

    signals = [_sig(1.0), _sig(2.0), _sig(3.0), _sig(4.0)]
    signals[3] = signals[3].copy()
    signals[3][0, 0] = np.nan
    labels = ["a", "b", "c", "d"]
    pids = ["pa", "pb", "pc", "pd"]
    record_ids = ["ra", "rb", "rc", "rd"]

    with caplog.at_level("INFO", logger="ecgcontam.datasets.registry"):
        kept_signals, _kept_labels, _kept_pids = drop_non_finite_records(
            signals, labels, pids, record_ids, "fake_dataset")

    assert len(kept_signals) == 3   # the non-finite record was dropped, not kept
    assert "dropping 1/4" in caplog.text
    assert "fake_dataset" in caplog.text
    assert "rd" in caplog.text      # the specific dropped record id is named


def test_drop_non_finite_records_leaves_fully_finite_batch_unaffected():
    """A fully-finite batch is unaffected -- no records dropped, no
    behaviour change. Checked by identity, not just equality: a mutant that
    rebuilds equal-but-new lists on the no-op path would still pass an
    equality check, but this fixture's whole point is that nothing about a
    clean batch should be touched at all."""
    signals = [_sig(1.0), _sig(2.0), _sig(3.0)]
    labels, pids, record_ids = ["a", "b", "c"], ["pa", "pb", "pc"], ["ra", "rb", "rc"]

    kept_signals, kept_labels, kept_pids = drop_non_finite_records(
        signals, labels, pids, record_ids, "fake_dataset")

    assert kept_signals is signals
    assert kept_labels is labels
    assert kept_pids is pids
