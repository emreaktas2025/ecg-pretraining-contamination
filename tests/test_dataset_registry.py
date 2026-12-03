"""Protects: dataset paths, and dropping non-finite records without misaligning labels."""
import pathlib

import numpy as np
import pytest

from ecgcontam.datasets.registry import (
    DATA_ENV_VAR,
    DATASETS,
    drop_non_finite_records,
)

# "sph" is registered (loadable) but deliberately absent from the E2/E3/E4
# drivers' pinned dataset lists -- it is the post-hoc replication corpus.
ALL_NAMES = {"ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia",
             "code15", "sph"}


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


