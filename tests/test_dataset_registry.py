"""Tests for Controller Ruling R24: ecgcontam.datasets.registry.DATASETS
must resolve its root against $ECGCONTAM_DATA at ACCESS time, not freeze it
at import time, and must fail with a clear, specific error naming the
variable when it is unset -- never silently resolve a wrong/nonexistent
default the way the old hardcoded `SCRATCH = Path("/scratch/<lab>/ecgcontam")`
constant did.
"""
import pathlib

import pytest

from ecgcontam.datasets.registry import DATA_ENV_VAR, DATASETS, DatasetSpec, data_root

ALL_NAMES = {"ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia", "code15"}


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
    verify_staging.py depends on it to enumerate all seven names even when
    the variable turns out to be unset."""
    monkeypatch.delenv(DATA_ENV_VAR, raising=False)
    assert set(DATASETS) == ALL_NAMES
    assert sorted(DATASETS) == sorted(ALL_NAMES)
    assert len(DATASETS) == 7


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
