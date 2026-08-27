"""Pure-logic tests for scripts/code15_shards.py, the single source of truth
`stage_code15.sh` and `verify_staging.py` both read shard identity and
expected exam counts from (Controller Ruling R23). Pinning this in Python
means the shard-count default and the per-shard expected-count arithmetic
are tested directly, rather than only via text assertions on the shell
script that consumes them.
"""
import importlib.util
import pathlib

import pytest

_SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "code15_shards.py"
_spec = importlib.util.spec_from_file_location("code15_shards", _SCRIPT_PATH)
code15_shards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(code15_shards)


def test_default_is_six_per_r23():
    assert code15_shards.DEFAULT_N_SHARDS == 6


def test_total_shards_is_eighteen():
    assert code15_shards.TOTAL_SHARDS == 18
    assert code15_shards.LAST_SHARD_INDEX == 17


def test_shard_indices_is_a_prefix():
    assert code15_shards.shard_indices(6) == [0, 1, 2, 3, 4, 5]
    assert code15_shards.shard_indices(1) == [0]
    assert code15_shards.shard_indices(18) == list(range(18))


@pytest.mark.parametrize("n", [0, -1, 19, 100])
def test_shard_indices_rejects_out_of_range(n):
    with pytest.raises(ValueError, match="n_shards"):
        code15_shards.shard_indices(n)


def test_expected_exam_count_full_shards_are_20000():
    for i in range(17):
        assert code15_shards.expected_exam_count(i) == 20_000


def test_expected_exam_count_last_shard_is_the_measured_remainder():
    assert code15_shards.expected_exam_count(17) == 5_779


def test_expected_exam_count_rejects_out_of_range_index():
    with pytest.raises(ValueError):
        code15_shards.expected_exam_count(18)
    with pytest.raises(ValueError):
        code15_shards.expected_exam_count(-1)


def test_expected_total_exams_for_default_six_shards():
    """The default (parts 0-5) are all full 20,000-exam shards -- exactly
    120,000 exams, matching R23's documented ballpark."""
    assert code15_shards.expected_total_exams(6) == 120_000


def test_expected_total_exams_for_all_eighteen_matches_measured_corpus_size():
    """345,779 measured total exams across all 18 shards."""
    assert code15_shards.expected_total_exams(18) == 345_779
    assert code15_shards.FULL_CORPUS_EXAM_COUNT == 345_779


def test_shard_filename_and_zip_filename_naming():
    assert code15_shards.shard_filename(13) == "exams_part13.hdf5"
    assert code15_shards.zip_filename(0) == "exams_part0.zip"


def test_manifest_shape_matches_shard_indices_and_expected_counts():
    rows = code15_shards.manifest(3)
    assert [r["index"] for r in rows] == [0, 1, 2]
    assert all(r["expected_exams"] == 20_000 for r in rows)
    assert rows[0]["hdf5"] == "exams_part0.hdf5"
    assert rows[0]["zip"] == "exams_part0.zip"


def test_manifest_includes_the_short_last_shard_when_requested():
    rows = code15_shards.manifest(18)
    assert rows[-1]["index"] == 17
    assert rows[-1]["expected_exams"] == 5_779


def test_cli_tsv_output(capsys):
    import sys as _sys
    old_argv = _sys.argv
    try:
        _sys.argv = ["code15_shards.py", "--n-shards", "2"]
        code15_shards.main()
    finally:
        _sys.argv = old_argv
    out = capsys.readouterr().out.strip().splitlines()
    assert out[0] == "0\texams_part0.hdf5\texams_part0.zip\t20000"
    assert out[1] == "1\texams_part1.hdf5\texams_part1.zip\t20000"


def test_cli_total_only(capsys):
    import sys as _sys
    old_argv = _sys.argv
    try:
        _sys.argv = ["code15_shards.py", "--n-shards", "6", "--total-only"]
        code15_shards.main()
    finally:
        _sys.argv = old_argv
    assert capsys.readouterr().out.strip() == "120000"
