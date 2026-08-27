"""A NaN must never reach the paper's headline number, on disk or on a figure.

Spec section 3.2 retains all-negative records, so a dataset that is all-negative
for every class is a real possibility. It yields a NaN macro AUROC -> a NaN
advantage -> a NaN contamination_gap. Before this guard existed, ``json.dumps``
wrote that as a bare ``NaN`` token (invalid JSON per RFC 8259) and ``figure1``
rendered it without complaint -- a silently missing point on the one figure the
paper's claim rests on.
"""
import json
import math
import pathlib
import subprocess
import sys

import pytest

from ecgcontam.serialize import (
    NonFiniteValueError,
    dumps,
    loads,
    nullify_non_finite,
    read_json,
    write_json,
)
from ecgcontam.stats.estimand import contamination_gap


def test_stdlib_json_really_does_emit_a_bare_nan_token():
    """Pins the failure mode this module exists to prevent, so the test suite
    documents WHY write_json is not just json.dumps."""
    emitted = json.dumps({"gap": float("nan")})
    assert emitted == '{"gap": NaN}'          # not valid JSON; RFC 8259 has no NaN
    # ...and the stdlib reads it straight back without complaining, which is
    # how a NaN headline survived all the way to the figure.
    assert math.isnan(json.loads(emitted)["gap"])


def test_dumps_refuses_nan():
    with pytest.raises(NonFiniteValueError, match="non-finite"):
        dumps({"models": {"ecg_fm": {"gap": float("nan")}}})


def test_dumps_refuses_infinity():
    with pytest.raises(NonFiniteValueError):
        dumps({"gap": math.inf})


def test_dumps_names_the_path_to_the_offending_value():
    with pytest.raises(NonFiniteValueError, match=r"models\.ecg_fm\.gap"):
        dumps({"models": {"ecg_fm": {"gap": float("nan")}}})


def test_dumps_finds_a_nan_nested_inside_a_list():
    with pytest.raises(NonFiniteValueError, match=r"rows\[1\]\.real"):
        dumps({"rows": [{"real": 0.8}, {"real": float("nan")}]})


def test_write_json_refuses_and_writes_nothing_readable(tmp_path):
    path = tmp_path / "probes.json"
    with pytest.raises(NonFiniteValueError):
        write_json(path, {"gap": float("nan")})
    assert not path.exists()


def test_nullify_non_finite_writes_valid_json_null_not_a_nan_token(tmp_path):
    """The E4 appendix path: an unscorable control cell is a legitimate
    outcome, so the CALLER nullifies it and it becomes JSON ``null`` -- valid
    JSON -- never ``NaN``. The writer itself stays strict."""
    path = tmp_path / "controls.json"
    write_json(path, nullify_non_finite(
        {"rows": [{"real": float("nan"), "permuted": 0.5}]}))
    text = path.read_text()
    assert "NaN" not in text
    assert json.loads(text)["rows"][0]["real"] is None


def test_nullify_non_finite_leaves_finite_values_untouched():
    assert nullify_non_finite({"a": [0.5, float("inf")], "b": {"c": 1}}) == \
           {"a": [0.5, None], "b": {"c": 1}}


def test_the_writer_has_no_flag_that_could_hide_a_nan_headline():
    """Nullifying is a call-site decision, never something write_json can be
    asked to do wholesale -- otherwise one flag would silently turn a broken
    headline into a plausible-looking `null`."""
    import inspect

    from ecgcontam import serialize

    assert "null_for_nan" not in inspect.signature(serialize.write_json).parameters
    assert "null_for_nan" not in inspect.signature(serialize.dumps).parameters


def test_read_json_rejects_a_legacy_file_containing_nan(tmp_path):
    path = tmp_path / "probes.json"
    path.write_text('{"models": {"ecg_fm": {"gap": NaN}}}')
    with pytest.raises(NonFiniteValueError):
        read_json(path)


def test_loads_still_reads_ordinary_json():
    assert loads('{"gap": 0.15}') == {"gap": 0.15}


def test_round_trip_of_a_finite_result(tmp_path):
    payload = {"baselines": {"ptbxl": {"AF": 0.8, "macro": 0.8}},
               "models": {"ecg_fm": {"gap": 0.15}}}
    path = tmp_path / "probes.json"
    write_json(path, payload)
    assert read_json(path) == payload


def test_contamination_gap_raises_on_a_nan_advantage():
    """The first line of defence: the guard at the point the estimand is
    assembled, before anything is serialized."""
    with pytest.raises(ValueError, match="non-finite advantage"):
        contamination_gap({"ptbxl": float("nan")}, {"code15": 0.02})


def test_contamination_gap_raises_on_a_nan_in_the_held_out_arm():
    with pytest.raises(ValueError, match="held_out"):
        contamination_gap({"ptbxl": 0.10}, {"code15": float("nan")})


def test_contamination_gap_still_returns_finite_gaps():
    assert contamination_gap({"ptbxl": 0.10}, {"code15": 0.02}) == pytest.approx(0.08)


def test_figure1_refuses_a_probes_json_containing_nan(tmp_path, monkeypatch):
    """End-to-end: the plotting driver must fail loudly rather than render a
    NaN headline as an absent point."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e2/probes.json").write_text(
        '{"baselines": {"ptbxl": 0.9}, "models": {"ecg_fm": '
        '{"in_corpus": {"ptbxl": NaN}, "held_out": {"code15": 0.01}, "gap": NaN}}}')
    (tmp_path / "results/e3/identity.json").write_text("[]")

    script = pathlib.Path(__file__).parent.parent / "scripts/make_figures.py"
    proc = subprocess.run([sys.executable, str(script)],
                          capture_output=True, text=True, check=False)

    assert proc.returncode != 0, "figure1 rendered a NaN headline without complaint"
    assert "NonFiniteValueError" in proc.stderr
    assert not (tmp_path / "results/figures/figure1.pdf").exists()
