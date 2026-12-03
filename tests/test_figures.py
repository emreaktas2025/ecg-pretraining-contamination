"""Protects: the figures render from the saved result files."""
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

_SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "make_figures.py"


def _load_make_figures(tmp_path, monkeypatch):
    """Import make_figures.py fresh, after chdir-ing into ``tmp_path`` (its
    module-level ``OUT = results_root() / "figures"`` is resolved at import
    time, relative to cwd -- see ``ecgcontam.paths``)."""
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("make_figures", _SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_figures_render_from_result_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e2/probes.json").write_text(json.dumps({
        "baselines": {"ptbxl": 0.9},
        "models": {"ecg_fm": {"in_corpus": {"ptbxl": 0.05},
                              "held_out": {"code15": 0.01}, "gap": 0.04}}}))
    (tmp_path / "results/e3/identity.json").write_text(json.dumps([
        {"model": "ecg_fm", "pair": "ptbxl|code15", "identity_auroc": 0.99},
        {"model": "ecg_fm", "dataset": "ptbxl", "diagnosis_auroc": 0.82}]))
    script = pathlib.Path(__file__).parent.parent / "scripts/make_figures.py"
    subprocess.run([sys.executable, str(script)], check=True)
    fig1 = tmp_path / "results/figures/figure1.pdf"
    fig2 = tmp_path / "results/figures/figure2.pdf"
    assert fig1.exists()
    assert fig2.exists()
    # A real rendered PDF, not an empty stub -- catches a script that creates
    # the file but silently fails to draw anything into it.
    assert fig1.stat().st_size > 500
    assert fig2.stat().st_size > 500


# --- R20: figure2 must not crash on a legitimately null diagnosis cell ------


def test_finite_cells_drops_null_and_counts_them(tmp_path, monkeypatch):
    module = _load_make_figures(tmp_path, monkeypatch)
    rows = [{"diagnosis_auroc": 0.8}, {"diagnosis_auroc": None},
            {"diagnosis_auroc": 0.6}, {"other_key": 1.0}]

    values, excluded = module._finite_cells(rows, "diagnosis_auroc")

    assert values == [0.8, 0.6]
    assert excluded == 1                       # the null cell, not the missing key


def _load_paper_figures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "make_paper_figures.py"
    spec = importlib.util.spec_from_file_location("make_paper_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _probes_with_baselines(gap=0.0066, lo=0.0010, hi=0.0129):
    return json.dumps({
        "baselines": {"ecg_fm": {
            "cpsc_extra": {"macro": 0.8833}, "georgia": {"macro": 0.9666},
            "ptbxl": {"macro": 0.9849}, "code15": {"macro": 0.9902}}},
        "models": {"ecg_fm": {
            "in_corpus": {"cpsc_extra": 0.0374, "georgia": 0.0042, "ptbxl": -0.0019},
            "held_out": {"code15": -0.0018},
            "gap": gap,
            "ci": {"point": gap, "lo": lo, "hi": hi, "covers_zero": lo <= 0 <= hi}}}})


def test_ceiling_figure_renders(tmp_path, monkeypatch):
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e2/probes_xresnet1d101.json").write_text(_probes_with_baselines())
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.ceiling()
    assert (tmp_path / "results/figures/ceiling.pdf").exists()


def test_gaps_figure_renders_with_only_some_cells(tmp_path, monkeypatch):
    """The four cells arrive hours apart; the figure must draw what exists."""
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e2/probes.json").write_text(_probes_with_baselines(0.0737, 0.0681, 0.0799))
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.gaps()
    assert (tmp_path / "results/figures/gaps.pdf").exists()


def test_gaps_refuses_when_no_cell_exists(tmp_path, monkeypatch):
    (tmp_path / "results/e2").mkdir(parents=True)
    mod = _load_paper_figures(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        mod.gaps()


