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

def test_figure2_renders_with_a_null_diagnosis_cell(tmp_path, monkeypatch):
    """``run_identity.py`` deliberately writes a ``null`` diagnosis cell (via
    ``serialize.nullify_non_finite``) for a dataset/class combination no arm
    could score -- that is a legitimate outcome, not a broken result. Figure
    2 must not crash on it (the reported bug: ``TypeError: unsupported
    operand type(s) for +: 'NoneType' and 'float'``); it must drop the null
    cell and keep going."""
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e3/identity.json").write_text(json.dumps([
        {"model": "ecg_fm", "pair": "ptbxl|code15", "identity_auroc": 0.9},
        {"model": "ecg_fm", "dataset": "ptbxl", "diagnosis_auroc": 0.8},
        {"model": "ecg_fm", "dataset": "cpsc", "diagnosis_auroc": 0.7},
        {"model": "ecg_fm", "dataset": "code15", "diagnosis_auroc": None},
    ]))
    module = _load_make_figures(tmp_path, monkeypatch)

    module.figure2()

    fig2 = tmp_path / "results/figures/figure2.pdf"
    assert fig2.exists()
    assert fig2.stat().st_size > 500


def test_figure2_raises_when_the_diagnosis_arm_is_entirely_null(tmp_path, monkeypatch):
    """If every diagnosis cell is null, there is nothing to plot for that arm.
    That must raise loudly, not render an empty box -- an empty arm is not a
    figure."""
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e3/identity.json").write_text(json.dumps([
        {"model": "ecg_fm", "pair": "ptbxl|code15", "identity_auroc": 0.9},
        {"model": "ecg_fm", "dataset": "ptbxl", "diagnosis_auroc": None},
        {"model": "ecg_fm", "dataset": "code15", "diagnosis_auroc": None},
    ]))
    module = _load_make_figures(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="diagnosis_auroc"):
        module.figure2()

    assert not (tmp_path / "results/figures/figure2.pdf").exists()


def test_figure2_raises_when_the_identity_arm_is_entirely_null(tmp_path, monkeypatch):
    """Same guard, the other arm -- the check must not be diagnosis-only."""
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e3/identity.json").write_text(json.dumps([
        {"model": "ecg_fm", "pair": "ptbxl|code15", "identity_auroc": None},
        {"model": "ecg_fm", "dataset": "ptbxl", "diagnosis_auroc": 0.8},
    ]))
    module = _load_make_figures(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="identity_auroc"):
        module.figure2()


def test_finite_cells_drops_null_and_counts_them(tmp_path, monkeypatch):
    module = _load_make_figures(tmp_path, monkeypatch)
    rows = [{"diagnosis_auroc": 0.8}, {"diagnosis_auroc": None},
            {"diagnosis_auroc": 0.6}, {"other_key": 1.0}]

    values, excluded = module._finite_cells(rows, "diagnosis_auroc")

    assert values == [0.8, 0.6]
    assert excluded == 1                       # the null cell, not the missing key


def test_ylabel_reports_excluded_cells_honestly(tmp_path, monkeypatch):
    module = _load_make_figures(tmp_path, monkeypatch)

    assert "excluded" not in module._ylabel(0)
    assert "1 non-finite cell excluded" in module._ylabel(1)
    assert "3 non-finite cells excluded" in module._ylabel(3)


# ---------------------------------------------------------------------------
# Figure 3 -- the estimand under both comparators, real encoder vs placebo.
#
# Figure 1 plots per-dataset advantages from probes.json alone, so it can show
# neither the second comparator nor the placebo arm. Those are now the result:
# an untrained encoder reproduces +0.0552 of the original comparator's +0.0581,
# and the gap falls to +0.0068 once the comparator stops collapsing on ningbo.
# The claim lives in the 2x2, so there has to be a figure of the 2x2.
# ---------------------------------------------------------------------------

def _gap_file(gap, lo, hi):
    return json.dumps({"models": {"ecg_fm": {
        "in_corpus": {"ptbxl": 0.02}, "held_out": {"code15": 0.01},
        "gap": gap, "ci": {"point": gap, "lo": lo, "hi": hi,
                           "covers_zero": lo <= 0 <= hi}}}})


def _placebo_file(gap, lo, hi):
    return json.dumps({"placebo": {
        "in_corpus": {"ptbxl": 0.02}, "held_out": {"code15": 0.01},
        "gap": gap, "ci": {"point": gap, "lo": lo, "hi": hi,
                           "covers_zero": lo <= 0 <= hi}}})


def _write_all_four(tmp_path):
    (tmp_path / "results/e2").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/e4").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/e2/probes.json").write_text(_gap_file(0.0581, 0.0522, 0.0648))
    (tmp_path / "results/e2/probes_xresnet1d101.json").write_text(
        _gap_file(0.0068, 0.0007, 0.0130))
    (tmp_path / "results/e4/placebo.json").write_text(_placebo_file(0.0552, 0.0481, 0.0621))
    (tmp_path / "results/e4/placebo_xresnet1d101.json").write_text(
        _placebo_file(0.0010, -0.0040, 0.0060))


def test_figure3_renders_all_four_cells(tmp_path, monkeypatch):
    _write_all_four(tmp_path)
    module = _load_make_figures(tmp_path, monkeypatch)
    module.figure3()
    assert (tmp_path / "results/figures/figure3.pdf").exists()


def test_figure3_renders_with_the_strong_placebo_still_missing(tmp_path, monkeypatch):
    """The decisive cell arrives hours after the other three. The figure must
    draw what exists rather than refusing, so the partial state is inspectable
    while the job is still running."""
    _write_all_four(tmp_path)
    (tmp_path / "results/e4/placebo_xresnet1d101.json").unlink()
    module = _load_make_figures(tmp_path, monkeypatch)
    module.figure3()
    assert (tmp_path / "results/figures/figure3.pdf").exists()


def test_figure3_raises_when_no_cell_exists_at_all(tmp_path, monkeypatch):
    """An empty figure is worse than no figure: it looks like a result."""
    (tmp_path / "results/e2").mkdir(parents=True, exist_ok=True)
    module = _load_make_figures(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        module.figure3()
    assert not (tmp_path / "results/figures/figure3.pdf").exists()


# ---------------------------------------------------------------------------
# Figure 2 must be split by model.
#
# Pooling ecg_fm's and hubert_ecg's rows into one pair of boxes makes each box
# a distribution over TWO distinct embedding spaces, which the y-axis then
# labels "same embeddings". The two models' identity medians differ (0.9361 vs
# 0.8617), so the pooled box is a mixture, not a measurement.
# ---------------------------------------------------------------------------

def _identity_rows():
    rows = []
    for model, ident, diag in (("ecg_fm", 0.94, 0.98), ("hubert_ecg", 0.86, 0.92)):
        for i in range(3):
            rows.append({"model": model, "pair": f"a|b{i}", "pipeline": "pca50",
                         "identity_auroc": ident})
            rows.append({"model": model, "dataset": f"d{i}", "pipeline": "pca50",
                         "diagnosis_auroc": diag})
    return rows


def test_figure2_draws_one_panel_per_model(tmp_path, monkeypatch):
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e3/identity.json").write_text(json.dumps(_identity_rows()))
    module = _load_make_figures(tmp_path, monkeypatch)
    module.figure2()
    assert (tmp_path / "results/figures/figure2.pdf").exists()
    assert module._models_in(_identity_rows()) == ["ecg_fm", "hubert_ecg"]


def test_figure2_single_model_still_renders(tmp_path, monkeypatch):
    rows = [r for r in _identity_rows() if r["model"] == "ecg_fm"]
    (tmp_path / "results/e3").mkdir(parents=True)
    (tmp_path / "results/e3/identity.json").write_text(json.dumps(rows))
    module = _load_make_figures(tmp_path, monkeypatch)
    module.figure2()
    assert (tmp_path / "results/figures/figure2.pdf").exists()
    assert module._models_in(rows) == ["ecg_fm"]


# ---------------------------------------------------------------------------
# The submission figures (scripts/make_paper_figures.py).
# ---------------------------------------------------------------------------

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


def test_label_fraction_skips_rather_than_drawing_a_one_point_curve(tmp_path, monkeypatch, capsys):
    """A single full-label point is not a curve; drawing it would imply a trend
    measured across budgets that was never measured."""
    (tmp_path / "results/e2").mkdir(parents=True)
    (tmp_path / "results/e2/probes_xresnet1d101.json").write_text(_probes_with_baselines())
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.label_fraction()
    assert not (tmp_path / "results/figures/label_fraction.pdf").exists()


# ---------------------------------------------------------------------------
# The equal-budget sweep figure
#
# The primary low-label exhibit. Two things it must never do: draw a curve from
# one point, and put the full-label result ON that curve -- at full labels each
# dataset uses all of its own patients, which is the maximally unequal budget,
# so joining it would present a different experiment as a continuation of this
# one.
# ---------------------------------------------------------------------------

def _write_budget_pair(root, n, real_gap, plac_gap):
    (root / "results/e2").mkdir(parents=True, exist_ok=True)
    (root / "results/e4").mkdir(parents=True, exist_ok=True)
    (root / f"results/e2/probes_xresnet1d101_n{n}.json").write_text(
        _probes_with_baselines(real_gap, real_gap - 0.01, real_gap + 0.01))
    (root / f"results/e4/placebo_xresnet1d101_n{n}.json").write_text(
        _placebo_file(plac_gap, plac_gap - 0.01, plac_gap + 0.01))


def test_label_budget_renders_once_two_budgets_have_landed(tmp_path, monkeypatch):
    _write_budget_pair(tmp_path, 100, 0.030, 0.004)
    _write_budget_pair(tmp_path, 300, 0.018, 0.003)
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.label_budget()
    assert (tmp_path / "results/figures/label_budget.pdf").exists()


def test_label_budget_skips_rather_than_drawing_a_one_point_curve(
        tmp_path, monkeypatch):
    _write_budget_pair(tmp_path, 100, 0.030, 0.004)
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.label_budget()
    assert not (tmp_path / "results/figures/label_budget.pdf").exists()


def test_label_budget_renders_without_the_full_label_reference(
        tmp_path, monkeypatch):
    """The detached full-label marker is optional chrome; its absence must not
    stop the equal-budget curve from being drawn."""
    _write_budget_pair(tmp_path, 100, 0.030, 0.004)
    _write_budget_pair(tmp_path, 300, 0.018, 0.003)
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.label_budget()
    assert (tmp_path / "results/figures/label_budget.pdf").exists()


def test_label_fraction_requires_both_arms_not_just_the_real_one(
        tmp_path, monkeypatch):
    """The secondary fraction figure is size-confounded, so its levels mean
    nothing without the placebo that absorbs the confound. Two real points and
    no placebo must not draw."""
    (tmp_path / "results/e2").mkdir(parents=True)
    for tag, gap in (("01", -0.0367), ("05", -0.0180)):
        (tmp_path / f"results/e2/probes_xresnet1d101_lf{tag}.json").write_text(
            _probes_with_baselines(gap, gap - 0.01, gap + 0.01))
    mod = _load_paper_figures(tmp_path, monkeypatch)
    mod.label_fraction()
    assert not (tmp_path / "results/figures/label_fraction.pdf").exists()
