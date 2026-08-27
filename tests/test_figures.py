import json
import pathlib
import subprocess
import sys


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
