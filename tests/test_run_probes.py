"""Unit tests for the E2 driver's pure estimand-assembly logic.

results/embeddings and results/prepared do not exist on this machine (no
datasets, no cluster-built ecg_fm), so scripts/run_probes.py cannot be run
end-to-end here. What CAN be tested without any files on disk is
``assemble_model_result`` -- the exact partition-and-subtract logic that
turns per-dataset scores into the paper's headline number. A mutation that
inverts the in-corpus/held-out partition (e.g. swaps the ternary branches)
would silently flip the sign of the reported contamination gap; the tests
below pin exact dict membership and an exact gap value so that mutation
fails loudly instead.
"""
import importlib.util
import pathlib

import numpy as np
import pytest

from ecgcontam.corpora import CORPORA
from ecgcontam.labels import CLASSES

# scripts/ is not an importable package (no __init__.py, and pyproject.toml
# is out of scope to touch to add a pythonpath entry for it), so load
# run_probes.py directly from its file path instead of relying on sys.path.
_SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "run_probes.py"
_spec = importlib.util.spec_from_file_location("run_probes", _SCRIPT_PATH)
run_probes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_probes)

_first_available = run_probes._first_available
assemble_model_result = run_probes.assemble_model_result

NAN = float("nan")


def scores(**per_class: float) -> dict[str, float]:
    """A per-class AUROC dict of the shape probe_auroc/train_baseline return:
    every class present, unnamed classes NaN (degenerate/unscorable), plus the
    macro over whatever IS finite -- exactly how both arms build theirs."""
    out = {c: float(per_class.get(c, NAN)) for c in CLASSES}
    finite = [v for v in out.values() if np.isfinite(v)]
    out["macro"] = float(np.mean(finite)) if finite else NAN
    return out


def test_partition_puts_each_dataset_on_the_correct_side_for_ecg_fm():
    # ecg_fm (from corpora.CORPORA) pretrains on ptbxl and holds out code15.
    fm_scores = {"ptbxl": scores(AF=0.90), "code15": scores(AF=0.70)}
    baselines = {"ptbxl": scores(AF=0.80), "code15": scores(AF=0.75)}

    result = assemble_model_result("ecg_fm", ["ptbxl", "code15"], fm_scores, baselines)

    assert result["in_corpus"] == pytest.approx({"ptbxl": 0.10})
    assert result["held_out"] == pytest.approx({"code15": -0.05})
    assert "code15" not in result["in_corpus"]
    assert "ptbxl" not in result["held_out"]


def test_gap_is_mean_in_corpus_minus_mean_held_out_not_the_reverse():
    """Pins the exact estimand value and sign. If the in-corpus/held-out
    partition were inverted (a plausible single-token mutation: swapping
    which dict receives which value), this would compute
    mean(held_out) - mean(in_corpus) == -0.15 instead of +0.15 -- an exact
    assertion here, not just a sign check, so the mutant fails visibly."""
    fm_scores = {"ptbxl": scores(AF=0.90), "code15": scores(AF=0.70)}
    baselines = {"ptbxl": scores(AF=0.80), "code15": scores(AF=0.75)}

    result = assemble_model_result("ecg_fm", ["ptbxl", "code15"], fm_scores, baselines)

    assert result["gap"] == pytest.approx(0.15)


def test_partition_covers_multiple_in_corpus_and_held_out_datasets():
    datasets = ["ptbxl", "cpsc", "chapman", "code15"]
    fm_scores = {ds: scores(AF=0.8) for ds in datasets}
    baselines = {ds: scores(AF=v) for ds, v in
                 {"ptbxl": 0.7, "cpsc": 0.75, "chapman": 0.6, "code15": 0.79}.items()}

    result = assemble_model_result("ecg_fm", datasets, fm_scores, baselines)

    assert set(result["in_corpus"]) == {"ptbxl", "cpsc", "chapman"}
    assert set(result["held_out"]) == {"code15"}
    expected_gap = np.mean([0.1, 0.05, 0.2]) - np.mean([0.01])
    assert result["gap"] == pytest.approx(expected_gap)


def test_ecg_fm_and_hubert_ecg_agree_on_corpora_module_for_sanity():
    # Not a run_probes test per se -- just confirms the fixture models used
    # above actually exist in the E1 map this module partitions against.
    assert "ecg_fm" in CORPORA
    assert "ptbxl" in CORPORA["ecg_fm"]
    assert "code15" in CORPORA["ecg_fm"]


def test_first_available_raises_clear_error_when_no_model_directory_has_the_file(tmp_path):
    root = tmp_path / "embeddings"
    root.mkdir()
    (root / "some_model" / "ptbxl").mkdir(parents=True)
    # some_model/ptbxl exists but has no labels.npy in it.

    with pytest.raises(FileNotFoundError, match="ptbxl"):
        _first_available(root, "ptbxl", "labels.npy")


def test_first_available_finds_file_under_any_model_directory(tmp_path):
    root = tmp_path / "embeddings"
    model_dir = root / "hubert_ecg" / "ptbxl"
    model_dir.mkdir(parents=True)
    (model_dir / "labels.npy").write_bytes(b"not really an npy but presence is enough")

    found = _first_available(root, "ptbxl", "labels.npy")

    assert found == model_dir / "labels.npy"


def test_advantage_ignores_classes_only_one_arm_can_score():
    """The reviewer's scenario, exactly.

    1dAVb and RBBB score 0.80 in both arms. LBBB scores 0.60 in the probe's
    5-fold OOF predictions but is degenerate in the baseline's single 20%
    GroupShuffleSplit holdout, so the baseline reports NaN for it. The two arms
    are genuinely equivalent on every class both can score, so the advantage is
    exactly 0.

    Comparing macros instead gives mean(.80,.80,.60) - mean(.80,.80)
    = 0.7333 - 0.8000 = -0.0667, a deficit conjured entirely out of the two
    macros being built from different class sets. That value is asserted below
    so this test fails loudly if the macro-difference ever comes back.
    """
    fm = scores(**{"1dAVb": 0.80, "RBBB": 0.80, "LBBB": 0.60})
    baseline = scores(**{"1dAVb": 0.80, "RBBB": 0.80})

    # The bug being fixed, pinned so its magnitude is not lost:
    assert fm["macro"] - baseline["macro"] == pytest.approx(-0.0667, abs=1e-4)

    result = assemble_model_result(
        "ecg_fm", ["ptbxl", "code15"],
        {"ptbxl": fm, "code15": fm},
        {"ptbxl": baseline, "code15": baseline},
    )
    assert result["in_corpus"]["ptbxl"] == pytest.approx(0.0)
    assert result["held_out"]["code15"] == pytest.approx(0.0)
    assert result["gap"] == pytest.approx(0.0)


def test_advantage_is_the_mean_of_the_shared_classes_not_of_all_of_them():
    """Two shared classes with different advantages; a class the baseline
    cannot score must not dilute the mean."""
    fm = scores(**{"1dAVb": 0.90, "RBBB": 0.70, "LBBB": 0.99})
    baseline = scores(**{"1dAVb": 0.80, "RBBB": 0.80})

    result = assemble_model_result(
        "ecg_fm", ["ptbxl", "code15"],
        {"ptbxl": fm, "code15": fm}, {"ptbxl": baseline, "code15": baseline})

    # mean(+0.10, -0.10) == 0.0, with LBBB's 0.99 excluded entirely.
    assert result["in_corpus"]["ptbxl"] == pytest.approx(0.0)


def test_empty_class_intersection_is_an_error_not_a_zero():
    """No class scorable in both arms means the estimand is undefined for that
    dataset. Silently returning 0.0 would report 'no contamination'."""
    fm = scores(**{"1dAVb": 0.80})
    baseline = scores(RBBB=0.80)

    with pytest.raises(ValueError, match="scorable in both"):
        assemble_model_result("ecg_fm", ["ptbxl", "code15"],
                              {"ptbxl": fm, "code15": fm},
                              {"ptbxl": baseline, "code15": baseline})


def test_compute_baseline_predictions_stacks_seeds_without_pooling(tmp_path, monkeypatch):
    """R19 regression guard: ``compute_baseline_predictions`` must return each
    seed's own OOF matrix stacked along a leading seed axis -- NOT a single
    matrix pooled (elementwise-averaged) across seeds. An earlier version of
    this pipeline pooled the per-record predictions here before scoring one
    AUROC; that was reverted (see the function's docstring and
    ``scoring.mean_over_seeds_auroc``), and this test pins the un-pooled
    shape and per-seed values so pooling can't quietly come back.
    """
    _fabricate_tree(tmp_path, {"m": 40}, datasets=("ptbxl",), n=4)
    monkeypatch.setenv("ECGCONTAM_RESULTS", str(tmp_path))

    n = 4
    oof_seed0 = np.full((n, len(CLASSES)), np.nan)
    oof_seed0[0, 0] = 0.2
    oof_seed1 = np.full((n, len(CLASSES)), np.nan)
    oof_seed1[0, 0], oof_seed1[0, 1] = 0.8, 0.4
    oofs = [oof_seed0, oof_seed1]

    def spy_train_baseline(signals, labels, groups, seed=0, return_oof=False, **kwargs):
        scores_ = {**{c: 0.8 for c in CLASSES}, "macro": 0.8}
        return (scores_, oofs[seed])

    monkeypatch.setattr(run_probes, "train_baseline", spy_train_baseline)

    y = np.zeros((n, len(CLASSES)), np.float32)
    y[: n // 2, 0] = 1.0
    stacked = run_probes.compute_baseline_predictions(
        "m", "ptbxl", y, np.arange(n), seeds=2)

    assert stacked.shape == (2, n, len(CLASSES))
    # Each seed's own value survives untouched -- nothing averaged together.
    assert stacked[0, 0, 0] == pytest.approx(0.2)
    assert stacked[1, 0, 0] == pytest.approx(0.8)
    assert stacked[1, 0, 1] == pytest.approx(0.4)
    assert np.isnan(stacked[0, 1, 0])                   # seed 0 held out no more
    assert np.isnan(stacked[0, 0, 1])                   # seed 0 never touched class 1


# --- prepared signals are per-model, never "first available" -----------------

def _fabricate_tree(tmp_path, models_to_lengths, datasets=("ptbxl",), n=8):
    """Write a minimal <results>/{embeddings,prepared} tree.

    Each model gets prepared signals of a DIFFERENT time length, standing in for
    the real per-model resampling (`_load_batch` resamples to each model's
    native_fs/seconds: ECG-FM 500 Hz x 5 s = 2500 samples, HuBERT-ECG 100 Hz x
    5 s = 500). Labels and patient ids are identical across models, as on the
    real cluster.
    """
    emb, prep = tmp_path / "embeddings", tmp_path / "prepared"
    y = np.zeros((n, len(CLASSES)), np.float32)
    y[: n // 2, 0] = 1.0
    groups = np.arange(n)
    for model, t in models_to_lengths.items():
        for ds in datasets:
            d = emb / model / ds
            d.mkdir(parents=True)
            np.save(d / "embeddings.npy", np.zeros((n, 4), np.float32))
            np.save(d / "labels.npy", y)
            np.save(d / "patient_ids.npy", groups)
            pd = prep / model / ds
            pd.mkdir(parents=True)
            # value == t as well as length == t, so a swap is visible either way
            np.save(pd / "signals.npy", np.full((n, 12, t), float(t), np.float32))
    return tmp_path


def test_baseline_uses_the_models_own_prepared_signals(tmp_path, monkeypatch):
    """Regression test for the reviewer's finding.

    ``_first_available`` sorts model directories, so "aaa_model" wins over
    "zzz_model" every time. Asking for zzz_model's baseline must nonetheless
    load zzz_model's OWN prepared signals -- the old code silently trained on
    aaa_model's, which are at a different sampling rate and duration.
    """
    _fabricate_tree(tmp_path, {"aaa_model": 40, "zzz_model": 90})
    monkeypatch.setenv("ECGCONTAM_RESULTS", str(tmp_path))

    seen = []

    def spy_train_baseline(signals, labels, groups, seed=0, return_oof=False, **kwargs):
        seen.append(np.asarray(signals))
        scores_ = {**{c: 0.8 for c in CLASSES}, "macro": 0.8}
        oof = np.full((len(labels), len(CLASSES)), 0.5)
        return (scores_, oof) if return_oof else scores_

    monkeypatch.setattr(run_probes, "train_baseline", spy_train_baseline)

    n = 8
    y = np.zeros((n, len(CLASSES)), np.float32)
    y[: n // 2, 0] = 1.0
    run_probes.compute_baseline_predictions("zzz_model", "ptbxl", y, np.arange(n))

    assert seen, "train_baseline was never called"
    for sig in seen:
        assert sig.shape[-1] == 90, (
            f"baseline for zzz_model trained on {sig.shape[-1]}-sample signals; "
            "that is aaa_model's prepared array, taken by first-available")
        assert np.all(sig == 90.0)


def test_prepared_signals_path_is_model_scoped():
    assert run_probes.prepared_signals_path.__doc__  # documented, not incidental
    with pytest.raises(FileNotFoundError, match="Do NOT substitute"):
        run_probes.prepared_signals_path("no_such_model", "ptbxl")


def test_prepared_signals_error_names_the_command_that_writes_them(tmp_path, monkeypatch):
    monkeypatch.setenv("ECGCONTAM_RESULTS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--save-prepared"):
        run_probes.prepared_signals_path("hubert_ecg", "code15")


def test_labels_and_patient_ids_may_still_come_from_any_model_directory(tmp_path, monkeypatch):
    """The distinction the docstring now makes explicit: labels ARE
    model-independent, prepared signals are not."""
    _fabricate_tree(tmp_path, {"aaa_model": 40, "zzz_model": 90})
    monkeypatch.setenv("ECGCONTAM_RESULTS", str(tmp_path))

    from ecgcontam.paths import embeddings_root

    found = _first_available(embeddings_root(), "ptbxl", "labels.npy")
    assert found.parent.parent.name == "aaa_model"          # first-available is fine here
    a = np.load(embeddings_root() / "aaa_model" / "ptbxl" / "labels.npy")
    b = np.load(embeddings_root() / "zzz_model" / "ptbxl" / "labels.npy")
    assert np.array_equal(a, b)


# --- UNSTATED must never join the held-out arm ------------------------------

def test_unstated_dataset_raises_instead_of_joining_the_held_out_arm(monkeypatch):
    """The project's central rule, enforced at the partition.

    ``is_in_corpus`` returns False for UNSTATED as well as NEITHER, so the old
    ``adv_in if is_in_corpus(...) else adv_out`` put an unverified dataset in
    the held-out arm -- i.e. treated "we could not verify" as "not in corpus",
    the exact inversion this project exists to prevent. Latent today because
    the only E2-eligible model (ecg_fm) is fully stated; live the moment a
    third model is added.
    """
    from ecgcontam import corpora

    row = dict(corpora.CORPORA["ecg_fm"])
    row["code15"] = corpora.Overlap.NEITHER
    row["mimic_iv_ecg"] = corpora.Overlap.UNSTATED     # partially-unstated row
    monkeypatch.setitem(corpora.CORPORA, "partly_unstated", row)

    fm = scores(AF=0.90)
    baseline = scores(AF=0.80)
    datasets = ["ptbxl", "mimic_iv_ecg", "code15"]

    with pytest.raises(ValueError, match="UNSTATED"):
        assemble_model_result("partly_unstated", datasets,
                              dict.fromkeys(datasets, fm),
                              dict.fromkeys(datasets, baseline))


def test_unstated_error_names_the_model_and_dataset(monkeypatch):
    from ecgcontam import corpora

    row = dict(corpora.CORPORA["ecg_fm"])
    row["mimic_iv_ecg"] = corpora.Overlap.UNSTATED
    monkeypatch.setitem(corpora.CORPORA, "partly_unstated", row)

    with pytest.raises(ValueError, match=r"'partly_unstated'/'mimic_iv_ecg'"):
        assemble_model_result("partly_unstated", ["mimic_iv_ecg"],
                              {"mimic_iv_ecg": scores(AF=0.9)},
                              {"mimic_iv_ecg": scores(AF=0.8)})


def test_a_fully_stated_row_still_partitions_normally(monkeypatch):
    """The guard must not break the model the paper actually reports."""
    result = assemble_model_result(
        "ecg_fm", ["ptbxl", "code15"],
        {"ptbxl": scores(AF=0.90), "code15": scores(AF=0.70)},
        {"ptbxl": scores(AF=0.80), "code15": scores(AF=0.75)})
    assert set(result["in_corpus"]) == {"ptbxl"}
    assert set(result["held_out"]) == {"code15"}


# ---------------------------------------------------------------------------
# Leave-one-dataset-out sensitivity
#
# The primary estimand is a mean over in-corpus datasets, so a single dataset
# can carry it: ningbo's +0.2903 advantage against +0.003..+0.072 for the other
# five moved the reported gap from +0.0737 to +0.0140 when dropped. That is the
# first thing a referee will ask for, and reporting only the full-set number
# invites the reading that it was the only one computed.
# ---------------------------------------------------------------------------

leave_one_out_gaps = run_probes.leave_one_out_gaps


def test_leave_one_out_has_one_entry_per_in_corpus_dataset():
    adv_in = {"ptbxl": 0.02, "ningbo": 0.29, "chapman": 0.02}
    adv_out = {"code15": 0.016}
    assert set(leave_one_out_gaps(adv_in, adv_out)) == {"ptbxl", "ningbo", "chapman"}


def test_leave_one_out_recomputes_the_mean_without_the_dropped_dataset():
    adv_in = {"a": 0.10, "b": 0.40}
    adv_out = {"h": 0.05}
    loo = leave_one_out_gaps(adv_in, adv_out)
    # Dropping the large one leaves 0.10 - 0.05; dropping the small one leaves
    # 0.40 - 0.05. A mean that failed to renormalise would give 0.20 and 0.05.
    assert loo["b"] == pytest.approx(0.05)
    assert loo["a"] == pytest.approx(0.35)


def test_leave_one_out_never_drops_a_held_out_dataset():
    """Dropping the only held-out dataset leaves the estimand undefined, and a
    silently-omitted arm would produce a plain mean of in-corpus advantages
    that still looks like a gap."""
    loo = leave_one_out_gaps({"ptbxl": 0.02}, {"code15": 0.016})
    assert "code15" not in loo


def test_leave_one_out_is_empty_when_a_single_in_corpus_dataset_carries_the_arm():
    """With one in-corpus dataset there is nothing to leave out -- the answer is
    an empty mapping, not a gap computed over zero datasets."""
    assert leave_one_out_gaps({"ptbxl": 0.02}, {"code15": 0.016}) == {}


def test_assemble_model_result_reports_leave_one_out_alongside_the_gap():
    fm_scores = {"ptbxl": scores(AF=0.90), "ningbo": scores(AF=0.99),
                 "code15": scores(AF=0.70)}
    baselines = {"ptbxl": scores(AF=0.80), "ningbo": scores(AF=0.70),
                 "code15": scores(AF=0.65)}
    result = assemble_model_result("ecg_fm", ["ptbxl", "ningbo", "code15"],
                                   fm_scores, baselines)
    # in-corpus: ptbxl +0.10, ningbo +0.29; held-out: code15 +0.05
    assert result["gap"] == pytest.approx(0.195 - 0.05)
    assert result["leave_one_out"]["ningbo"] == pytest.approx(0.10 - 0.05)
    assert result["leave_one_out"]["ptbxl"] == pytest.approx(0.29 - 0.05)


def test_leave_one_out_ci_drops_one_in_corpus_dataset_per_call(monkeypatch):
    """Wiring test: the arithmetic is contamination_gap_ci's own, already
    tested; what can silently break here is WHICH datasets each call sees --
    dropping from the held-out arm, or forgetting to drop at all, both produce
    intervals that look perfectly reasonable."""
    calls = []

    def fake_ci(in_corpus, held_out, b, seed):
        calls.append((sorted(in_corpus), sorted(held_out), b, seed))
        return {"point": 0.0, "lo": -1.0, "hi": 1.0, "covers_zero": True}

    monkeypatch.setattr(run_probes, "contamination_gap_ci", fake_ci)
    cached = dict.fromkeys(["ptbxl", "ningbo", "chapman", "code15"], object())

    out = run_probes.leave_one_out_ci("ecg_fm", cached)

    assert set(out) == {"ptbxl", "ningbo", "chapman"}
    for in_corpus, held_out, b, seed in calls:
        assert held_out == ["code15"], "the held-out arm must never be dropped"
        assert len(in_corpus) == 2
        assert (b, seed) == (2000, 0), "must match estimand_ci's b and seed"
    assert sorted(sorted(c[0]) for c in calls) == [
        ["chapman", "ningbo"], ["chapman", "ptbxl"], ["ningbo", "ptbxl"]]


def test_leave_one_out_ci_is_empty_for_a_single_in_corpus_dataset(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("nothing to leave out; no bootstrap should run")

    monkeypatch.setattr(run_probes, "contamination_gap_ci", fail)
    assert run_probes.leave_one_out_ci(
        "ecg_fm", dict.fromkeys(["ptbxl", "code15"], object())) == {}


def test_e2_skips_models_that_are_mapped_but_have_no_checkpoint(monkeypatch, caplog):
    """The E1 map is a literature survey; MODELS is what we can actually run.

    st_mem and merl are E2-ELIGIBLE on paper — each has both an in-corpus and a
    held-out dataset — but no embeddings were ever extracted for them. Without
    this guard run_probes would pass eligibility and then fail on a missing
    labels.npy, which reads like a broken pipeline rather than a surveyed model.
    """
    import logging

    from ecgcontam.corpora import CORPORA, is_e2_eligible
    from ecgcontam.models.registry import MODELS

    surveyed_only = [m for m in CORPORA if m not in MODELS]
    assert surveyed_only, "expected at least one surveyed-but-unrunnable model"
    # And at least one of them would otherwise have been picked up by E2.
    assert any(is_e2_eligible(m) for m in surveyed_only), (
        "guard is untested if no surveyed model is E2-eligible")

    calls = []
    monkeypatch.setattr(run_probes, "load_dataset_predictions",
                        lambda model, **kw: calls.append(model) or {})
    monkeypatch.setattr(run_probes, "scores_from_predictions", lambda cached, arm: {})
    monkeypatch.setattr(run_probes, "assemble_model_result",
                        lambda *a, **k: {"gap": 0.0, "leave_one_out": {}})
    monkeypatch.setattr(run_probes, "estimand_ci",
                        lambda *a, **k: {"lo": 0.0, "hi": 0.0, "covers_zero": True})
    monkeypatch.setattr(run_probes, "leave_one_out_ci", lambda *a, **k: {})
    monkeypatch.setattr(run_probes, "write_json", lambda *a, **k: None)
    import sys as _sys
    monkeypatch.setattr(_sys, "argv", ["run_probes.py"])

    with caplog.at_level(logging.INFO):
        run_probes.main()

    for m in surveyed_only:
        assert m not in calls, f"{m} has no checkpoint and must not reach E2"
    assert "ecg_fm" in calls, "the runnable, eligible model must still run"


# --------------------------------------------------------------------------
# --only-model: a NARROWING filter, added when st_mem entered the registry
# --------------------------------------------------------------------------

def test_only_model_rejects_a_name_that_is_not_in_the_map():
    """A typo must not look like a model that was legitimately skipped.

    run_probes already skips models for two good reasons (not in MODELS, not
    E2-eligible) and logs each. A misspelled --only-model would produce the same
    empty-looking output through a completely different mechanism, and the run
    would appear to have succeeded.
    """
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "scripts/run_probes.py", "--only-model", "st-mem",
         "--out", "/dev/null"],
        capture_output=True, text=True)
    assert out.returncode != 0
    assert "not in the E1 map" in (out.stderr + out.stdout)


def test_only_model_defaults_to_every_model_so_the_reference_arms_are_unchanged():
    """The flag may only ever narrow.

    The paper's committed arms were produced with no filter, so the default has
    to remain 'every mapped, eligible, runnable model'. If this ever inverts
    into an allowlist that defaults to something smaller, the reference arms
    become unreproducible from the same command line.
    """
    import argparse
    import runpy

    src = pathlib.Path("scripts/run_probes.py").read_text()
    assert 'ap.add_argument("--only-model", action="append", default=None' in src, (
        "--only-model must default to None (meaning: no restriction)")
    # and the loop must treat an empty set as 'no filter', not 'nothing'
    assert "if only and model not in only:" in src, (
        "an empty --only-model set must NOT filter everything out")


# --------------------------------------------------------------------------
# Only cells that can enter the estimand get fitted
# --------------------------------------------------------------------------

def test_only_partition_datasets_are_fitted():
    """EVALUATED and UNSTATED cells are refused by partition_side, so fitting
    them is waste -- and for st_mem it is impossible, because no embeddings
    were extracted for cells that cannot enter the estimand.

    This is the bug that crashed E6 job 1874850 after 72 minutes: the driver
    defaulted to all seven datasets and went looking for st_mem/ptbxl, whose
    ABSENCE IS CORRECT.
    """
    import sys
    sys.path.insert(0, "scripts")
    import run_probes

    assert [d for d in run_probes.DATASETS
            if run_probes._in_estimand("st_mem", d)] == [
        "cpsc_extra", "chapman", "ningbo", "georgia", "code15"]
    # ptbxl and cpsc are EVALUATED for st_mem: benchmarked on, not pretrained on.
    assert not run_probes._in_estimand("st_mem", "ptbxl")
    assert not run_probes._in_estimand("st_mem", "cpsc")


def test_the_reference_models_still_fit_every_dataset():
    """The narrowing must not change the arms the paper already reports.

    Every ecg_fm and hubert_ecg cell is PRETRAINED, BOTH or NEITHER, so all
    seven stay in. If this ever shrinks, the committed reference arms stop
    being reproducible from the same command line.
    """
    import sys
    sys.path.insert(0, "scripts")
    import run_probes

    for model in ("ecg_fm", "hubert_ecg"):
        kept = [d for d in run_probes.DATASETS
                if run_probes._in_estimand(model, d)]
        assert kept == run_probes.DATASETS, (model, kept)


def test_placebo_uses_the_same_authority_as_the_real_arm():
    """Not a copy of the rule -- the same function.

    Two copies is how the real arm and its placebo end up computed over
    different cells, which makes them incomparable in a way no output would
    reveal: both would produce a number, and the difference between them would
    silently mean nothing.
    """
    import sys
    sys.path.insert(0, "scripts")
    import run_placebo
    import run_probes

    assert run_placebo._in_estimand is run_probes._in_estimand


# ---------------------------------------------------------------------------
# The dataset list and the scores are two statements of the same thing, and
# job 1880231 spent four and a half hours of H100 fitting ST-MEM's five
# datasets before dying on the sixth name in a list nobody had narrowed.
# ---------------------------------------------------------------------------

def test_assembly_refuses_a_dataset_it_has_no_scores_for():
    """The exact shape of the 1880231 crash, at a millisecond instead of 4.5h.

    ST-MEM's ptbxl cell is EVALUATED, so it is correctly never fitted; passing
    the global DATASETS list here asks the assembler for a score that was
    correctly never computed.
    """
    scores = {"chapman": {"AF": 0.9, "macro": 0.9}}
    with pytest.raises(KeyError, match="no scores for"):
        assemble_model_result("st_mem", ["chapman", "ptbxl"], scores, scores)


def test_assembly_refuses_to_silently_drop_a_fitted_dataset():
    """The mirror-image mistake, which is worse because it does not crash.

    A dataset that WAS fitted but is left out of the list would change the
    estimand -- it is a mean over the in-corpus arm -- with nothing in the
    artifact to show that it happened.
    """
    scores = {"chapman": {"AF": 0.9, "macro": 0.9},
              "ningbo": {"AF": 0.8, "macro": 0.8}}
    with pytest.raises(KeyError, match="not in the dataset list"):
        assemble_model_result("st_mem", ["chapman"], scores, scores)


def test_assembly_accepts_an_exactly_matching_list():
    fm = {"chapman": {"AF": 0.90, "macro": 0.90},
          "cpsc_extra": {"AF": 0.70, "macro": 0.70}}
    bl = {"chapman": {"AF": 0.80, "macro": 0.80},
          "cpsc_extra": {"AF": 0.65, "macro": 0.65}}
    r = assemble_model_result("st_mem", ["chapman", "cpsc_extra"], fm, bl)
    # chapman is PRETRAINED for st_mem, cpsc_extra is NEITHER.
    assert set(r["in_corpus"]) == {"chapman"}
    assert set(r["held_out"]) == {"cpsc_extra"}
