"""Protects: how the gap is assembled: the in-corpus/held-out partition, like-for-like classes, leave-one-out."""
import importlib.util
import pathlib

import numpy as np
import pytest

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


leave_one_out_gaps = run_probes.leave_one_out_gaps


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


