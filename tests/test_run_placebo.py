"""Unit tests for the placebo estimand driver.

The placebo's whole validity rests on ONE property: the foundation-model arm
moves to the random-init embeddings while the baseline arm does NOT move with
it. If a refactor ever made the baseline read its prepared signals from
``fm_tag`` too, the script would still run, still print a plausible gap, and
be meaningless -- it would be comparing a random encoder against a baseline
trained on that random encoder's own resampling, instead of against the
unchanged comparator the real estimand used.

That failure is silent, so it gets a test with an explicit mutation guard
(``test_baseline_arm_does_not_follow_fm_tag``). The estimand arithmetic itself
is not retested here -- ``run_placebo`` calls the same
``assemble_model_result`` / ``estimand_ci`` that ``tests/test_run_probes.py``
already pins.
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
# run_placebo.py does `from run_probes import ...`, which resolves because
# Python puts a script's own directory on sys.path[0] when it is run as
# `python scripts/run_placebo.py` (the cluster path). Under pytest there is no
# such entry, so add it before loading the module.
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
_spec = importlib.util.spec_from_file_location("run_placebo",
                                               _SCRIPTS / "run_placebo.py")
run_placebo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_placebo)

# The SAME module object run_placebo imported from, not a second copy: label
# loading now lives in run_probes._labels_and_groups and resolves
# `embeddings_root` against run_probes' globals, so the fixture has to patch it
# there too. Reaching it through sys.modules guarantees we patch the instance
# run_placebo actually calls into.
run_probes = sys.modules["run_probes"]


N_RECORDS, N_CLASSES, N_DIM = 8, 6, 4


def _build_embeddings(root: pathlib.Path, tag: str, dataset: str,
                      fill: float, finite: bool = True) -> None:
    """Write one ``<root>/<tag>/<dataset>/`` triple. ``fill`` makes each tag's
    embeddings identifiable by value, so a test can assert WHICH tag was read
    rather than merely that something was read."""
    d = root / tag / dataset
    d.mkdir(parents=True)
    emb = np.full((N_RECORDS, N_DIM), fill, dtype=float)
    if not finite:
        emb[0, 0] = np.nan
    np.save(d / "embeddings.npy", emb)
    np.save(d / "labels.npy", np.zeros((N_RECORDS, N_CLASSES)))
    np.save(d / "patient_ids.npy", np.arange(N_RECORDS).astype(object),
            allow_pickle=True)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Point the path helpers at a tmp tree -- in BOTH modules.

    run_placebo delegates label loading to run_probes._labels_and_groups, which
    resolves ``embeddings_root`` against its OWN module globals. Patching only
    run_placebo left that call reading the real results tree, which is a
    fixture that lies: the test would pass or fail for reasons unrelated to
    what it claims to check.
    """
    emb_root = tmp_path / "embeddings"
    monkeypatch.setattr(run_placebo, "embeddings_root", lambda: emb_root)
    monkeypatch.setattr(run_probes, "embeddings_root", lambda: emb_root)
    # results_root too, and prepared_root, because the prediction cache writes
    # under results_root() and stats the prepared signals to key its entries.
    # Without this the suite wrote real .npz files into the repository's own
    # results/cache while claiming to run against a tmp tree -- a test that
    # writes into the tree it is testing can corrupt the thing it is checking.
    monkeypatch.setattr(run_probes, "results_root", lambda: tmp_path)
    monkeypatch.setattr(run_probes, "prepared_root", lambda: tmp_path / "prepared")
    return emb_root


def _stub_arms(monkeypatch):
    """Replace both fitting calls with recorders. Returns the two logs."""
    seen_fm, seen_baseline = [], []

    def fake_probe(emb, y, g, return_oof=False, **kw):
        seen_fm.append(np.asarray(emb).copy())
        return {}, np.zeros((N_RECORDS, N_CLASSES))

    def fake_baseline(model, dataset, y, groups, seeds=5, **comparator):
        seen_baseline.append(model)
        return np.zeros((1, N_RECORDS, N_CLASSES))

    monkeypatch.setattr(run_placebo, "probe_auroc", fake_probe)
    monkeypatch.setattr(run_placebo, "compute_baseline_predictions",
                        fake_baseline)
    return seen_fm, seen_baseline


def test_baseline_arm_does_not_follow_fm_tag(roots, monkeypatch):
    """THE mutation guard. fm arm reads ecg_fm_randinit; baseline arm is still
    asked for ecg_fm's prepared signals.

    Mutating ``load_placebo_predictions`` to pass ``fm_tag`` into
    ``compute_baseline_predictions`` makes this fail -- which is the point,
    because that mutation is invisible in the script's own output."""
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    _build_embeddings(roots, "ecg_fm_randinit", "ptbxl", fill=2.0)
    seen_fm, seen_baseline = _stub_arms(monkeypatch)

    run_placebo.load_placebo_predictions(
        fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", datasets=["ptbxl"])

    assert seen_baseline == ["ecg_fm"], (
        "the baseline arm must stay on the PRETRAINED model's prepared "
        f"signals; it was asked for {seen_baseline}")
    assert np.allclose(seen_fm[0], 2.0), (
        "the fm arm must read the random-init embeddings (fill=2.0), not the "
        "pretrained ones (fill=1.0)")


def test_same_tag_for_both_arms_reproduces_the_real_configuration(roots,
                                                                  monkeypatch):
    """``--fm-tag ecg_fm`` is the on-cluster self-check: it must degenerate to
    exactly what run_probes.py does, or the self-check proves nothing."""
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    seen_fm, seen_baseline = _stub_arms(monkeypatch)

    run_placebo.load_placebo_predictions(
        fm_tag="ecg_fm", baseline_tag="ecg_fm", datasets=["ptbxl"])

    assert seen_baseline == ["ecg_fm"]
    assert np.allclose(seen_fm[0], 1.0)


def test_missing_embeddings_names_the_tag_and_the_dataset(roots, monkeypatch):
    """A typo'd tag must fail loudly and say what was missing, not fall back
    to another model's embeddings the way ``_first_available`` legitimately
    does for the model-INDEPENDENT labels."""
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    _stub_arms(monkeypatch)

    with pytest.raises(FileNotFoundError) as exc:
        run_placebo.load_placebo_predictions(
            fm_tag="ecg_fm_randint", baseline_tag="ecg_fm", datasets=["ptbxl"])
    assert "ecg_fm_randint" in str(exc.value)
    assert "ptbxl" in str(exc.value)


def test_non_finite_embeddings_are_refused(roots, monkeypatch):
    """R26 made extraction refuse to WRITE non-finite embeddings. This is the
    read-side backstop: a NaN that reached disk anyway must stop the placebo
    rather than propagate into a headline-adjacent number."""
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    _build_embeddings(roots, "ecg_fm_randinit", "ptbxl", fill=2.0, finite=False)
    _stub_arms(monkeypatch)

    with pytest.raises(ValueError, match="non-finite"):
        run_placebo.load_placebo_predictions(
            fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", datasets=["ptbxl"])


# ---------------------------------------------------------------------------
# Comparator selection
#
# The placebo answers "does the gap survive replacing the pretrained encoder
# with an untrained one?". That question has to be asked separately of EACH
# comparator, because the comparator is the other half of the estimand: under
# the original small CNN the real gap is +0.0581 and the placebo +0.0552, and
# under xresnet1d101/strong the real gap is +0.0068 -- whose placebo is the
# number that decides whether that residual is contamination or the same
# artifact at smaller scale. Without this plumbing the placebo can only ever be
# run against the original comparator.
# ---------------------------------------------------------------------------

def _stub_arms_recording_comparator(monkeypatch):
    seen = []

    def fake_probe(emb, y, g, return_oof=False, **kw):
        return {}, np.zeros((N_RECORDS, N_CLASSES))

    def fake_baseline(model, dataset, y, groups, seeds=5, arch="small",
                      recipe="original", epochs=30, batch_size=32,
                      label_fraction=1.0, label_patients=None,
                      min_steps=None):
        seen.append({"model": model, "arch": arch, "recipe": recipe,
                     "epochs": epochs, "batch_size": batch_size})
        return np.zeros((1, N_RECORDS, N_CLASSES))

    monkeypatch.setattr(run_placebo, "probe_auroc", fake_probe)
    monkeypatch.setattr(run_placebo, "compute_baseline_predictions", fake_baseline)
    return seen


def test_comparator_defaults_to_the_original_so_existing_results_reproduce(
        roots, monkeypatch):
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    _build_embeddings(roots, "ecg_fm_randinit", "ptbxl", fill=2.0)
    seen = _stub_arms_recording_comparator(monkeypatch)

    run_placebo.load_placebo_predictions(
        fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", datasets=["ptbxl"])

    assert seen[0]["arch"] == "small"
    assert seen[0]["recipe"] == "original"


def test_comparator_is_forwarded_to_the_baseline_arm(roots, monkeypatch):
    """The whole point: the placebo must be runnable against the SECOND
    comparator. A version that accepted --arch and quietly trained the original
    would produce a plausible number answering the wrong question."""
    _build_embeddings(roots, "ecg_fm", "ptbxl", fill=1.0)
    _build_embeddings(roots, "ecg_fm_randinit", "ptbxl", fill=2.0)
    seen = _stub_arms_recording_comparator(monkeypatch)

    run_placebo.load_placebo_predictions(
        fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", datasets=["ptbxl"],
        arch="xresnet1d101", recipe="strong", epochs=30, batch_size=128)

    assert seen[0] == {"model": "ecg_fm", "arch": "xresnet1d101",
                       "recipe": "strong", "epochs": 30, "batch_size": 128}


def test_comparator_choice_is_recorded_in_provenance(roots, monkeypatch):
    """placebo.json and placebo_xresnet1d101.json are otherwise
    indistinguishable on inspection, and they answer different questions."""
    prov = run_placebo.comparator_provenance(
        fm_tag="ecg_fm_randinit", baseline_tag="ecg_fm", model="ecg_fm",
        arch="xresnet1d101", recipe="strong", epochs=30, batch_size=128)
    assert prov["arch"] == "xresnet1d101"
    assert prov["recipe"] == "strong"
    assert prov["fm_tag"] == "ecg_fm_randinit"
    assert prov["baseline_tag"] == "ecg_fm"
