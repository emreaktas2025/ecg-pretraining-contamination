"""SPH post-hoc external replication -- a SEPARATE result namespace, never E2.

SPH (Shandong Provincial Hospital; see ecgcontam.datasets.sph) was selected as
a second held-out corpus AFTER the pre-registered primary E2 result was
observed, under an approved audit whose stop rules this driver implements
mechanically:

* The primary estimand is untouched: scripts/run_probes.py's pinned DATASETS
  list excludes sph (tests/test_sph.py pins this), results/e2 is never
  written here, and everything this driver emits lands under
  ``<results>/sph/`` with an explicit ``"posthoc": true`` label.
* The frozen pipeline is reused with no new modeling knobs: the same probe
  (``probe_auroc``), the same reference comparator (``SmallResNet1d``, the
  original recipe, seeds 0..4) via run_probes' own machinery, the same
  patient-grouped evaluation, and the same b=2,000 patient-level bootstrap.
  The comparator is deliberately NOT selectable here -- the replication runs
  the reference arm only.
* The result is reported whichever direction it points (stop rule S5): this
  driver has no path that suppresses or filters by sign.
* Classes whose bootstrap replicates are majority-undefined are handled by
  the same rule as E2 (``contamination_gap_ci`` discards and counts undefined
  replicates and refuses an interval when fewer than half survive). Per-class
  positive counts are emitted so the paper can report LBBB's fragility
  (79 positive patients) as predeclared.

The replication estimand mirrors the primary one in FORM ONLY --
``mean(advantage | in-corpus) - advantage(sph)`` -- and must be described in
the paper as a post-hoc external replication, never pooled with the
pre-registered gap.

E3/E4 parity: identity pairs (sph vs. every primary dataset) and the full
control battery on sph run for BOTH models, exactly like run_identity /
run_controls, because neither requires the in-corpus/held-out partition.
"""
import argparse
import importlib.util
import logging
import pathlib

import numpy as np

from ecgcontam.corpora import HELD_OUT, IN_CORPUS, partition_side
from ecgcontam.models.registry import MODELS
from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.controls import run_all_controls
from ecgcontam.probes.identity import identity_auroc
from ecgcontam.probes.linear import probe_auroc_pca
from ecgcontam.serialize import nullify_non_finite, write_json
from ecgcontam.stats.bootstrap import contamination_gap_ci
from ecgcontam.stats.estimand import contamination_gap, like_for_like_advantage

logger = logging.getLogger(__name__)

# scripts/ is not a package; load the E2 driver's machinery from its path so
# the replication reuses the EXACT prediction-caching / scoring code that
# produced results/e2/probes.json, rather than a re-implementation that could
# drift from it.
_SCRIPTS = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_probes", _SCRIPTS / "run_probes.py")
run_probes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_probes)

# The replication's advantage-gap arm covers ecg_fm only: it is the one model
# with a verified corpus (hubert_ecg's row is UNSTATED and partition_side
# refuses it, same as E2). Identity/controls below run for every model.
GAP_MODEL = "ecg_fm"
IN_CORPUS_DATASETS = ["ptbxl", "cpsc", "cpsc_extra", "chapman", "ningbo", "georgia"]
PRIMARY_DATASETS = run_probes.DATASETS          # the seven E2/E3/E4 datasets
REPLICATION_DATASET = "sph"
OUT_SUBDIR = "sph"                              # never "e2"


def assemble_replication_result(model: str,
                                fm_scores: dict[str, dict[str, float]],
                                baselines: dict[str, dict[str, float]]) -> dict:
    """Pure assembly of the post-hoc replication table (no I/O), mirroring
    run_probes.assemble_model_result.

    Every non-sph dataset must partition IN_CORPUS and sph must partition
    HELD_OUT under the E1 map -- ``partition_side`` raises for UNSTATED rows
    (hubert_ecg), so an unverified model can never acquire a replication gap
    here, exactly as it never acquires a primary one.
    """
    adv_in: dict[str, float] = {}
    adv_sph: dict[str, float] = {}
    for ds, fm in fm_scores.items():
        advantage = like_for_like_advantage(fm, baselines[ds])
        side = partition_side(model, ds)
        if ds == REPLICATION_DATASET:
            if side != HELD_OUT:
                raise ValueError(
                    f"{model!r}/{ds!r} partitions {side!r}; the replication "
                    "corpus must be verified held-out (NEITHER) in the E1 map")
            adv_sph[ds] = advantage
        else:
            if side != IN_CORPUS:
                raise ValueError(
                    f"{model!r}/{ds!r} partitions {side!r}; only in-corpus "
                    "datasets may form the replication's in-corpus arm")
            adv_in[ds] = advantage
    return {
        "posthoc": True,
        "in_corpus": adv_in,
        "posthoc_held_out": adv_sph,
        "replication_gap": contamination_gap(adv_in, adv_sph),
    }


def _positive_counts(y: np.ndarray, groups: np.ndarray) -> dict:
    """Per-class record- and patient-level positive counts, for the
    predeclared fragility reporting (LBBB has 79 positive patients)."""
    from ecgcontam.labels import CLASSES
    counts = {}
    groups = np.asarray(groups)
    for i, cls in enumerate(CLASSES):
        pos = y[:, i] > 0
        counts[cls] = {"records": int(pos.sum()),
                       "patients": len(np.unique(groups[pos]))}
    return counts


def _identity_rows(models: list[str]) -> list[dict]:
    """sph vs. every primary dataset, per model -- the E3 protocol verbatim
    (StandardScaler -> PCA-50 -> logistic, patient-grouped), plus sph's own
    diagnosis decodability under the same pipeline."""
    rows = []
    for model in models:
        def _load(dataset, _m=model):
            d = embeddings_root() / _m / dataset
            return (np.load(d / "embeddings.npy"),
                    np.load(d / "labels.npy"),
                    np.load(d / "patient_ids.npy", allow_pickle=True))
        e_sph, y_sph, g_sph = _load(REPLICATION_DATASET)
        for ds in PRIMARY_DATASETS:
            e, _, g = _load(ds)
            rows.append({"model": model, "pair": f"{ds}|sph",
                         "pipeline": "pca50",
                         "identity_auroc": identity_auroc(e, g, e_sph, g_sph)})
        rows.append({"model": model, "dataset": REPLICATION_DATASET,
                     "pipeline": "pca50",
                     "diagnosis_auroc": probe_auroc_pca(e_sph, y_sph, g_sph)["macro"]})
    return rows


def _control_rows(models: list[str]) -> dict:
    """The E4 battery on sph for every model (real / permuted / random-init /
    patient-level), via the same run_all_controls the E4 driver uses."""
    def loader(tag: str, dataset: str):
        d = embeddings_root() / tag / dataset
        return (np.load(d / "embeddings.npy"),
                np.load(d / "labels.npy"),
                np.load(d / "patient_ids.npy", allow_pickle=True))
    return run_all_controls(models=models, datasets=[REPLICATION_DATASET],
                            loader=loader)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-identity", action="store_true",
                    help="omit the E3-parity identity rows (e.g. when another "
                         "model's sph embeddings are not extracted yet)")
    ap.add_argument("--skip-controls", action="store_true",
                    help="omit the E4-parity control rows (randinit "
                         "embeddings required otherwise)")
    args = ap.parse_args()

    # --- replication gap (ecg_fm only; frozen reference comparator) --------
    cached = run_probes.load_dataset_predictions(
        GAP_MODEL, datasets=IN_CORPUS_DATASETS + [REPLICATION_DATASET])
    fm_scores = run_probes.scores_from_predictions(cached, "fm")
    baselines = run_probes.scores_from_predictions(cached, "baseline")

    result = assemble_replication_result(GAP_MODEL, fm_scores, baselines)
    result["ci"] = contamination_gap_ci(
        {ds: dp for ds, dp in cached.items() if ds != REPLICATION_DATASET},
        {REPLICATION_DATASET: cached[REPLICATION_DATASET]})

    sph_dp = cached[REPLICATION_DATASET]
    payload = {
        "posthoc": True,
        "provenance": {
            "dataset": "SPH (Shandong Provincial Hospital 12-lead ECG "
                       "database), Liu et al. Sci Data 9:272 (2022), "
                       "figshare collection 5779802",
            "selected": "2026-08-30, AFTER the pre-registered primary E2 "
                        "result was observed -- post-hoc external "
                        "replication only, never part of the primary "
                        "estimand",
            "mapping": "AHA 82->1dAVb 106->RBBB 104->LBBB 22->SB 50->AF "
                       "21->ST; 105 (incomplete RBBB) unmapped; modifiers "
                       "ignored; all-negative records retained",
        },
        "replication": result,
        "scores": {
            "fm": nullify_non_finite(fm_scores),
            "baseline": nullify_non_finite(baselines),
        },
        "positive_counts": _positive_counts(sph_dp.y, sph_dp.groups),
        "comparator": {"arch": "small", "recipe": "original",
                       "epochs": 30, "batch_size": 32},
    }

    ci = result["ci"]
    print(f"{GAP_MODEL}: POST-HOC replication gap (in-corpus minus sph) = "
          f"{result['replication_gap']:+.4f} "
          f"[95% CI {ci['lo']:+.4f}, {ci['hi']:+.4f}] "
          f"(b={ci['b']}, valid={ci['valid_replicates']})")

    # --- E3/E4 parity on sph (both models) ---------------------------------
    models = sorted(MODELS)
    if not args.skip_identity:
        payload["identity"] = nullify_non_finite(_identity_rows(models))
    if not args.skip_controls:
        payload["controls"] = nullify_non_finite(_control_rows(models))

    out = results_root() / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "replication.json", payload)
    print(f"wrote {out / 'replication.json'}")


if __name__ == "__main__":
    main()
