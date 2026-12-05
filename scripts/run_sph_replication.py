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
  (``probe_auroc``), the same comparators via run_probes' own machinery, the
  same patient-grouped evaluation, and the same b=2,000 patient-level
  bootstrap.

  AMENDED 2026-09-13, and the reason matters. This driver originally hardcoded
  the reference comparator (``SmallResNet1d`` / original recipe / batch 32) and
  said the comparator was "deliberately NOT selectable here -- the replication
  runs the reference arm only". The intent was right: a post-hoc arm whose
  comparator can be chosen after the data is seen is an arm that can be tuned
  until it says something.

  But the freeze pinned it to a comparator the project has since retracted its
  headline from. E9 shows that comparator carries 96% of the spurious +0.0737,
  and it collapses to 0.6052 macro-AUROC on Ningbo with sinus bradycardia below
  chance. Running the replication only there does not produce a conservative
  number, it produces an uninterpretable one.

  The fix keeps the guarantee and drops the defect: the comparator is now
  selectable, and BOTH are run and reported. Selection is what the freeze
  guards against, and there is no selection if nothing is discarded -- which is
  already what the paper does with the primary estimand ("two comparators,
  reported side by side"). ``--out`` is refused for a non-default comparator
  unless the filename says which, so an arm can never overwrite the other's
  artifact.

* EVERY ARM HAS A MATCHED PLACEBO. This driver previously computed an advantage
  against a supervised baseline and the E4-parity control battery, but no
  random-init ESTIMAND arm -- so its gap was a real arm read without its own
  control, which is the exact error this study exists to name. ``--fm-tag``
  now selects the embedding directory exactly as run_placebo.py does, and the
  placebo arm is the same computation with the pretrained encoder replaced.
  tests/test_arm_pairing.py knows about this driver as of the same date; it
  previously scanned only run_probes.py and run_placebo.py invocations and had
  no idea a third driver produced an arm at all.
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
import sys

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


def _load(name: str):
    """Import a scripts/ module, reusing the one already in sys.modules.

    THE REUSE IS THE POINT, not an optimisation. run_placebo.py does a bare
    `import run_probes`, so if this driver spec-loads its own private copy
    there are two module objects for one file -- and whichever one a caller
    patches, the other keeps its own state. This project has now hit that
    exact shape three times (a fixture patching one module while the code
    resolved names in another, twice in tests and once here). Registering the
    module under its real name, and returning an existing registration
    unchanged, makes a second copy impossible.

    The original spec-load was there so the replication reuses the EXACT
    machinery that produced results/e2/probes.json rather than a
    re-implementation that could drift. That still holds: the module is loaded
    from this directory by path either way.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run_probes = _load("run_probes")
run_placebo = _load("run_placebo")
assert run_placebo.run_probes is run_probes, (
    "run_placebo bound a different run_probes instance than this driver uses; "
    "two module objects for one file means a patch applied to one leaves the "
    "other untouched")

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
                                baselines: dict[str, dict[str, float]],
                                held_out: list[str] | None = None) -> dict:
    """Pure assembly of the post-hoc replication table (no I/O), mirroring
    run_probes.assemble_model_result.

    Every dataset outside ``held_out`` must partition IN_CORPUS and every
    dataset inside it must partition HELD_OUT under the E1 map --
    ``partition_side`` raises for UNSTATED rows (hubert_ecg), so an unverified
    model can never acquire a replication gap here, exactly as it never
    acquires a primary one.

    ``held_out`` defaults to sph alone, which is the replication proper. A
    LONGER arm is the full held-out column as the E1 map now stands: for
    ecg_fm, ``held_out_datasets`` is code15 AND sph, and the primary estimand
    uses only code15 because sph did not exist as an option when the estimand
    was pre-registered. This reports the other one.

    IT DOES NOT BUY A WIDER INTERVAL, and an earlier version of this docstring
    said it did. The bootstrap resamples patients WITHIN each dataset and never
    resamples the datasets, so a longer arm gives no between-corpus
    variability; averaging two dataset advantages is if anything less variable
    than taking one. Nothing about a patient-level interval can speak to how
    the estimand would move under a different held-out corpus.

    Its centre averages two corpora that disagree by a factor of seventeen on
    the comparator-free quantity, weighting them equally for no reason beyond
    convenience, so the point estimate should not be read as an estimate of
    anything. It is a secondary estimand in a separate artifact and never the
    pre-registered one -- widening the PRIMARY arm with a corpus chosen after
    the primary result was seen would move the headline toward a post-hoc
    finding, which is the practice this study is about.
    """
    held = set(held_out or [REPLICATION_DATASET])
    adv_in: dict[str, float] = {}
    adv_out: dict[str, float] = {}
    for ds, fm in fm_scores.items():
        advantage = like_for_like_advantage(fm, baselines[ds])
        side = partition_side(model, ds)
        if ds in held:
            if side != HELD_OUT:
                raise ValueError(
                    f"{model!r}/{ds!r} partitions {side!r}; a replication "
                    "corpus must be verified held-out (NEITHER) in the E1 map")
            adv_out[ds] = advantage
        else:
            if side != IN_CORPUS:
                raise ValueError(
                    f"{model!r}/{ds!r} partitions {side!r}; only in-corpus "
                    "datasets may form the replication's in-corpus arm")
            adv_in[ds] = advantage
    missing = held - set(adv_out)
    if missing:
        raise ValueError(
            f"held-out datasets {sorted(missing)} were requested but not "
            f"scored; a held-out arm silently short of a corpus would report "
            f"a gap against a different arm than the one named")
    return {
        "posthoc": True,
        "in_corpus": adv_in,
        "posthoc_held_out": adv_out,
        "replication_gap": contamination_gap(adv_in, adv_out),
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


def _models_with_sph_embeddings() -> tuple[list[str], list[str]]:
    """Which models can contribute E3/E4-parity rows on SPH, and which cannot.

    ``sorted(MODELS)`` was used directly here, and it grew when ST-MEM entered
    models/registry.MODELS. ST-MEM has no SPH embeddings -- nobody extracted
    them, correctly, since SPH enters no ST-MEM arm -- so the identity pass
    died on a missing file AFTER computing the replication gap, throwing away
    an hour and a quarter of fitting that had already succeeded.

    The list is derived from what is on disk rather than from the registry, and
    the exclusions are RETURNED rather than silently dropped: a model absent
    from an identity table should be recorded as absent with a reason, not
    quietly missing.
    """
    have, missing = [], []
    for model in sorted(MODELS):
        ok = all((embeddings_root() / tag / REPLICATION_DATASET
                  / "embeddings.npy").exists()
                 for tag in (model, f"{model}_randinit"))
        (have if ok else missing).append(model)
    return have, missing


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
    ap.add_argument("--fm-tag", default=GAP_MODEL,
                    help="embedding directory for the foundation-model arm. "
                         "Set to ecg_fm_randinit for the MATCHED PLACEBO: the "
                         "same computation with an encoder that has never seen "
                         "an ECG. A replication gap read without its placebo "
                         "is the error this study exists to name -- under one "
                         "comparator the primary estimand reports +0.0737 with "
                         "a CI excluding zero and the placebo reproduces 97%% "
                         "of it.")
    ap.add_argument("--baseline-tag", default=GAP_MODEL,
                    help="prepared-signal directory for the comparator arm. "
                         "Keep this at the PRETRAINED tag so both arms of the "
                         "placebo see identical inputs; only --fm-tag moves.")
    ap.add_argument("--arch", default="small",
                    choices=sorted(run_probes.ARCHITECTURES))
    ap.add_argument("--recipe", default="original", choices=("original", "strong"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    # THE WIDENED ARM. Default is sph alone -- the replication proper. Passing
    # more than one corpus produces the secondary sensitivity estimand, whose
    # held-out side is the average over those corpora. The bootstrap still
    # resamples patients inside each corpus and never resamples corpora, so
    # this does not measure between-dataset variability (the retraction record, 5).
    ap.add_argument("--held-out", nargs="+", default=[REPLICATION_DATASET],
                    help="held-out corpora for this arm. Every one must be "
                         "NEITHER for the model in the E1 map.")
    ap.add_argument("--out", default="replication.json",
                    help="filename under <results>/sph/. A non-default "
                         "comparator MUST use a distinct name -- both "
                         "comparators are reported and neither may overwrite "
                         "the other.")
    args = ap.parse_args()

    default_comparator = (args.arch, args.recipe, args.epochs, args.batch_size) \
        == ("small", "original", 30, 32)
    is_placebo = args.fm_tag != args.baseline_tag
    held_out = sorted(dict.fromkeys(args.held_out))
    default_arm = held_out == [REPLICATION_DATASET]
    if (not default_comparator or is_placebo or not default_arm) \
            and args.out == "replication.json":
        ap.error(
            "refusing to overwrite replication.json with a non-default "
            "comparator, a widened held-out arm, or the placebo arm: pass "
            "--out (e.g. replication_xresnet1d101.json, "
            "replication_placebo.json, replication_widened.json). Every arm "
            "is reported; an artifact that silently replaced another would "
            "make that impossible to check.")
    if not default_arm and REPLICATION_DATASET not in held_out:
        ap.error(
            f"--held-out {held_out} does not contain {REPLICATION_DATASET!r}. "
            "This driver's whole reason to exist is the post-hoc corpus; an "
            "arm without it is the primary estimand, which run_probes.py "
            "owns and this script must never write.")

    # --- replication gap ---------------------------------------------------
    # load_placebo_predictions with the two tags EQUAL is exactly
    # load_dataset_predictions -- that identity is what run_placebo's own
    # self-check exercises -- so one code path serves both arms and the real
    # arm cannot drift from the placebo it is compared against.
    cached = run_placebo.load_placebo_predictions(
        fm_tag=args.fm_tag, baseline_tag=args.baseline_tag,
        datasets=IN_CORPUS_DATASETS + held_out,
        arch=args.arch, recipe=args.recipe, epochs=args.epochs,
        batch_size=args.batch_size)
    fm_scores = run_probes.scores_from_predictions(cached, "fm")
    baselines = run_probes.scores_from_predictions(cached, "baseline")

    result = assemble_replication_result(GAP_MODEL, fm_scores, baselines,
                                         held_out)
    result["held_out_arm"] = held_out
    result["ci"] = contamination_gap_ci(
        {ds: dp for ds, dp in cached.items() if ds not in set(held_out)},
        {ds: cached[ds] for ds in held_out},
        keep_replicates=True)

    sph_dp = cached[REPLICATION_DATASET]  # counts are SPH's, on every arm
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
            **({} if default_arm else {"widened_arm":
                "SECONDARY sensitivity estimand, held-out arm = "
                + ", ".join(held_out) + ". Reported for the WIDTH of its "
                "interval, which an arm of size one cannot show, and never "
                "as the primary estimand: run_probes.py's pinned DATASETS "
                "list is untouched and results/e2 is not written here. Its "
                "point estimate weights the held-out corpora equally, which "
                "is a choice with no justification beyond convenience, so "
                "the centre of this interval should not be read as an "
                "estimate of anything."}),
        },
        "replication": result,
        "held_out_arm": held_out,
        "secondary_widened_arm": not default_arm,
        "scores": {
            "fm": nullify_non_finite(fm_scores),
            "baseline": nullify_non_finite(baselines),
        },
        "positive_counts": _positive_counts(sph_dp.y, sph_dp.groups),
        "comparator": {"arch": args.arch, "recipe": args.recipe,
                       "epochs": args.epochs, "batch_size": args.batch_size},
        "arm": "placebo" if is_placebo else "real",
        "fm_tag": args.fm_tag,
        "baseline_tag": args.baseline_tag,
    }

    ci = result["ci"]
    print(f"{GAP_MODEL}: POST-HOC replication "
          f"{'PLACEBO ' if is_placebo else ''}gap "
          f"(in-corpus minus {'+'.join(held_out)}) = "
          f"{result['replication_gap']:+.4f} "
          f"[95% CI {ci['lo']:+.4f}, {ci['hi']:+.4f}] "
          f"(b={ci['b']}, valid={ci['valid_replicates']}"
          f"{', covers zero' if ci['covers_zero'] else ''}) "
          f"[{args.arch}/{args.recipe}/bs{args.batch_size}]")

    # --- E3/E4 parity on sph (both models) ---------------------------------
    # Real arm only. Identity and the control battery are properties of the
    # PRETRAINED embeddings; recomputing them under a random-init fm tag would
    # emit rows labelled as if they described the real encoder.
    models, without_sph = _models_with_sph_embeddings()
    if without_sph:
        logger.info("E3/E4 parity rows cover %s; %s have no sph embeddings "
                    "and are recorded as excluded", models, without_sph)
    payload["parity_models"] = {"included": models, "excluded": without_sph}
    if is_placebo:
        logger.info("placebo arm: skipping E3/E4 parity rows, which describe "
                    "the pretrained embeddings and would be mislabelled here")
    else:
        if not args.skip_identity:
            payload["identity"] = nullify_non_finite(_identity_rows(models))
        if not args.skip_controls:
            payload["controls"] = nullify_non_finite(_control_rows(models))

    out = results_root() / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, payload)
    print(f"wrote {out / args.out}")


if __name__ == "__main__":
    main()
