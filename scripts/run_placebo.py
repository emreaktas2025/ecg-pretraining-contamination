"""Placebo estimand: run the primary estimand with a RANDOM-INIT encoder.

Why this exists
---------------
E4 already reports a random-init control per dataset, as a macro-AUROC
alongside the pretrained encoder's. That answers "does pretraining add
anything to the probe?" (it does: 6-12 points).

It does NOT answer the question that decides whether the paper's headline
means what it says: **does the contamination GAP itself survive replacing the
pretrained encoder with an untrained one?** The gap is a difference of
differences, and an encoder that never saw an ECG cannot have been
contaminated by one -- so if the random-init arm reproduces the gap, the gap
is a property of the DATASETS (or of the baseline's behaviour on them), not of
pretraining, and the primary estimand does not measure contamination.

A back-of-envelope check on E4's macros suggested a placebo gap of roughly
+0.055 against the real +0.058. That check is not trustworthy -- it subtracts
macro-AUROCs built from different scorable-class sets, exactly the error
``estimand.like_for_like_advantage`` exists to prevent. This script computes it
properly, through the same code path the real estimand uses.

What is held fixed
------------------
EXACTLY ONE THING CHANGES: which directory the frozen embeddings are read
from. Specifically held identical to the real run:

* the baseline arm -- ``compute_baseline_predictions`` is called with
  ``--baseline-tag`` (default ``ecg_fm``), so it reads the SAME prepared
  signals and trains the SAME five seeds and produces byte-identical
  predictions. The placebo is not a fair test if the comparator moves.
* labels and patient ids -- read from the BASELINE tag's own directory,
  never from an arbitrary model's: the non-finite drop set depends on each
  model's crop window, so labels are NOT model-independent (see
  run_probes._labels_and_groups).
* the in-corpus/held-out partition -- ``--model`` (default ``ecg_fm``) keys
  ``partition_side``. ``ecg_fm_randinit`` is deliberately NOT a key in
  ``corpora.CORPORA``: a random-init encoder has no pretraining corpus, so it
  has no map row of its own. It borrows the pretrained model's partition
  because the question is "does THIS partition still produce a gap", not "what
  is the random encoder's corpus".
* the estimand, the like-for-like class intersection, and the 2,000-replicate
  patient-level bootstrap -- all the same already-tested functions.

Reading the output
------------------
``placebo_gap`` near zero, with a CI covering zero, is the result that
LICENSES the real headline: the gap needs a pretrained encoder to appear.
``placebo_gap`` close to the real +0.0581 falsifies the contamination reading
of the estimand, and the paper must say so and lead with E1 + E3 instead. This
is a pre-committed interpretation, written down before the number was seen,
in the same spirit as spec section 6's null rule.
"""
import argparse
import json
import logging
import pathlib

import numpy as np
import run_probes  # noqa: E402
from run_probes import (
    DATASETS,
    _labels_and_groups,
    _in_estimand,
    assemble_model_result,
    compute_baseline_predictions,
    estimand_ci,
    scores_from_predictions,
)

from ecgcontam.paths import embeddings_root, results_root
from ecgcontam.probes.linear import probe_auroc
from ecgcontam.serialize import nullify_non_finite, write_json
from ecgcontam.stats.bootstrap import DatasetPredictions

logger = logging.getLogger(__name__)


def comparator_provenance(fm_tag: str, baseline_tag: str, model: str,
                          arch: str, recipe: str, epochs: int,
                          batch_size: int, label_fraction: float = 1.0,
                          label_patients: int | None = None,
                          min_steps: int | None = None) -> dict:
    """What this run actually was, recorded into its own output file.

    placebo.json and placebo_xresnet1d101.json have identical structure and
    answer different questions -- "does the gap survive an untrained encoder
    against the ORIGINAL comparator" versus "against the STRONG one" -- and the
    answers differ by an order of magnitude. Nothing else in the file
    distinguishes them.
    """
    return {"fm_tag": fm_tag, "baseline_tag": baseline_tag,
            "partition_model": model, "arch": arch, "recipe": recipe,
            "epochs": epochs, "batch_size": batch_size,
            "label_fraction": label_fraction,
            "label_patients": label_patients, "min_steps": min_steps}


def load_placebo_predictions(fm_tag: str, baseline_tag: str,
                             datasets: list[str],
                             arch: str = "small", recipe: str = "original",
                             epochs: int = 30, batch_size: int = 32,
                             label_fraction: float = 1.0,
                             label_patients: int | None = None,
                             min_steps: int | None = None
                             ) -> dict[str, DatasetPredictions]:
    """Same shape as ``run_probes.load_dataset_predictions``, but the two arms
    are allowed to come from different directories.

    ``fm_tag`` selects the embeddings (``ecg_fm_randinit`` for the placebo);
    ``baseline_tag`` selects the prepared signals the supervised baseline
    trains on, and must stay the pretrained model's so the comparator is
    unchanged. Passing the same value for both reproduces the real run exactly,
    which is what ``--fm-tag ecg_fm`` gives and what the self-check below uses.
    """
    cached = {}
    for ds in datasets:
        # The key carries BOTH tags. They differ here -- that is the whole
        # point of this driver -- so a key naming only one would let a placebo
        # entry be served to a real arm, or the reverse, with the settings
        # block in the artifact still claiming otherwise.
        key = run_probes.prediction_cache_key(
            fm_tag=fm_tag, baseline_tag=baseline_tag, dataset=ds, arch=arch,
            recipe=recipe, epochs=epochs, batch_size=batch_size,
            label_fraction=label_fraction, label_patients=label_patients,
            min_steps=min_steps, seeds=run_probes.BASELINE_SEEDS)

        def build(ds=ds):
            # From the BASELINE tag's directory: the fm tag is the random-init
            # twin of the same model, extracted in the same pass over the same
            # records, so the two agree -- but the baseline tag is the one
            # whose prepared signals the comparator trains on, which makes it
            # the authority on which records survived.
            y, g = _labels_and_groups(baseline_tag, ds)
            emb_path = embeddings_root() / fm_tag / ds / "embeddings.npy"
            if not emb_path.exists():
                raise FileNotFoundError(
                    f"{emb_path} is missing: no embeddings for tag {fm_tag!r} "
                    f"on dataset {ds!r}. The random-init embeddings are "
                    f"written by scripts/extract_embeddings.py --random-init "
                    f"(cluster path: scripts/slurm/embed.sbatch).")
            emb = np.load(emb_path)
            if not np.isfinite(emb).all():
                raise ValueError(
                    f"{emb_path} contains non-finite values; R26 requires "
                    "extraction to refuse to write these. Re-extract this pair.")
            _, fm_oof = probe_auroc(emb, y, g, return_oof=True,
                                    label_fraction=label_fraction,
                                    label_patients=label_patients)
            return DatasetPredictions(
                y=y, groups=np.asarray(g), fm=fm_oof,
                baseline=compute_baseline_predictions(
                    baseline_tag, ds, y, g, arch=arch, recipe=recipe,
                    epochs=epochs, batch_size=batch_size,
                    label_fraction=label_fraction,
                    label_patients=label_patients, min_steps=min_steps))

        cached[ds] = run_probes.cached_dataset_predictions(key, build)
    return cached


# ---------------------------------------------------------------------------
# The self-check, and the tolerance it is checked against.
#
# WHAT IT IS FOR. Running this driver with --fm-tag set to the PRETRAINED tag
# reproduces run_probes.py's real arm through the placebo code path. If that
# does not come back, the placebo harness is wrong and no placebo number from
# the same run means anything -- which is why placebo_diag.sh runs it first and
# calls its output the licence for reading everything after it.
#
# WHY IT IS NOT AN IDENTITY. The script used to claim the self-check is
# "identical to run_probes.py by construction". It is not, and the two  retracted-ok: this paragraph retracts the claim and states what replaced it
# committed artifacts disagree: probes.json's gap is 0.07374205408489719 and
# placebo_selfcheck.json's is 0.07403278289526517. The whole 2.9e-04 is
# chapman's supervised comparator -- six of seven datasets and both probe arms
# are bit-identical -- and the cause is not the harness at all. The comparator
# is not deterministic. Measured over three passes in one process on one GPU
# (job 1887291, torch 2.2.2 / cuda 12.1, cudnn.deterministic unset):
#
#     chapman   macro-AUROC 0.965889 / 0.959279 / 0.963701   spread 0.006610
#     ptbxl     macro-AUROC 0.963449 / 0.963449 / 0.963449   spread 0.000000
#
# chapman differs in every one of 61,500 finite predictions; ptbxl reproduces
# exactly. That is cuDNN choosing a nondeterministic convolution kernel for
# some shapes and not others, and it is why an identity claim was never
# available.
#
# THE TOLERANCE IS DERIVED, NOT CHOSEN. The estimand is a mean of advantages
# over six in-corpus datasets minus the held-out mean, so a spread of `s` in
# ONE in-corpus dataset's baseline macro-AUROC moves the gap by s/6. The widest
# measured spread is chapman's 0.006610, giving 0.001102. The observed
# artifact-to-artifact difference of 2.9e-04 sits comfortably inside it, so the
# self-check PASSES -- it was the claim that was wrong, not the harness.
#
# A CONSEQUENCE THE PAPER HAS TO CARRY. ECG-FM's reported real-minus-placebo
# difference under the strong comparator is +0.0010, which is smaller than this
# tolerance. That difference is therefore not a measured quantity and must not
# be read as one; it is consistent with zero, which is what the paper concludes
# anyway. ST-MEM's is -0.0451, some forty times the tolerance.
SELF_CHECK_TOLERANCE = 0.0011016164897737861


def assert_self_check(result: dict, reference: pathlib.Path, model: str,
                      tolerance: float = SELF_CHECK_TOLERANCE) -> dict:
    """Compare a self-check gap against the real arm's, and refuse on a miss."""
    ref = json.loads(reference.read_text())
    try:
        ref_gap = float(ref["models"][model]["gap"])
    except (KeyError, TypeError) as exc:
        raise SystemExit(
            f"{reference} has no gap for model {model!r} ({exc}); the "
            f"self-check has nothing to check against and must not be "
            f"reported as having passed.")
    delta = abs(float(result["gap"]) - ref_gap)
    verdict = {"reference": str(reference), "reference_gap": ref_gap,
               "self_check_gap": float(result["gap"]), "abs_difference": delta,
               "tolerance": tolerance, "passed": bool(delta <= tolerance)}
    if not verdict["passed"]:
        raise SystemExit(
            f"SELF-CHECK FAILED. The placebo harness run with the PRETRAINED "
            f"tag returned a gap of {result['gap']:+.6f} against the real "
            f"arm's {ref_gap:+.6f} in {reference} -- a difference of "
            f"{delta:.6f}, outside the {tolerance:.6f} that the comparator's "
            f"own nondeterminism accounts for (scripts/diagnose_determinism.py, "
            f"job 1887291). The two arms are supposed to be the same "
            f"computation. No placebo number from this run may be read. Do not "
            f"raise the tolerance to make this pass: it is derived from a "
            f"measurement, not chosen.")
    return verdict


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fm-tag", default="ecg_fm_randinit",
                    help="embedding directory for the foundation-model arm")
    ap.add_argument("--baseline-tag", default="ecg_fm",
                    help="prepared-signal directory for the baseline arm; keep "
                         "this at the PRETRAINED model so the comparator is "
                         "identical to the real run")
    ap.add_argument("--model", default="ecg_fm",
                    help="model whose E1 map row supplies the in-corpus / "
                         "held-out partition")
    ap.add_argument("--arch", default="small",
                    help="supervised comparator architecture; must match the "
                         "run_probes.py arm this placebo is the control for")
    ap.add_argument("--recipe", default="original",
                    choices=("original", "strong"),
                    help="training loop for the comparator")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--label-patients", type=int, default=None,
                    help="equal per-dataset patient budget for BOTH arms; must "
                         "match the run_probes.py arm this placebo controls "
                         "for. A low-budget real arm read without its own "
                         "matched placebo repeats exactly the error the "
                         "placebo was introduced to catch.")
    ap.add_argument("--label-fraction", type=float, default=1.0,
                    help="SECONDARY fractional budget for BOTH arms; must "
                         "match the run_probes.py arm this placebo controls "
                         "for. See run_probes.py for why the absolute budget "
                         "is preferred.")
    ap.add_argument("--min-steps", type=int, default=None,
                    help="floor on the comparator's optimiser steps, raising "
                         "its epoch count when the label budget is small. "
                         "Without it a 101-layer net given 100 patients at "
                         "batch 128 trains for 30 steps and the probe wins on "
                         "optimisation, not pretraining. The sweep uses 1000, "
                         "the step count of the smallest full-label arm.")
    ap.add_argument("--self-check-against", default=None, metavar="FILENAME",
                    help="a probes artifact under <results>/e2/ whose gap this "
                         "run must reproduce. Only meaningful when --fm-tag is "
                         "the PRETRAINED tag, which makes this driver compute "
                         "the real arm through the placebo code path. Turns "
                         "the self-check from a line of output somebody has to "
                         "read into a non-zero exit: a harness that does not "
                         "reproduce the real arm invalidates every placebo "
                         "number from the same run, and that must not depend "
                         "on anyone noticing.")
    ap.add_argument("--out", default="placebo.json")
    args = ap.parse_args()
    if args.label_patients is not None and args.label_fraction != 1.0:
        ap.error("--label-patients and --label-fraction are two different "
                 "budgets; pass one.")
    if ((args.arch, args.recipe) != ("small", "original")
            or args.label_fraction != 1.0
            or args.label_patients is not None) and args.out == "placebo.json":
        ap.error("refusing to overwrite placebo.json with a non-default "
                 "comparator: pass --out (e.g. placebo_xresnet1d101.json). "
                 "The two files answer different questions and are otherwise "
                 "indistinguishable.")

    # Only the datasets that can enter THIS model's estimand, using
    # run_probes._in_estimand itself rather than a copy of the rule -- two
    # copies is how the real arm and the placebo end up computed over
    # different cells, which would make them incomparable in a way no test
    # output would show. The placebo must be computed over exactly the
    # same cells as the real arm or the two are not comparable -- and for
    # st_mem the refused cells (ptbxl, cpsc, both EVALUATED) have no embeddings
    # at all, so an unfiltered run dies on a file whose absence is correct.
    model_datasets = [ds for ds in DATASETS if _in_estimand(args.model, ds)]

    cached = load_placebo_predictions(
        args.fm_tag, args.baseline_tag, model_datasets, arch=args.arch,
        recipe=args.recipe, epochs=args.epochs, batch_size=args.batch_size,
        label_fraction=args.label_fraction,
        label_patients=args.label_patients, min_steps=args.min_steps)
    fm_scores = scores_from_predictions(cached, "fm")
    baselines = scores_from_predictions(cached, "baseline")

    result = assemble_model_result(args.model, model_datasets, fm_scores, baselines)
    result["ci"] = estimand_ci(args.model, cached)
    result["provenance"] = comparator_provenance(
        args.fm_tag, args.baseline_tag, args.model, args.arch, args.recipe,
        args.epochs, args.batch_size, args.label_fraction,
        args.label_patients, args.min_steps)

    ci = result["ci"]
    print(f"PLACEBO ({args.fm_tag} vs baseline on {args.baseline_tag} signals, "
          f"{args.model} partition)")
    print(f"  gap = {result['gap']:+.4f} [95% CI {ci['lo']:+.4f}, {ci['hi']:+.4f}]"
          + ("  -- CI covers zero" if ci["covers_zero"] else ""))
    print("  per-dataset advantage over baseline:")
    for side in ("in_corpus", "held_out"):
        for ds, v in sorted(result[side].items(), key=lambda kv: -kv[1]):
            print(f"    {ds:<12} {v:+.4f}   ({side})")

    out = results_root() / "e4"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"placebo": result,
               "baselines": nullify_non_finite(baselines)}
    if args.self_check_against:
        ref = results_root() / "e2" / args.self_check_against
        payload["self_check"] = assert_self_check(result, ref, args.model)
        v = payload["self_check"]
        print(f"  SELF-CHECK PASSED: gap {v['self_check_gap']:+.6f} against "
              f"{v['reference_gap']:+.6f}, difference {v['abs_difference']:.6f} "
              f"<= tolerance {v['tolerance']:.6f}")
    write_json(out / args.out, payload)
    print(f"  wrote {out / args.out}")


if __name__ == "__main__":
    main()
