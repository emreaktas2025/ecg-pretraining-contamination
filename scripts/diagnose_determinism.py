"""Is the supervised comparator bit-reproducible? Where it is not, by how much?

WHY THIS EXISTS. ``scripts/slurm/placebo_diag.sh`` asserts that
``run_placebo.py --fm-tag ecg_fm`` is "identical to run_probes.py by
construction" and that its output "is the licence for reading the real
placebo." The two artifacts do not agree:

    results/e2/probes.json          gap 0.07374205408489719   (2026-08-31)
    results/e4/placebo_selfcheck.json  gap 0.07403278289526517   (2026-09-01)

The disagreement is NOT diffuse. Six of the seven datasets reproduce to the
last digit in both arms. Every difference in the estimand is chapman's
supervised baseline, and it accounts for the gap difference exactly:

    chapman baseline macro   0.965147882057002 - 0.9634035091947941
                           = 0.0017443728622079
    chapman advantage        differs by the same 0.0017443728622079, opposite
                             sign (the probe arm is bit-identical)
    estimand gap             differs by 0.0017443728622079 / 6 in-corpus
                             datasets = 0.00029072881036798, which is the
                             observed 2.907e-04 to every digit.

The inputs were ruled out first: chapman's signals.npy, embeddings.npy,
labels.npy and patient_ids.npy on /scratch all carry mtime 2026-08-29 01:17
and were not touched between the two runs. Only ningbo's labels changed
(2026-08-31, the relabel) and ningbo's baseline reproduces exactly, so both
runs already used the corrected labels.

That leaves nondeterminism in ``train_baseline``. ``models/baseline.py`` sets
``torch.manual_seed(seed)`` and nothing else: neither
``torch.backends.cudnn.deterministic`` nor ``torch.use_deterministic_algorithms``
is set, so cuDNN is free to pick a convolution backward kernel that accumulates
with atomics. Which kernel it picks is chosen per shape by a heuristic, so
"deterministic on six datasets and not on the seventh" is the expected
signature rather than a contradiction -- but it is a hypothesis, and the
project does not report hypotheses as findings.

AND THE PAPER REPORTED IT AS ONE ANYWAY. The sentence above was written
before the first run of this script and was careful. The paper then said
"this IS cuDNN selecting a nondeterministic convolution kernel for some
tensor shapes and not others", on the strength of a dataset-specific
signature that is consistent with the hypothesis and does not test it. The
claim has been withdrawn there, and ``--deterministic`` below now exists so
that the question can be settled rather than restated: force the flag, refit,
and see whether chapman becomes bit-reproducible. It is the cheapest
discriminating experiment available and it should have been in the first
version of this script.

WHAT THIS SCRIPT DOES. Runs ``compute_baseline_predictions`` TWICE in one
process, on the same data, with the same seeds, and reports whether the two
passes are bit-identical. It runs on chapman, which disagreed, and on a
CONTROL dataset that agreed. The control is the load-bearing half: chapman
differing on its own is also consistent with the whole pipeline being
irreproducible and six datasets having matched by accident, which no honest
tolerance could be written against.

    chapman irreproducible, control reproducible
        -> shape-dependent cuDNN nondeterminism, confined and measurable.
           placebo_diag.sh's "identical by construction" is false as written
           and must be replaced by a stated tolerance derived from THIS
           measurement, not from the 2.9e-04 the two artifacts happen to show.

    both reproducible
        -> the difference came from somewhere else and is still unexplained.
           Nothing may be softened.

    both irreproducible
        -> the six matching datasets need their own explanation before any
           number in the ledger is trusted.

This is a diagnostic. It writes to <results>/e4/ and enters no estimand.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.scoring import mean_over_seeds_auroc  # noqa: E402
from ecgcontam.serialize import write_json  # noqa: E402
from run_probes import (compute_baseline_predictions,  # noqa: E402
                        _labels_and_groups)

logger = logging.getLogger("determinism")


def _compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Bit-identity first, then the size of the difference if it is not.

    NaN is meaningful here and must compare equal to NaN: predictions are NaN
    outside each seed's own holdout, and those positions are structural, not
    values. ``np.array_equal(equal_nan=True)`` is the exact test; the
    magnitudes below are taken over the finite positions only.
    """
    assert a.shape == b.shape, f"shape changed between passes: {a.shape} {b.shape}"
    identical = bool(np.array_equal(a, b, equal_nan=True))
    finite = np.isfinite(a) & np.isfinite(b)
    if not bool(np.array_equal(np.isfinite(a), np.isfinite(b))):
        return {"bit_identical": False, "nan_pattern_changed": True}
    d = np.abs(a[finite] - b[finite])
    return {"bit_identical": identical,
            "nan_pattern_changed": False,
            "n_finite": int(finite.sum()),
            "n_differing": int((d > 0).sum()),
            "max_abs_diff": float(d.max()) if d.size else 0.0,
            "mean_abs_diff": float(d.mean()) if d.size else 0.0}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    ap.add_argument("--datasets", nargs="+", default=["chapman", "ptbxl"],
                    help="the dataset that disagreed, plus at least one that "
                         "agreed. Dropping the control makes the result "
                         "uninterpretable -- see this script's docstring.")
    # The defaults reproduce probes.json's comparator: the ORIGINAL small
    # untuned CNN. The disagreement is in that artifact, so the diagnosis must
    # be run at those settings and not at the stronger comparator's.
    ap.add_argument("--arch", default="small")
    ap.add_argument("--recipe", default="original")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--passes", type=int, default=2,
                    help="how many times to refit each dataset. Two answers "
                         "'is it reproducible'; the ESTIMAND's tolerance needs "
                         "a spread, and a spread of two points is a range with "
                         "one degree of freedom. Three is the cheapest number "
                         "that is not that.")
    # THE DISCRIMINATING TEST, which the original version of this script did
    # not have. Running the same comparison with cuDNN forced deterministic
    # answers the question the docstring above explicitly leaves open: if
    # chapman becomes bit-reproducible under this flag and stays
    # irreproducible without it, the cause IS cuDNN kernel selection. If it
    # stays irreproducible, the cause is something else and the candidate we
    # favoured is dead. Either way the tolerance is unaffected -- it is
    # derived from the measured spread, not from the explanation.
    #
    # Until this was run, the paper asserted the cuDNN mechanism as fact on
    # the strength of the dataset-specific signature alone. It has been
    # corrected to say we did not test it.
    ap.add_argument("--deterministic", action="store_true",
                    help="force torch.use_deterministic_algorithms and "
                         "cudnn.deterministic before refitting")
    ap.add_argument("--out", default="determinism_diag.json")
    args = ap.parse_args()

    # The GPU model goes in the artifact's environment block because cuDNN
    # selects kernels per DEVICE as well as per shape. Two arms compared
    # across different hardware do not isolate the flag, and the first attempt
    # at this comparison did exactly that.
    if args.deterministic:
        # benchmark=False as well: the autotuner picks kernels by timing, so
        # leaving it on would let run-to-run timing noise choose a different
        # algorithm and reintroduce exactly what this flag exists to exclude.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        logger.info("forced deterministic algorithms (warn_only): an op with "
                    "no deterministic implementation warns rather than "
                    "raising, and the warning is the finding")

    if len(args.datasets) < 2:
        ap.error("pass at least two datasets: one that disagreed and one that "
                 "agreed. A single-dataset run cannot distinguish confined "
                 "nondeterminism from a pipeline that never reproduces.")

    env = {"torch": torch.__version__,
           "cuda": torch.version.cuda,
           "device": ("cuda" if torch.cuda.is_available() else "cpu"),
           "gpu": (torch.cuda.get_device_name(0)
                   if torch.cuda.is_available() else None),
           "cudnn_enabled": bool(torch.backends.cudnn.enabled),
           "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
           "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
           "forced_deterministic": bool(args.deterministic),
           "deterministic_algorithms": bool(
               torch.are_deterministic_algorithms_enabled())}
    logger.info("environment: %s", json.dumps(env))

    report = {}
    for ds in args.datasets:
        y, g = _labels_and_groups(args.model, ds)
        passes, macros = [], []
        for attempt in range(1, args.passes + 1):
            logger.info("%s: pass %d/%d", ds, attempt, args.passes)
            pred = compute_baseline_predictions(
                args.model, ds, y, g, arch=args.arch, recipe=args.recipe,
                epochs=args.epochs, batch_size=args.batch_size)
            passes.append(pred)
            # The SCORE, not just the predictions. Bit-identity answers
            # "is it reproducible"; the estimand is a mean of advantages built
            # from macro-AUROCs, so its run-to-run tolerance is a function of
            # how much THIS number moves, not of how much the logits move. The
            # two are very different: on chapman every one of 61,500 finite
            # predictions differed with a mean absolute difference of 1.80,
            # and the resulting macro-AUROC moved by 0.0017.
            macros.append(float(mean_over_seeds_auroc(y, pred)["macro"]))
        report[ds] = _compare(passes[0], passes[-1])
        report[ds]["n_passes"] = args.passes
        report[ds]["macro_auroc_per_pass"] = macros
        spread = max(macros) - min(macros)
        report[ds]["macro_auroc_spread"] = spread
        # The estimand is mean(advantage | in-corpus) - mean(... | held-out)
        # over six in-corpus datasets, and the advantage is
        # (probe - baseline), so a move of `spread` in ONE in-corpus dataset's
        # baseline moves the estimand by spread/6. Stated here rather than
        # left for a reader to derive from two artifacts that happen to differ.
        report[ds]["implied_estimand_spread"] = spread / 6.0
        report[ds]["forced_deterministic"] = bool(args.deterministic)
        logger.info("%s: %s", ds, json.dumps(report[ds]))

    reproducible = {ds: r["bit_identical"] for ds, r in report.items()}
    logger.info("\n=== bit-identical across passes in one process ===")
    for ds, ok in reproducible.items():
        r = report[ds]
        logger.info("  %-10s %-3s  macro-AUROC %s  spread %.6f  "
                    "-> estimand +/- %.6f", ds, "YES" if ok else "NO",
                    " ".join(f"{m:.6f}" for m in r["macro_auroc_per_pass"]),
                    r["macro_auroc_spread"], r["implied_estimand_spread"])
    worst = max(r["implied_estimand_spread"] for r in report.values())
    logger.info("\nTOLERANCE for the self-check: the estimand cannot be "
                "expected to reproduce closer than %.6f, taken from the "
                "widest single-dataset macro-AUROC spread measured here. "
                "placebo_diag.sh's claim that the self-check is 'identical to "
                "run_probes.py by construction' is false for any dataset whose "
                "row above reads NO.", worst)

    out = results_root() / "e4"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, {"environment": env,
                                "comparator": {"arch": args.arch,
                                               "recipe": args.recipe,
                                               "epochs": args.epochs,
                                               "batch_size": args.batch_size},
                                "model": args.model,
                                "per_dataset": report,
                                "implied_estimand_tolerance": max(
                                    r["implied_estimand_spread"]
                                    for r in report.values())})
    print(f"wrote {out / args.out}")


if __name__ == "__main__":
    main()
