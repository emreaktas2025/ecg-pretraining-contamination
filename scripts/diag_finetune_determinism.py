"""E13 -- how reproducible is the FINE-TUNED arm, and what tolerance does that
imply for A2's estimand?

WHY THIS EXISTS. A2 reports Delta = +0.0059 real against -0.0083 placebo, a
difference of +0.0142. The paper's stated tolerance is +/-0.0011, and that
number was measured on the COMPARATOR under the probe pipeline -- five folds of
logistic regression on cached embeddings. The fine-tuned arm is five folds of
end-to-end training of an 85M-parameter encoder. Quoting +0.0142 against
+/-0.0011 would repeat 4754756 exactly: "The tolerance was measured on the wrong
comparator." So it is measured here instead, before any reading of A2 is written
down.

THE DIVISOR IS THE POINT, AND IT IS NOT 6 FOR EVERY DATASET.
``diagnose_determinism.py`` divides a single dataset's macro-AUROC spread by 6,
because the estimand averages six in-corpus datasets and a move in one of them
moves Delta by spread/6. The HELD-OUT arm is one dataset. A move in CODE-15%
moves Delta by the WHOLE spread, six times as far as the same move in-corpus, so
a tolerance measured only in-corpus would understate the estimand's true
sensitivity by that factor. Both are measured and the implied tolerance is the
larger of the two.

  code15     (held-out, 1 of 1)   implied estimand spread = spread / 1
  cpsc_extra (in-corpus, 1 of 6)  implied estimand spread = spread / 6

cpsc_extra is the in-corpus dataset measured because it contributes 60% of
A2's real-minus-placebo difference, so its own stability is what that difference
most depends on.

ONE FOLD, AND WHY THAT IS THE CONSERVATIVE CHOICE. Refitting five folds of
CODE-15% three times is ~12 GPU-hours. One fold is ~48 minutes. The five-fold
OOF macro-AUROC pools predictions from five independently trained models, so
fold-to-fold training noise partially averages out; a single fold's spread is
therefore expected to be the LARGER number, and a tolerance derived from it
errs toward calling a difference insignificant. That is the direction an honest
tolerance should err in, but it is an expectation about variance and not a
proof, and it is stated as such wherever this artifact is cited.

IDENTICAL SETTINGS, IDENTICAL SEED, REPEATED. Every repeat passes the same seed.
Any spread is therefore nondeterminism in the training itself -- cuDNN kernel
selection, atomics in a backward pass -- and not a seed effect. A spread of zero
is a real possible answer and would mean A2's difference can be read against the
probe arm's tolerance after all.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import run_probes  # noqa: E402

from ecgcontam.labels import CLASSES  # noqa: E402
from ecgcontam.models import finetune as ft  # noqa: E402
from ecgcontam.models.registry import MODELS, load_model  # noqa: E402
from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.scoring import per_class_auroc  # noqa: E402
from ecgcontam.serialize import nullify_non_finite, write_json  # noqa: E402

logger = logging.getLogger("diag_finetune_determinism")

# How far a one-dataset move travels into the estimand. Delta averages the six
# in-corpus datasets and subtracts the held-out arm, which is CODE-15% alone.
ESTIMAND_WEIGHT = {"code15": 1.0,
                   "ptbxl": 1 / 6, "cpsc": 1 / 6, "cpsc_extra": 1 / 6,
                   "chapman": 1 / 6, "ningbo": 1 / 6, "georgia": 1 / 6}


def refit_macros(model: str, dataset: str, *, repeats: int, random_init: bool,
                 clip: float, lr: float, encoder_div: float, epochs: int,
                 batch_size: int, seed: int, device: str) -> list[float]:
    spec = MODELS[model]
    signals = np.load(run_probes.prepared_signals_path(model, dataset))
    y, groups = run_probes._labels_and_groups(model, dataset)

    macros = []
    for rep in range(repeats):
        oof = ft.finetune_oof_predictions(
            signals, y, groups,
            encoder_factory=lambda: load_model(spec, random_init=random_init,
                                               seed=seed),
            spec=spec, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
            device=device, max_folds=1, clip_grad_norm=clip,
            encoder_lr_divisor=encoder_div)
        # per_class_auroc scores only the rows a prediction exists for,
        # which for a one-fold run is exactly that fold's test split.
        macro = per_class_auroc(y, oof)["macro"]
        macros.append(float(macro))
        logger.info("%s%s %s repeat %d: macro-AUROC %.8f", model,
                    "_randinit" if random_init else "", dataset, rep, macro)
    return macros


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    # code15 first: it carries weight 1.0, so if only one dataset finishes it
    # must be the one that decides the tolerance.
    ap.add_argument("--datasets", nargs="+", default=["code15", "cpsc_extra"])
    ap.add_argument("--repeats", type=int, default=3,
                    help="a spread needs at least 3; 2 points is a range")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--clip", type=float, default=ft.CLIP_GRAD_NORM)
    ap.add_argument("--lr", type=float, default=ft.A2_HEAD_LR)
    ap.add_argument("--encoder-div", type=float,
                    default=ft.A2_ENCODER_LR_DIVISOR)
    ap.add_argument("--epochs", type=int, default=ft.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=ft.BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="finetune_determinism.json")
    args = ap.parse_args()

    if args.repeats < 3:
        ap.error("--repeats must be at least 3: a spread of two points is a "
                 "range, and diagnose_determinism.py made the same refusal")

    report = {}
    for ds in args.datasets:
        macros = refit_macros(
            args.model, ds, repeats=args.repeats,
            random_init=args.random_init, clip=args.clip, lr=args.lr,
            encoder_div=args.encoder_div, epochs=args.epochs,
            batch_size=args.batch_size, seed=args.seed, device=args.device)
        spread = max(macros) - min(macros)
        weight = ESTIMAND_WEIGHT[ds]
        report[ds] = {
            "macro_aurocs": macros,
            "macro_auroc_spread": spread,
            "bit_reproducible": spread == 0.0,
            "estimand_weight": weight,
            "implied_estimand_spread": spread * weight,
            "arm_in_estimand": "held_out" if ds == "code15" else "in_corpus",
        }
        logger.info("  %-11s spread %.8f  weight %.4f  implied %.8f", ds,
                    spread, weight, spread * weight)

    tolerance = max(r["implied_estimand_spread"] for r in report.values())
    logger.info("")
    logger.info("IMPLIED FINE-TUNED ESTIMAND TOLERANCE: %.6f", tolerance)
    logger.info("A2's real-minus-placebo difference is +0.0142. It may be "
                "called larger than nondeterminism only if it exceeds the "
                "number above.")

    payload = {
        "diagnostic": "finetune_determinism",
        "explains": "the tolerance A2's +0.0142 must be read against",
        "model": args.model,
        "arm": "placebo" if args.random_init else "real",
        "recipe": {"amendment": "A2", "epochs": args.epochs,
                   "batch_size": args.batch_size, "lr": args.lr,
                   "clip_grad_norm": args.clip,
                   "encoder_lr_divisor": args.encoder_div,
                   "folds_run": 1, "repeats": args.repeats,
                   "seed": args.seed},
        "caveat": ("measured on one fold; the five-fold OOF pools five "
                   "independently trained models, so this is expected to be "
                   "an upper bound on the estimand's true spread -- an "
                   "expectation about variance, not a proof"),
        "datasets": report,
        "implied_estimand_tolerance": tolerance,
        "n_classes": len(CLASSES),
    }
    out = results_root() / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, nullify_non_finite(payload))
    logger.info("wrote %s", out / args.out)


if __name__ == "__main__":
    main()
