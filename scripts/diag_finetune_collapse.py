"""Why the fine-tuned arm scores 0.6388 on CODE-15% and 0.9878 on CPSC.

E8's real arm reported Delta = +0.3346 [+0.3268, +0.3425], and the whole of it
is one cell: CODE-15%'s advantage is -0.3517, because the fine-tuned encoder
returns macro-AUROC 0.6388 there against the from-scratch comparator's 0.9905.
The failure is uniform across all six classes (0.6079, 0.6823, 0.6592, 0.6134,
0.6277, 0.6425), which is not what a class-specific weakness looks like, and
the comparator's 0.99 on the same folds, patients and labels proves the labels
are learnable. So the fine-tuning run did not learn them.

TWO HYPOTHESES, AND THE LOSS CURVE SEPARATES THEM.

  H1 -- it never learned. The loss is flat or noisy from the first epoch. That
        points at the data path: signals, padding, or the pooled representation
        reaching the head, at CODE-15%'s shape rather than PhysioNet's.
  H2 -- it learned and then diverged. The loss falls, then rises or goes
        non-finite. That points at the recipe: OneCycleLR's max_lr over
        ~25,600 steps, which is 4x the step count the recipe was ever
        exercised at before this run. CPSC is 6,877 records; CODE-15% is
        102,385 patients.

CPSC IS THE CONTROL, not an afterthought. Its fine-tuned arm scored 0.9878, so
its curve is what a healthy run of this exact recipe looks like. A CODE-15%
curve is uninterpretable without it.

WHY THIS INSTRUMENTS THE REAL LOOP. ``on_epoch`` was added to
``finetune_oof_predictions`` rather than reimplemented here. A private copy of
the recipe would produce a curve for a training run that never happened, which
is the failure mode this whole project exists to name.

THIS RUNS ONE FOLD (``max_folds=1``) AND WRITES NO PREDICTIONS. It calls
``finetune_oof_predictions`` directly, never ``cached_dataset_predictions``, so
nothing it does can enter the prediction cache E8's artifacts are assembled
from. It is a diagnostic and may not be cited as an arm.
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

from ecgcontam.models import finetune as ft  # noqa: E402
from ecgcontam.models.registry import MODELS, load_model  # noqa: E402
from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.serialize import nullify_non_finite, write_json  # noqa: E402

logger = logging.getLogger("diag_finetune_collapse")


def gate_a1(losses: list[float], epochs: int) -> dict:
    """docs/PREREGISTRATION.md, amendment A1's gate, as code rather than as a
    judgement: no post-peak epoch above 1.25x the run's minimum, and a final
    epoch within 1.10x it. Post-peak starts at OneCycleLR's pct_start=0.3,
    which is where every divergence in the unamended run began.

    The gate is on TRAINING STABILITY ONLY. It deliberately says nothing
    about AUROC or about the estimand: a recipe that trains stably and still
    scores below the probe arm is a result, not a failure."""
    peak = int(0.3 * epochs)
    lo = min(losses)

    # AGAINST THE RUNNING MINIMUM, not the global one. The first version of this
    # gate compared post-peak epochs to min(losses) and therefore FAILED cpsc,
    # whose loss descends monotonically to 0.019 -- for a healthy run the global
    # minimum is the last epoch, so every earlier epoch looks like a blow-up.
    # Fixed before any amended run, and validated against all four unamended
    # curves, whose healthy/diverged labels are not in dispute. The gate still
    # says nothing about AUROC or about the estimand.
    worst_ratio, worst_at = 0.0, None
    for i in range(1, len(losses)):
        ratio = losses[i] / max(min(losses[:i]), 1e-12)
        if ratio > worst_ratio:
            worst_ratio, worst_at = ratio, i
    no_blowup = worst_ratio <= 1.25
    settled = losses[-1] <= 1.10 * lo
    return {"peak_epoch_index": peak, "min_loss": lo,
            "worst_rise_ratio": worst_ratio, "worst_rise_epoch": worst_at,
            "final_loss": losses[-1], "final_over_min": losses[-1] / max(lo, 1e-12),
            "no_blowup": bool(no_blowup), "settled": bool(settled),
            "passes": bool(no_blowup and settled)}


def curve_for(model: str, dataset: str, *, random_init: bool, epochs: int,
              batch_size: int, lr: float, seed: int, device: str,
              clip_grad_norm: float | None = None,
              encoder_lr_divisor: float = ft.ENCODER_LR_DIVISOR) -> dict:
    spec = MODELS[model]
    signals = np.load(run_probes.prepared_signals_path(model, dataset))
    y, groups = run_probes._labels_and_groups(model, dataset)

    losses: list[dict] = []

    def on_epoch(fold: int, epoch: int, mean_loss: float) -> None:
        losses.append({"fold": fold, "epoch": epoch, "mean_loss": mean_loss})
        logger.info("%s%s %s fold %d epoch %d: mean loss %.6f",
                    model, "_randinit" if random_init else "", dataset,
                    fold, epoch, mean_loss)

    oof = ft.finetune_oof_predictions(
        signals, y, groups,
        encoder_factory=lambda: load_model(spec, random_init=random_init,
                                           seed=seed),
        spec=spec, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
        device=device, on_epoch=on_epoch, max_folds=1,
        clip_grad_norm=clip_grad_norm,
        encoder_lr_divisor=encoder_lr_divisor)

    # Records this one fold actually predicted, so the summary cannot be read
    # as covering the dataset.
    scored = int(np.isfinite(oof).any(axis=1).sum())
    steps_per_epoch = int(np.ceil((len(y) * (ft.N_SPLITS - 1) / ft.N_SPLITS)
                                  / batch_size))
    return {
        "dataset": dataset,
        "arm": "placebo" if random_init else "real",
        "n_records": len(y),
        "n_patients": len(np.unique(groups)),
        "fold0_records_scored": scored,
        "approx_steps_per_epoch": steps_per_epoch,
        "approx_total_steps": steps_per_epoch * epochs,
        "epochs": epochs,
        "losses": losses,
        "loss_first": losses[0]["mean_loss"] if losses else None,
        "loss_last": losses[-1]["mean_loss"] if losses else None,
        "loss_min": min((r["mean_loss"] for r in losses), default=None),
        "any_non_finite_loss": any(not np.isfinite(r["mean_loss"])
                                   for r in losses),
        "clip_grad_norm": clip_grad_norm,
        "encoder_lr_divisor": encoder_lr_divisor,
        "gate_a1": gate_a1([r["mean_loss"] for r in losses], epochs)
                   if losses else None,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm")
    # CODE-15% is the collapse; CPSC is the control. Order matters only in that
    # a wall-clock kill should leave the cheap control done, not pending.
    ap.add_argument("--datasets", nargs="+", default=["cpsc", "code15"])
    ap.add_argument("--random-init", action="store_true",
                    help="run the placebo encoder's curve instead, to say "
                         "whether the collapse is specific to the pretrained "
                         "checkpoint or is the recipe at this scale")
    ap.add_argument("--epochs", type=int, default=ft.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=ft.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=ft.HEAD_LR)
    ap.add_argument("--encoder-div", type=float,
                    default=ft.ENCODER_LR_DIVISOR,
                    help=f"encoder LR divisor; A2 is "
                         f"{ft.A2_ENCODER_LR_DIVISOR}")
    ap.add_argument("--clip", type=float, default=None,
                    help="gradient clip norm; amendment A1 is "
                         f"{ft.CLIP_GRAD_NORM}. Omitted = the unamended "
                         "recipe that diverged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="finetune_collapse.json")
    args = ap.parse_args()

    rows = [curve_for(args.model, ds, random_init=args.random_init,
                      epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, seed=args.seed, device=args.device,
                      clip_grad_norm=args.clip,
                      encoder_lr_divisor=args.encoder_div)
            for ds in args.datasets]

    payload = {
        "diagnostic": "finetune_collapse",
        "explains": "results/e8/finetune.json: code15 advantage -0.3517",
        "model": args.model,
        "arm": "placebo" if args.random_init else "real",
        "recipe": {"epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr, "clip_grad_norm": args.clip,
                   "amendment": (
                       "A2" if args.encoder_div != ft.ENCODER_LR_DIVISOR
                       else "A1" if args.clip is not None else None),
                   "encoder_lr_divisor": args.encoder_div,
                   "n_splits": ft.N_SPLITS, "folds_run": 1, "seed": args.seed},
        "datasets": rows,
    }
    out = results_root() / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, nullify_non_finite(payload))
    for r in rows:
        g = r.get("gate_a1") or {}
        # worst_rise_ratio, not post_peak_max: the latter was the FIRST,
        # wrong gate criterion and this line kept printing it as nan after
        # the criterion was corrected.
        logger.info("GATE %s %s: passes=%s (rise %.2f at epoch %s, "
                    "final/min %.2f, min %.4f -> final %.4f)",
                    r["dataset"], r["arm"], g.get("passes"),
                    g.get("worst_rise_ratio", float("nan")),
                    g.get("worst_rise_epoch"),
                    g.get("final_over_min", float("nan")),
                    g.get("min_loss", float("nan")),
                    g.get("final_loss", float("nan")))
    logger.info("wrote %s", out / args.out)


if __name__ == "__main__":
    main()
