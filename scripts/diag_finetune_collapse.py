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


def curve_for(model: str, dataset: str, *, random_init: bool, epochs: int,
              batch_size: int, lr: float, seed: int, device: str) -> dict:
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
        device=device, on_epoch=on_epoch, max_folds=1)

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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="finetune_collapse.json")
    args = ap.parse_args()

    rows = [curve_for(args.model, ds, random_init=args.random_init,
                      epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, seed=args.seed, device=args.device)
            for ds in args.datasets]

    payload = {
        "diagnostic": "finetune_collapse",
        "explains": "results/e8/finetune.json: code15 advantage -0.3517",
        "model": args.model,
        "arm": "placebo" if args.random_init else "real",
        "recipe": {"epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr, "encoder_lr_divisor": ft.ENCODER_LR_DIVISOR,
                   "n_splits": ft.N_SPLITS, "folds_run": 1, "seed": args.seed},
        "datasets": rows,
    }
    out = results_root() / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, nullify_non_finite(payload))
    logger.info("wrote %s", out / args.out)


if __name__ == "__main__":
    main()
