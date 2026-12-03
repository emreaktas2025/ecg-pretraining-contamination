"""E8 -- the primary estimand a second time, with the encoder fine-tuned.

WHAT CHANGES AND WHAT DOES NOT. Exactly one thing changes: the FM arm's
predictions come from an encoder fine-tuned end to end rather than from a
logistic regression on frozen embeddings. The partition, the comparator, the
folds, the like-for-like class intersection, the estimand and the
patient-level bootstrap are the same objects the probe arm uses, unmodified.

THE COMPARATOR IS PRE-COMMITTED and is not retrained here. docs/PREREGISTRATION.md
fixes it as ``xresnet1d101`` under the strong recipe at the same budget, which
is already cached from E2 -- so the fine-tuned arm is compared against
literally the same comparator predictions the probe arm was, and
``Delta - Delta_placebo`` cancels it exactly for the reason
``sec:decomp`` gives. The defaults below are that comparator; changing them
needs ``--out`` to say so.

EVERY ARM HAS A MATCHED PLACEBO. ``--fm-tag ecg_fm_randinit`` fine-tunes a
RANDOM-INIT encoder under the identical recipe. A fine-tuned random encoder is
still a valid control: it has never seen an ECG, so it cannot have been
contaminated by one, and anything it reports is the partition and the
comparator. Running the real arm without it would repeat the error this whole
study exists to name -- and would repeat it in the one regime where nobody has
checked.

WHAT THIS COSTS, so the number is not a surprise: 5 folds x 7 datasets x 2
encoders = 70 end-to-end fine-tuning runs. The prediction cache is per
(arm, tag, dataset), so a preempted job resumes at the dataset boundary rather
than from the start.
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import pathlib
import sys

import numpy as np

_SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))


def _load(name: str):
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
    "run_placebo bound a different run_probes instance than this driver uses")

from ecgcontam.models import finetune as ft  # noqa: E402
from ecgcontam.models.registry import MODELS, load_model  # noqa: E402
from ecgcontam.paths import results_root  # noqa: E402
from ecgcontam.serialize import nullify_non_finite, write_json  # noqa: E402
from ecgcontam.stats.bootstrap import DatasetPredictions  # noqa: E402

logger = logging.getLogger("finetune")
OUT_SUBDIR = "e8"


def load_finetune_predictions(*, fm_tag: str, baseline_tag: str,
                              datasets: list[str],
                              arch: str, recipe: str, epochs: int,
                              batch_size: int,
                              ft_epochs: int, ft_batch_size: int, ft_lr: float,
                              seed: int, device: str,
                              clip_grad_norm: float | None = None,
                              encoder_lr_divisor: float | None = None,
                              label_patients: int | None = None,
                              ft_min_steps: int | None = None,
                              baseline_min_steps: int | None = None
                              ) -> dict[str, DatasetPredictions]:
    """Same shape as run_probes.load_dataset_predictions, FM arm fine-tuned."""
    spec = MODELS[baseline_tag.replace("_randinit", "")]
    cached = {}
    for ds in datasets:
        def _fm(y, g, ds=ds):
            # BASELINE_TAG, never fm_tag. Prepared signals are the model's
            # preprocessing of the raw recording and do not depend on the
            # weights, which is why the extraction job saves them only on the
            # pretrained pass -- <results>/prepared/ecg_fm_randinit does not
            # exist and never will. Reading fm_tag here would have crashed the
            # placebo arm on np.load, hours into a job, after the real arm had
            # already succeeded.
            #
            # It is also the right input on the merits: the placebo must see
            # exactly the records the real arm saw, differing only in the
            # encoder's weights.
            signals = np.load(run_probes.prepared_signals_path(baseline_tag, ds))
            random_init = fm_tag.endswith("_randinit")
            return ft.finetune_oof_predictions(
                signals, y, g,
                encoder_factory=lambda: load_model(
                    spec, random_init=random_init, seed=seed),
                spec=spec, epochs=ft_epochs, batch_size=ft_batch_size,
                lr=ft_lr, seed=seed, device=device,
                clip_grad_norm=clip_grad_norm,
                encoder_lr_divisor=(encoder_lr_divisor
                                    if encoder_lr_divisor is not None
                                    else ft.ENCODER_LR_DIVISOR),
                label_patients=label_patients,
                min_steps=ft_min_steps)

        def _baseline(y, g, ds=ds):
            # baseline_tag, never fm_tag -- the comparator trains on the
            # PRETRAINED model's prepared signals so both arms of the placebo
            # see identical inputs, and so this is bit-for-bit the call E2
            # already made and already cached.
            return run_probes.compute_baseline_predictions(
                baseline_tag, ds, y, g, arch=arch, recipe=recipe,
                epochs=epochs, batch_size=batch_size)

        cached[ds] = run_probes.cached_dataset_predictions(
            fm_tag=fm_tag, baseline_tag=baseline_tag, dataset=ds,
            arch=arch, recipe=recipe, epochs=epochs, batch_size=batch_size,
            label_fraction=1.0, label_patients=label_patients,
            min_steps=baseline_min_steps,
            load_labels=lambda ds=ds: run_probes._labels_and_groups(
                baseline_tag, ds),
            build_fm=_fm, build_baseline=_baseline,
            # signals_tag=baseline_tag matches what _fm actually opens.
            fm_key=run_probes.finetune_cache_key(
                fm_tag=fm_tag, baseline_tag=baseline_tag, dataset=ds,
                epochs=ft_epochs, batch_size=ft_batch_size, lr=ft_lr,
                n_splits=ft.N_SPLITS, seed=seed,
                clip_grad_norm=clip_grad_norm,
                encoder_lr_divisor=encoder_lr_divisor,
                label_patients=label_patients,
                ft_min_steps=ft_min_steps))
    return cached


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ecg_fm",
                    help="the model whose partition defines the estimand")
    ap.add_argument("--fm-tag", default=None,
                    help="encoder directory for the FM arm; "
                         "<model>_randinit runs the matched placebo")
    ap.add_argument("--baseline-tag", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    # The PRE-COMMITTED comparator. Defaults are xresnet1d101/strong/128.
    ap.add_argument("--arch", default="xresnet1d101")
    ap.add_argument("--recipe", default="strong")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    # The PRE-COMMITTED fine-tuning recipe, from models/finetune.py.
    ap.add_argument("--ft-epochs", type=int, default=ft.EPOCHS)
    ap.add_argument("--ft-batch-size", type=int, default=ft.BATCH_SIZE)
    ap.add_argument("--ft-lr", type=float, default=ft.HEAD_LR)
    # Amendment A1 (docs/PREREGISTRATION.md). Default None = the pre-committed
    # recipe, so an unflagged run still reproduces results/e8/finetune.json
    # from cache. Pass --ft-clip 1.0 for the amended arm.
    # A2 (docs/PREREGISTRATION.md). None = the pre-committed divisor of 10, so an
    # unflagged run keeps hashing to the cached predictions.
    # E14. --label-patients is an ABSOLUTE patient count and applies to both
    # arms; the two floors are separate because the two models are.
    ap.add_argument("--label-patients", type=int, default=None)
    ap.add_argument("--ft-min-steps", type=int, default=None,
                    help=f"FM-arm optimiser-step floor; E14 uses "
                         f"{ft.FT_MIN_STEPS}")
    ap.add_argument("--min-steps", type=int, default=None,
                    dest="baseline_min_steps",
                    help="comparator step floor; E2's sweep used 1000 and "
                         "reusing that value reuses its cached predictions")
    ap.add_argument("--ft-encoder-div", type=float, default=None,
                    help="encoder LR divisor; amendment A2 is "
                         f"{ft.A2_ENCODER_LR_DIVISOR}. Omitted = "
                         f"{ft.ENCODER_LR_DIVISOR}, pre-committed")
    ap.add_argument("--ft-clip", type=float, default=None,
                    help="clip gradients to this norm (amendment A1: "
                         f"{ft.CLIP_GRAD_NORM}); omitted = unclipped, the "
                         "pre-committed recipe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    # THE ESTIMAND IS A MEAN OVER DATASETS AND CANNOT BE COMPUTED FROM ONE.
    # The per-dataset cluster jobs exist to fill the prediction cache; a final
    # pass over all seven assembles the arm. Without this flag a one-dataset
    # run reaches assemble_model_result with an empty held-out arm and raises
    # AFTER paying for five folds of fine-tuning.
    ap.add_argument("--cache-only", action="store_true",
                    help="compute and cache predictions, then stop without "
                         "assembling an estimand or writing an artifact")
    ap.add_argument("--out", default="finetune.json")
    args = ap.parse_args()

    baseline_tag = args.baseline_tag or args.model
    fm_tag = args.fm_tag or args.model
    is_placebo = fm_tag != baseline_tag
    datasets = args.datasets or run_probes.DATASETS

    default_comparator = (args.arch, args.recipe, args.epochs,
                          args.batch_size) == ("xresnet1d101", "strong", 30, 128)
    default_recipe = (args.ft_epochs, args.ft_batch_size, args.ft_lr,
                      args.ft_clip, args.ft_encoder_div,
                      args.label_patients) == (
        ft.EPOCHS, ft.BATCH_SIZE, ft.HEAD_LR, None, None, None)
    # --cache-only writes NO artifact, so an artifact-name guard cannot apply
    # to it. The smoke test found this in 23 seconds: it refused a one-epoch
    # cache-only run over a filename that run would never have touched. Worse,
    # the real job's PLACEBO arms are cache-only with the default --out, so
    # every one of them would have been refused four days into the queue.
    if not args.cache_only \
            and (is_placebo or not default_comparator or not default_recipe) \
            and args.out == "finetune.json":
        ap.error(
            "refusing to overwrite finetune.json with the placebo arm, a "
            "non-pre-committed comparator or a non-pre-committed fine-tuning "
            "recipe: pass --out (e.g. finetune_placebo.json). Every arm is "
            "reported and none may silently replace another.")

    cached = load_finetune_predictions(
        fm_tag=fm_tag, baseline_tag=baseline_tag, datasets=datasets,
        arch=args.arch, recipe=args.recipe, epochs=args.epochs,
        batch_size=args.batch_size, ft_epochs=args.ft_epochs,
        ft_batch_size=args.ft_batch_size, ft_lr=args.ft_lr,
        seed=args.seed, device=args.device, clip_grad_norm=args.ft_clip,
        encoder_lr_divisor=args.ft_encoder_div,
        label_patients=args.label_patients,
        ft_min_steps=args.ft_min_steps,
        baseline_min_steps=args.baseline_min_steps)

    if args.cache_only:
        logger.info("cache-only: predictions for %s are cached; no estimand "
                    "assembled and no artifact written", ", ".join(datasets))
        return

    fm_scores = run_probes.scores_from_predictions(cached, "fm")
    baselines = run_probes.scores_from_predictions(cached, "baseline")
    result = run_probes.assemble_model_result(args.model, datasets,
                                              fm_scores, baselines)
    result["ci"] = run_probes.estimand_ci(args.model, cached)

    payload = {
        "regime": "finetune",
        "arm": "placebo" if is_placebo else "real",
        "fm_tag": fm_tag,
        "baseline_tag": baseline_tag,
        "comparator": {"arch": args.arch, "recipe": args.recipe,
                       "epochs": args.epochs, "batch_size": args.batch_size},
        "finetune_recipe": {"epochs": args.ft_epochs,
                            "batch_size": args.ft_batch_size,
                            "lr": args.ft_lr,
                            "clip_grad_norm": args.ft_clip,
                            "amendment": (
                                "A2" if args.ft_encoder_div is not None
                                else "A1" if args.ft_clip is not None
                                else None),
                            "encoder_lr_divisor": (
                                args.ft_encoder_div
                                if args.ft_encoder_div is not None
                                else ft.ENCODER_LR_DIVISOR),
                            "n_splits": ft.N_SPLITS, "seed": args.seed,
                            "label_patients": args.label_patients,
                            "ft_min_steps": args.ft_min_steps,
                            "baseline_min_steps": args.baseline_min_steps},
        "models": {args.model: result},
        "scores": {"fm": nullify_non_finite(fm_scores),
                   "baseline": nullify_non_finite(baselines)},
    }

    ci = result["ci"]
    logger.info("%s: FINE-TUNED %sgap = %+.4f [95%% CI %+.4f, %+.4f] "
                "(b=%d%s)", args.model, "PLACEBO " if is_placebo else "",
                result["gap"], ci["lo"], ci["hi"], ci["b"],
                ", covers zero" if ci["covers_zero"] else "")

    out = results_root() / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / args.out, payload)
    print(f"wrote {out / args.out}")


if __name__ == "__main__":
    main()
