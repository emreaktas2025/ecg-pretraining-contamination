"""E8 -- the fine-tuning arm. The encoder moves; everything else does not.

WHY THIS ARM EXISTS. Every number in this study so far comes from a linear
probe on frozen embeddings. The benchmarks under audit mostly FINE-TUNE. A
contamination effect could live in the fine-tuning regime and be invisible to
a frozen probe, which would mean the estimand answers a question adjacent to
the one the field asks. This arm is what lets the paper claim its null is
about pretraining contamination rather than about linear probes.

WHAT IS HELD FIXED, so that the only thing that changes is the regime:

  * the partition (``corpora.partition_side``),
  * the comparator -- PRE-COMMITTED in docs/PREREGISTRATION.md as the same
    ``xresnet1d101`` under the strong recipe at the same budget, already
    cached, not retrained here,
  * the folds -- the probe's own ``GroupKFold(5)`` over patient ids, which is
    deterministic in ``groups`` alone and does not depend on the labels or on
    any seed, so the two regimes are scored on exactly the same held-out
    records,
  * the estimand, the like-for-like class intersection, and the patient-level
    bootstrap, all of which consume an ``(n_records, n_classes)`` array of
    out-of-fold predictions and neither know nor care how it was produced,
  * the placebo: a random-init encoder fine-tuned under this identical recipe.
    A fine-tuned random encoder is still a valid control, and it is the only
    thing that can say whether a fine-tuned effect is pretraining or the
    partition.

THE RECIPE, PRE-COMMITTED HERE BEFORE THE FIRST RUN. This project has spent
its history discovering that a comparator chosen after seeing the data is not
a comparator, so the fine-tuning hyperparameters are fixed in this docstring
and in the defaults below, chosen a priori from standard practice and NOT
tuned against any outcome:

  * head: one linear layer, ``embed_dim -> len(CLASSES)``, on the pooled
    representation -- functionally identical to the probe's, so the ONLY
    difference between the two regimes is whether the encoder's weights move,
  * loss: ``BCEWithLogitsLoss`` with per-class ``pos_weight``, as in the
    strong comparator recipe,
  * optimiser: AdamW with a one-cycle schedule and DISCRIMINATIVE learning
    rates -- the head at ``lr``, the encoder at ``lr / 10``. Fine-tuning a
    pretrained encoder at the head's rate destroys it in the first epochs,
    which would turn this arm into an expensive way to measure catastrophic
    forgetting,
  * 10 epochs, batch 32. Ten rather than the comparator's thirty because
    fine-tuning a pretrained encoder converges far faster than training a CNN
    from scratch, and because 30 would triple an arm that already costs
    5 folds x 7 datasets x 2 encoders.

The same recipe runs on the pretrained and the random-init arm. That is what
makes the comparison fair whatever the recipe's absolute merits: a recipe that
flatters pretrained encoders flatters the placebo equally, and the estimand is
a difference of differences.

FIDELITY TO THE PROBE'S NaN SEMANTICS. ``probes.linear._probe`` leaves a
class's prediction NaN for a fold whose training split is single-valued in
that class, and NaN for a class that is degenerate overall. This reproduces
both. Getting it wrong would let the fine-tuned arm score classes the probe
arm could not, silently changing the class intersection that
``like_for_like_advantage`` averages over -- and the two regimes would then be
compared over different classes while appearing to be compared over the same
ones.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn

from ..labels import CLASSES
from ..sampling import subsample_patients
from .embed import _call_model
from .registry import ModelSpec, pool_output, to_model_input

# The pre-committed recipe. Changing any of these after an E8 artifact exists
# is a new experiment, not a better one, and must be reported as such.
EPOCHS = 10
BATCH_SIZE = 32
HEAD_LR = 1e-3
ENCODER_LR_DIVISOR = 10.0
N_SPLITS = 5

# THE AMENDED RECIPE (docs/PREREGISTRATION.md, amendment A1). Separate constants, not
# an edit to the five above, because the pre-committed recipe's artifact exists
# and must stay reproducible: results/e8/finetune.json and its placebo were
# produced by the values above and are reported as what a pre-registered recipe
# delivered. An amendment that overwrote them would erase the failure it exists
# to answer.
#
# WHAT THE DIAGNOSTIC FOUND (results/diagnostics/finetune_collapse*.json).
# Training loss falls for two or three epochs and then explodes and flatlines:
# code15 0.369 -> 1.479 in both arms, ningbo 0.360 -> 0.917 in the placebo.
# Onset is epoch 3 of 10 in all three divergent runs, which is exactly
# OneCycleLR's default pct_start=0.3 LR peak. It bites only where the schedule
# is long, because the number of updates spent near max_lr scales with the
# training set: ~500 for chapman, ~5,000 for code15. cpsc and chapman descend
# cleanly on the same recipe. This is LR-peak divergence, not a data path.
#
# CLIPPING IS THE TARGETED REMEDY: it bounds the update at the peak without
# reducing supervision. A step cap would also stop the divergence and was
# rejected -- the comparator is not step-capped (xresnet1d101 trains ~19,200
# steps on code15), so capping only the FM arm would bias the advantage against
# it on exactly the largest datasets, which is the artifact direction this
# whole experiment is trying to remove.
CLIP_GRAD_NORM = 1.0

# A1 FAILED ITS OWN GATE, so A2 (docs/PREREGISTRATION.md). Clipping at 1.0 rescued
# Ningbo's 8,730-step schedule -- its placebo went from diverging at 0.360 ->
# 0.873 to settling at 0.0654 -- and did not rescue CODE-15%'s 30,000. code15
# still blows up at epoch 3, rise ratio 2.63 real and 2.40 placebo against the
# gate's 1.25 (unclipped it was 4.01 and 2.54, so clipping bounded the blow-up
# without preventing it). Both arms failed, the evaluator exited nonzero, and
# the amended fleet never ran.
#
# A2 KEEPS THE CLIPPING AND LOWERS THE PEAK the schedule spends thousands of
# updates near. Head 1e-3 -> 5e-4, encoder divisor 10 -> 20, so the encoder's
# peak goes 1e-4 -> 2.5e-5. The pre-registration's prose called this "halves the peak
# learning rates", which is true of the head and wrong about the encoder; the
# numbers are the specification and the sentence has been corrected rather than
# reinterpreted after the gate failed.
A2_HEAD_LR = 5e-4
A2_ENCODER_LR_DIVISOR = 20.0

# E14's floor, and it is NOT the comparator's 1,000. Derived by the same rule
# baseline.py's was -- the optimiser-step count of the SMALLEST full-label arm
# under THIS recipe -- which for the fine-tuned arm is cpsc_extra: 3,453 records
# x 4/5 = 2,762 training records, ceil(2762/32) = 87 steps/epoch, x 10 epochs =
# 870. Using the comparator's 1,000 would have been a number borrowed from a
# model trained at batch 128 for 30 epochs, which is how 884a2d0 happened.
#
# A floor RAISES epochs at small budgets, so it pushes in the opposite direction
# from A2's divergence: 870 steps is an eighth of the 8,730 the unamended recipe
# survived, so no budget point can reach the regime that blew up.
FT_MIN_STEPS = 870


class _Finetunable(nn.Module):
    """Encoder + linear head, pooled exactly as the frozen path pools.

    ``pool_output`` is the same function ``extract_embeddings`` uses, so the
    representation the head sees is the representation the probe would have
    seen had the encoder not moved. Any divergence here would make the two
    regimes incomparable for a reason that has nothing to do with fine-tuning.
    """

    def __init__(self, encoder: nn.Module, spec: ModelSpec, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.spec = spec
        self.head = nn.Linear(spec.embed_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(pool_output(_call_model(self.encoder, self.spec, x)))


def _pos_weight(target: np.ndarray, device: str) -> torch.Tensor:
    """Per-class negative/positive ratio, clamped. A class with no positives
    in this fold gets weight 1.0 -- it contributes no gradient signal either
    way, and its prediction is discarded below."""
    pos = target.sum(axis=0)
    neg = len(target) - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return torch.tensor(np.clip(w, 1.0, 100.0), dtype=torch.float32, device=device)


def finetune_oof_predictions(signals: np.ndarray, y: np.ndarray,
                             groups: np.ndarray, *,
                             encoder_factory,
                             spec: ModelSpec,
                             epochs: int = EPOCHS,
                             batch_size: int = BATCH_SIZE,
                             lr: float = HEAD_LR,
                             n_splits: int = N_SPLITS,
                             seed: int = 0,
                             device: str = "cuda",
                             on_epoch=None,
                             max_folds: int | None = None,
                             clip_grad_norm: float | None = None,
                             encoder_lr_divisor: float = ENCODER_LR_DIVISOR,
                             label_fraction: float = 1.0,
                             label_patients: int | None = None,
                             min_steps: int | None = None) -> np.ndarray:
    """Out-of-fold predictions from end-to-end fine-tuning.

    Returns ``(n_records, n_classes)`` with NaN wherever no prediction exists,
    which is the same contract ``probe_auroc(..., return_oof=True)`` returns
    and what every downstream consumer already expects.

    ``encoder_factory`` is called once per fold and must return a FRESH
    encoder. Reusing one instance across folds would leak the held-out records
    of fold k into fold k+1 through the weights -- the exact failure
    cross-validation exists to prevent, and one that would be invisible in the
    output shape.

    ``on_epoch`` and ``max_folds`` ARE INSTRUMENTATION AND CHANGE NOTHING. They
    exist because E8's first artifact reported a fine-tuned macro-AUROC of
    0.6388 on CODE-15% against a from-scratch comparator's 0.9905, uniformly
    across all six classes, and nothing in this loop recorded enough to say
    whether that run never learned or learned and then diverged. The
    alternative was a second copy of the recipe inside a diagnostic script,
    which would have diagnosed a training run that never happened.

    ``on_epoch(fold, epoch, mean_loss)`` is called after each epoch and its
    return value is discarded; the default is None and the call is skipped
    entirely. Reading ``loss.item()`` forces a device sync but does not touch
    the RNG, the optimiser or the schedule, so an instrumented run returns the
    same array as an uninstrumented one -- asserted in tests, not assumed.
    ``max_folds`` caps the fold loop for diagnostics where one fold answers the
    question; it must stay None for any reported artifact, because an estimand
    computed over fewer folds than the contract claims is a different estimand.
    """
    n_splits = min(n_splits, len(np.unique(groups)))
    oof = np.full((len(y), len(CLASSES)), np.nan, dtype=np.float64)

    # Degenerate overall -> NaN column, exactly as the probe does. Computed
    # once, before any training, so a class that cannot be scored never costs
    # a fold of GPU time.
    scorable = np.array([len(np.unique(y[:, j])) >= 2 for j in range(len(CLASSES))])
    if not scorable.any():
        return oof

    splits = list(GroupKFold(n_splits=n_splits).split(signals, y[:, 0], groups))
    if max_folds is not None:
        splits = splits[:max_folds]
    for fold, (train, test) in enumerate(splits):
        # THE BUDGET APPLIES TO THE FIT ONLY, exactly as baseline.py does it --
        # `test` is untouched, because a holdout that shrank with the budget
        # would change what is measured at the same time as how much data
        # measures it, and the two arms would stop being comparable.
        if label_fraction < 1.0 or label_patients is not None:
            train = train[subsample_patients(
                groups[train], label_fraction, seed=seed,
                n_patients=label_patients)]

        torch.manual_seed(seed)
        model = _Finetunable(encoder_factory(), spec, len(CLASSES)).to(device)

        encoder_params = list(model.encoder.parameters())
        head_params = list(model.head.parameters())
        # encoder_lr_divisor, not the module constant: A2 raises it to 20 and
        # the pre-committed recipe's 10 must remain the default, so a run that
        # does not ask for A2 is bit-identical to the one already cached.
        opt = torch.optim.AdamW([
            {"params": encoder_params, "lr": lr / encoder_lr_divisor},
            {"params": head_params, "lr": lr},
        ])
        # EPOCHS ARE NOT A TRAINING BUDGET WHEN THE DATA SHRINKS. At 100
        # patients and batch 32 a fixed 10 epochs gives ~40 optimiser steps,
        # while the comparator is floored at 1,000 -- which would manufacture a
        # large comparator advantage that is really an untrained FM arm. The
        # mirror image of the +0.0737 this study retracted, pointing the other
        # way.
        steps_per_epoch = max(1, int(np.ceil(len(train) / batch_size)))
        fold_epochs = epochs
        if min_steps is not None:
            fold_epochs = max(epochs, -(-min_steps // steps_per_epoch))
        steps = steps_per_epoch * fold_epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[lr / encoder_lr_divisor, lr], total_steps=steps)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=_pos_weight(y[train], device))

        rng = np.random.default_rng(seed)
        model.train()
        for epoch in range(fold_epochs):
            order = rng.permutation(len(train))
            running, n_batches = 0.0, 0
            for start in range(0, len(order), batch_size):
                idx = train[order[start:start + batch_size]]
                xb = to_model_input(spec, signals[idx]).to(device)
                yb = torch.tensor(y[idx], dtype=torch.float32, device=device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                # None means the pre-committed recipe, unclipped, exactly as
                # results/e8/finetune.json was produced. A default of
                # CLIP_GRAD_NORM here would silently re-specify that artifact's
                # recipe from underneath it.
                if clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   clip_grad_norm)
                opt.step()
                sched.step()
                if on_epoch is not None:
                    running += float(loss.item())
                    n_batches += 1
            if on_epoch is not None:
                on_epoch(fold, epoch, running / max(1, n_batches))

        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(test), batch_size):
                idx = test[start:start + batch_size]
                xb = to_model_input(spec, signals[idx]).to(device)
                preds.append(model(xb).float().cpu().numpy())
        fold_pred = np.concatenate(preds) if preds else np.zeros((0, len(CLASSES)))

        # A class single-valued in THIS fold's training split gets no
        # prediction from this fold, matching probes.linear._probe. Writing a
        # number here would let the fine-tuned arm score a class the probe arm
        # could not, and the two regimes would silently stop sharing a class
        # intersection.
        for j in range(len(CLASSES)):
            if scorable[j] and len(np.unique(y[train][:, j])) >= 2:
                oof[test, j] = fold_pred[:, j]

        del model, opt, sched
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return oof
