"""Supervised per-dataset baselines.

TWO comparators, deliberately, and the paper reports both.

``SmallResNet1d`` + ``recipe="original"`` is the ORIGINAL baseline: a small,
untuned CNN whose job is to be ordinary and reproducible. Every number in
``results/e2/probes.json`` came from it, and it is the default here precisely
so those numbers stay bit-reproducible. Do not "improve" this path.

``XResNet1d101`` + ``recipe="strong"`` is the second comparator, added after
the first one collapsed on ningbo (mean-of-seeds macro 0.700 vs 0.85-0.97
elsewhere, with 1dAVb at 0.491 = chance) and that single collapse turned out to
carry the primary estimand: leave-one-dataset-out moves the gap from +0.0737 to
+0.0140 when ningbo is dropped.  NOTE the two macro figures for ningbo are
different QUANTITIES, not a disagreement: 0.700 is the mean of five per-seed
macros (results/diagnostics/baseline_diagnosis.json) and 0.6052 is the pooled
out-of-fold macro (results/e2/probes.json).  Always say which. A headline that rests on the comparator failing is not
a headline, so the paper needs the estimand computed against a baseline that
does not fail. ``xresnet1d101`` is the right choice for that: it is the
reference architecture in the PTB-XL benchmarking literature, so reviewers can
compare our per-dataset numbers against published ones.

WHY THE RECIPE IS A SEPARATE AXIS FROM THE ARCHITECTURE
-------------------------------------------------------
Reading the original loop for the ningbo diagnosis surfaced two defects that
are, on their own, plausible causes of a collapse-to-chance:

1. **Batches are never shuffled.** ``for start in range(0, len(xb), 32)``
   walks the training set in one fixed order every epoch, so the gradient
   sequence is identical each pass and correlated with whatever order the
   loader emitted records in. Challenge sources are stored grouped, so this
   can mean long runs of near-identical records.
2. **No class weighting.** Plain ``BCEWithLogitsLoss`` on labels whose
   positive rate is a couple of percent lets the net minimise loss by
   predicting all-negative, which is exactly an AUROC of 0.5 on that class.

Both are fixed in ``recipe="strong"`` (shuffled batches, one-cycle LR,
``pos_weight`` per class) and both are LEFT IN PLACE in ``recipe="original"``.
Keeping them as an explicit, named axis rather than quietly fixing the loop is
deliberate: it means the second baseline is a genuinely stronger comparator
(new architecture AND fixed recipe) rather than a confounded A/B, and the
paper can say which of the two changes it is claiming credit for -- it claims
neither, it claims only that the estimand is reported under both.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from ..labels import CLASSES
from ..sampling import subsample_patients


class SmallResNet1d(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 6, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, width, 7, stride=2, padding=3),
            nn.BatchNorm1d(width), nn.ReLU())
        blocks = []
        for _ in range(4):
            blocks += [nn.Conv1d(width, width, 5, stride=2, padding=2),
                       nn.BatchNorm1d(width), nn.ReLU()]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean(dim=-1))


class _Bottleneck1d(nn.Module):
    """XResNet bottleneck: 1x1 reduce -> ks convolve (stride here) -> 1x1
    expand by 4, plus an identity or projection shortcut.

    Two XResNet details that are not generic-ResNet and are kept because they
    are what makes the architecture the published reference:

    * **ResNet-D shortcut.** When the shapes change, the projection is
      ``AvgPool -> 1x1 conv`` rather than a strided 1x1 conv. A strided 1x1
      conv reads one sample in every ``stride`` and discards the rest; the
      average pool sees all of them. This is the "D" in ResNet-D and it is
      free.
    * **Zero-init the last BatchNorm's gamma.** The residual branch therefore
      starts as an exact identity, so a 101-layer stack is trainable from
      scratch without warmup tricks. Without it, deep XResNets diverge early
      -- which is the failure mode we are adding this model to avoid.
    """

    expansion = 4

    def __init__(self, c_in: int, width: int, stride: int = 1, ks: int = 5):
        super().__init__()
        c_out = width * self.expansion
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, width, 1, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, width, ks, stride=stride, padding=ks // 2,
                      bias=False),
            nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, c_out, 1, bias=False),
            nn.BatchNorm1d(c_out))
        # The zero-init above, applied to the final BN of the residual branch.
        nn.init.zeros_(self.conv[-1].weight)

        if stride != 1 or c_in != c_out:
            pool = [nn.AvgPool1d(stride, stride, ceil_mode=True)] if stride != 1 else []
            self.shortcut = nn.Sequential(
                *pool, nn.Conv1d(c_in, c_out, 1, bias=False),
                nn.BatchNorm1d(c_out))
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class XResNet1d101(nn.Module):
    """1D XResNet-101: the reference architecture in the PTB-XL benchmarking
    literature, so our per-dataset numbers are comparable to published ones.

    Layout is standard ResNet-101 -- bottleneck blocks [3, 4, 23, 3] over
    widths [64, 128, 256, 512], expansion 4 -- with the XResNet stem (three
    convolutions rather than one 7x1) and an AdaptiveConcatPool head
    (avg-pool AND max-pool concatenated, hence the ``2 *`` on the classifier's
    input). ``ks=5`` throughout the body is the 1D-ECG convention; a 3-sample
    kernel at 500 Hz spans 6 ms, which is short relative to the QRS complex.
    """

    def __init__(self, n_leads: int = 12, n_classes: int = 6, ks: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 32, ks, stride=2, padding=ks // 2, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, ks, stride=1, padding=ks // 2, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, ks, stride=1, padding=ks // 2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1))

        layers, c_in = [], 64
        for width, n_blocks, stride in zip([64, 128, 256, 512],
                                           [3, 4, 23, 3],
                                           [1, 2, 2, 2]):
            for b in range(n_blocks):
                layers.append(_Bottleneck1d(c_in, width,
                                            stride=stride if b == 0 else 1,
                                            ks=ks))
                c_in = width * _Bottleneck1d.expansion
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * c_in, n_classes)

    def forward(self, x):
        x = self.body(self.stem(x))
        # AdaptiveConcatPool1d: avg and max carry different information for
        # rhythm (sustained, favours avg) vs. conduction (transient morphology,
        # favours max), and the six-class space contains both kinds.
        pooled = torch.cat([x.mean(dim=-1), x.max(dim=-1).values], dim=1)
        return self.head(pooled)


ARCHITECTURES = {"small": SmallResNet1d, "xresnet1d101": XResNet1d101}


def _pos_weight(labels: np.ndarray, device: str) -> torch.Tensor:
    """Per-class ``n_neg / n_pos`` for ``BCEWithLogitsLoss``.

    Clamped below at 1.0 (a class with more positives than negatives is not
    reweighted downward) and above at 100.0. The upper clamp matters: the six
    classes run to ~1.6% prevalence on CODE-15%, and an unclamped weight on a
    class with a handful of positives produces a loss dominated by a few
    records and a model that predicts that class everywhere. A class with zero
    positives gets weight 1.0 and contributes nothing either way -- it is
    already unscorable and excluded from the macro downstream.
    """
    n_pos = labels.sum(axis=0)
    n_neg = len(labels) - n_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(n_pos > 0, n_neg / np.maximum(n_pos, 1), 1.0)
    return torch.tensor(np.clip(w, 1.0, 100.0), dtype=torch.float32,
                        device=device)


def train_baseline(signals, labels, groups, seed: int = 0, epochs: int = 30,
                   device: str = "cuda", return_oof: bool = False,
                   arch: str = "small", recipe: str = "original",
                   batch_size: int = 32, lr: float = 1e-3,
                   label_fraction: float = 1.0,
                   label_patients: int | None = None,
                   min_steps: int | None = None):
    """Patient-disjoint held-out AUROC for a small, untuned 1D CNN. Returns the
    same per-class + macro AUROC dict shape as ``probes.linear.probe_auroc`` so
    the two can be compared class by class.

    ``return_oof=True`` additionally returns the raw held-out predictions as
    ``(scores, oof)``, where ``oof`` is ``(n_records, n_classes)`` -- the same
    shape ``probe_auroc(..., return_oof=True)`` returns -- filled with NaN for
    every record outside this seed's 20% holdout. Opt-in: the default return
    shape is unchanged, because reviewed callers depend on it.

    The predictions are the model's raw logits, not probabilities. AUROC is
    invariant to any monotone transform, so this is equivalent to scoring
    sigmoid(logits) and avoids an unnecessary transform.

    The patient-level bootstrap of the primary estimand resamples patients over
    these cached predictions and re-scores them; it never refits this CNN.

    ``arch`` selects the comparator (``"small"`` or ``"xresnet1d101"``);
    ``recipe`` selects the training loop (``"original"`` or ``"strong"``). Both
    default to the original pair, so every existing caller and every number in
    ``results/e2/probes.json`` reproduces bit-identically -- see this module's
    docstring for why the two are separate axes.

    ``label_fraction`` restricts the supervised training budget to that
    fraction of the TRAINING patients, and ``label_patients`` restricts it to
    an absolute NUMBER of training patients; the 20% holdout is untouched by
    either, so AUROCs stay comparable across budgets. Whichever is used must be
    applied to this arm and to the probe together: restricting one and not the
    other would manufacture a change in advantage that has nothing to do with
    pretraining. The defaults leave every existing result bit-identical.

    ``label_patients`` is the primary low-budget design. A fraction gives each
    dataset a budget proportional to its size, and since the estimand differences
    in-corpus against held-out datasets that differ 30-fold in size, a fraction
    confounds the gap with absolute label count. See ``sampling`` for the
    measured consequence.
    """
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown arch {arch!r}; expected one of "
                         f"{sorted(ARCHITECTURES)}")
    if recipe not in ("original", "strong"):
        raise ValueError(f"unknown recipe {recipe!r}; expected 'original' or "
                         "'strong'")

    torch.manual_seed(seed)
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(signals, labels, groups))

    # The budget applies to the fit only. test_idx is deliberately untouched:
    # a holdout that shrank with the label fraction would change what is being
    # measured at the same time as how much data measures it.
    if label_fraction < 1.0 or label_patients is not None:
        train_idx = train_idx[
            subsample_patients(np.asarray(groups)[train_idx], label_fraction,
                               seed=seed, n_patients=label_patients)]

    # EPOCHS ARE NOT A TRAINING BUDGET WHEN THE DATA SHRINKS. `epochs` fixes
    # passes over the data, so a fit on 100 patients at batch 128 gets ONE
    # optimiser step per epoch -- 30 steps total for a 101-layer network. The
    # probe arm has no such dependence: logistic regression on frozen
    # embeddings converges on 100 samples. Left alone, every low-budget point
    # would show a large "foundation-model advantage" that is entirely an
    # artifact of the comparator never having been trained -- the same failure
    # that produced the +0.0737 headline this study had to retract.
    #
    # `min_steps` therefore raises the epoch count until the fit gets at least
    # that many optimiser steps. The sweep sets it to 1,000, which is the
    # optimiser-step count of the SMALLEST full-label arm (cpsc_extra: ~27
    # steps/epoch x 30), so a low-budget comparator is trained at least as hard
    # as the weakest comparator in the reference result. The one-cycle schedule
    # is built from the realised count below, so it still anneals to zero.
    #
    # At the smallest budgets this will overfit. That is the honest behaviour
    # of a supervised baseline given 100 labelled patients and is the regime
    # the low-label protocol exists to expose; it is measured on an untouched
    # 20% holdout, so overfitting costs the comparator AUROC rather than
    # hiding in it. Undertraining would flatter the probe instead, which is
    # the error that matters here.
    steps_per_epoch = max(1, -(-len(train_idx) // batch_size))
    if min_steps is not None:
        epochs = max(epochs, -(-min_steps // steps_per_epoch))

    model = ARCHITECTURES[arch]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    xb = torch.from_numpy(signals[train_idx]).to(device)
    yb = torch.from_numpy(labels[train_idx]).to(device)

    if recipe == "strong":
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=_pos_weight(labels[train_idx], device))
        # One-cycle over the true number of optimiser steps. A 101-layer net at
        # a flat 1e-3 for 30 epochs is the configuration most likely to sit in
        # a bad basin for the whole run, which is the failure this baseline
        # exists to not have.
        steps = steps_per_epoch * epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                    total_steps=steps)
    else:
        loss_fn = nn.BCEWithLogitsLoss()
        sched = None

    # Seeded independently of the global RNG so that adding shuffling cannot
    # perturb weight initialisation, and so a given (seed, recipe) is exactly
    # reproducible.
    shuffle_rng = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(epochs):
        if recipe == "strong":
            order = torch.randperm(len(xb), generator=shuffle_rng).to(device)
        else:
            # The original loop's fixed, unshuffled order. Preserved exactly.
            order = torch.arange(len(xb), device=device)
        for start in range(0, len(xb), batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xb[idx]), yb[idx])
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()

    model.eval()
    with torch.no_grad():
        # Chunked: XResNet-101's activations over a 20% holdout of ningbo
        # (~7k records x 12 x 2500) do not fit alongside the training tensors
        # that are still resident on the device.
        chunks = []
        x_test = torch.from_numpy(signals[test_idx])
        for start in range(0, len(x_test), 256):
            chunks.append(
                model(x_test[start:start + 256].to(device)).cpu().numpy())
        logits = np.concatenate(chunks) if chunks else np.empty(
            (0, len(CLASSES)))

    y_true = labels[test_idx]
    scores = {}
    for j, name in enumerate(CLASSES):
        col = y_true[:, j]
        scores[name] = (roc_auc_score(col, logits[:, j])
                        if len(np.unique(col)) == 2 else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")

    if not return_oof:
        return scores
    oof = np.full((len(labels), len(CLASSES)), np.nan)
    oof[test_idx] = logits
    return scores, oof
