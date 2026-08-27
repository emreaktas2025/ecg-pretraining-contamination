"""Supervised per-dataset baseline. Deliberately a small, well-understood CNN --
the paper's claim is about foundation-model advantage, so the baseline must be
ordinary and reproducible rather than tuned."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from ..labels import CLASSES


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


def train_baseline(signals, labels, groups, seed: int = 0, epochs: int = 30,
                   device: str = "cuda", return_oof: bool = False):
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
    """
    torch.manual_seed(seed)
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(signals, labels, groups))

    model = SmallResNet1d().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    xb = torch.from_numpy(signals[train_idx]).to(device)
    yb = torch.from_numpy(labels[train_idx]).to(device)

    model.train()
    for _ in range(epochs):
        for start in range(0, len(xb), 32):
            opt.zero_grad()
            loss = loss_fn(model(xb[start:start + 32]), yb[start:start + 32])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(signals[test_idx]).to(device)).cpu().numpy()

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
