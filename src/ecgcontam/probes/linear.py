"""Frozen-embedding linear probes.

Two variants, deliberately kept distinct:

``probe_auroc``      StandardScaler -> LogisticRegression. No PCA. This is the
                     E2 probe whose macro-AUROC feeds the contamination gap.

``probe_auroc_pca``  StandardScaler -> PCA(k) -> LogisticRegression, the exact
                     pipeline ``probes.identity.identity_auroc`` uses. This is
                     the E3 diagnosis arm, so Figure 2 plots identity and
                     diagnosis measured under the SAME pipeline (spec E3 step 2:
                     "compare against decodability of the clinical label under
                     the *same* pipeline").

They report different numbers for the same embeddings -- PCA-50 discards
directions a full-rank logistic regression can use -- and that is expected, not
a bug. The E2 probe is deliberately NOT PCA-projected: the estimand compares a
foundation model against a supervised baseline that sees the raw signal, so
handicapping the probe with a 50-dimensional bottleneck would bias the
advantage. The E3 comparison is internal to one embedding space and only needs
the two arms to match each other. Any paper text quoting both must say which
is which.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..labels import CLASSES
from ..sampling import subsample_patients


def _fit_predict_fold(X, target, train, test, seed, n_components):
    """One fold of the probe. ``n_components=None`` means no PCA step."""
    steps = [StandardScaler()]
    if n_components is not None:
        # Clipped against THIS fold's training-set size, not the full dataset:
        # PCA is fit on X[train], so a component count that fits the whole
        # dataset can still exceed what one fold allows. Same clip as
        # probes.identity, which is the point -- the pipelines must match.
        k = min(n_components, X.shape[1], len(train) - 1)
        steps.append(PCA(n_components=k, random_state=seed))
    steps.append(LogisticRegression(max_iter=2000, random_state=seed))
    clf = make_pipeline(*steps).fit(X[train], target[train])
    return clf.predict_proba(X[test])[:, 1]


def _probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
           n_splits: int, seed: int, n_components: int | None,
           label_fraction: float = 1.0,
           label_patients: int | None = None):
    n_splits = min(n_splits, len(np.unique(groups)))
    scores: dict[str, float] = {}
    all_oof = np.full((len(y), len(CLASSES)), np.nan)
    for j, name in enumerate(CLASSES):
        target = y[:, j]
        if len(np.unique(target)) < 2:
            scores[name] = float("nan")          # degenerate column: no AUROC exists
            continue
        oof = np.full(len(target), np.nan)
        for train, test in GroupKFold(n_splits=n_splits).split(X, target, groups):
            # The label budget applies to the FIT only. `test` is untouched at
            # every fraction, so AUROCs stay comparable across the curve;
            # shrinking the holdout too would change what is being measured as
            # well as how much data measures it.
            if label_fraction < 1.0 or label_patients is not None:
                keep = subsample_patients(groups[train], label_fraction,
                                          seed=seed,
                                          n_patients=label_patients)
                train = train[keep]
            if len(np.unique(target[train])) < 2:
                continue
            oof[test] = _fit_predict_fold(X, target, train, test, seed, n_components)
        all_oof[:, j] = oof
        mask = ~np.isnan(oof)
        scores[name] = (roc_auc_score(target[mask], oof[mask])
                        if mask.any() and len(np.unique(target[mask])) == 2
                        else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")
    return scores, all_oof


def probe_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                n_splits: int = 5, seed: int = 0, return_oof: bool = False,
                label_fraction: float = 1.0,
                label_patients: int | None = None):
    """Patient-grouped CV linear probe. Returns per-class and macro AUROC.

    No PCA -- see this module's docstring. E2's estimand depends on this exact
    behaviour; use ``probe_auroc_pca`` for the E3/Figure-2 comparison.

    ``return_oof=True`` additionally returns the raw out-of-fold predictions as
    ``(scores, oof)``, where ``oof`` is ``(n_records, n_classes)`` with NaN
    wherever no prediction exists (a degenerate class column, or a fold whose
    training split was single-valued). This is opt-in and does NOT change the
    default return shape, which reviewed callers depend on. Two consumers need
    it: the patient-level aggregation control (spec E4) and the patient-level
    bootstrap CI, both of which re-score cached predictions rather than
    refitting.
    """
    scores, oof = _probe(X, y, groups, n_splits=n_splits, seed=seed,
                         n_components=None, label_fraction=label_fraction,
                         label_patients=label_patients)
    return (scores, oof) if return_oof else scores


def probe_auroc_pca(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                    n_components: int = 50, n_splits: int = 5,
                    seed: int = 0, return_oof: bool = False,
                    label_fraction: float = 1.0,
                    label_patients: int | None = None):
    """``probe_auroc`` under ``identity_auroc``'s pipeline: PCA to
    ``n_components`` (clipped to what each fold allows) before the logistic
    regression.

    Spec E3 requires identity-AUROC and diagnosis-AUROC be measured on the same
    embeddings under the SAME pipeline, and both are plotted on shared axes in
    Figure 2. Measuring one with PCA-50 and the other without shifted the
    paper's headline comparison by 5.4 points (0.5947 without PCA vs. 0.5408
    with) on the reviewer's data -- a difference in preprocessing masquerading
    as a difference in decodability.

    ``return_oof`` behaves exactly as in ``probe_auroc``.
    """
    scores, oof = _probe(X, y, groups, n_splits=n_splits, seed=seed,
                         n_components=n_components,
                         label_fraction=label_fraction,
                         label_patients=label_patients)
    return (scores, oof) if return_oof else scores
