import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ..labels import CLASSES


def probe_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                n_splits: int = 5, seed: int = 0) -> dict[str, float]:
    """Patient-grouped CV linear probe. Returns per-class and macro AUROC."""
    n_splits = min(n_splits, len(np.unique(groups)))
    scores: dict[str, float] = {}
    for j, name in enumerate(CLASSES):
        target = y[:, j]
        if len(np.unique(target)) < 2:
            scores[name] = float("nan")          # degenerate column: no AUROC exists
            continue
        oof = np.full(len(target), np.nan)
        for train, test in GroupKFold(n_splits=n_splits).split(X, target, groups):
            if len(np.unique(target[train])) < 2:
                continue
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=seed),
            ).fit(X[train], target[train])
            oof[test] = clf.predict_proba(X[test])[:, 1]
        mask = ~np.isnan(oof)
        scores[name] = (roc_auc_score(target[mask], oof[mask])
                        if mask.any() and len(np.unique(target[mask])) == 2
                        else float("nan"))
    finite = [v for v in scores.values() if not np.isnan(v)]
    scores["macro"] = float(np.mean(finite)) if finite else float("nan")
    return scores
