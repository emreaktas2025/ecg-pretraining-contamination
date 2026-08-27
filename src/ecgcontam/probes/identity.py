"""Can a linear probe tell which dataset an embedding came from?

Protocol ported from the EEG dataset-identity study (arXiv:2607.24519): PCA to 50
components first, so a high AUROC means dataset identity occupies the leading
variance directions -- the same space the clinical signal should occupy.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def identity_auroc(emb_a: np.ndarray, groups_a: np.ndarray,
                   emb_b: np.ndarray, groups_b: np.ndarray,
                   n_components: int = 50, seed: int = 0) -> float:
    """Patient-grouped CV AUROC for separating dataset A from dataset B, after
    PCA to n_components (clipped to what the data actually allows)."""
    X = np.vstack([emb_a, emb_b]).astype(np.float32)
    y = np.concatenate([np.zeros(len(emb_a)), np.ones(len(emb_b))])
    groups = np.concatenate([np.asarray(groups_a, dtype=object),
                             np.asarray(groups_b, dtype=object)])

    oof = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        # Clipped against THIS fold's training-set size, not the full dataset:
        # PCA is fit on X[train], which is smaller than X, so a component count
        # that fits the whole dataset can still exceed what one fold allows.
        k = min(n_components, X.shape[1], len(train) - 1)
        clf = make_pipeline(
            StandardScaler(), PCA(n_components=k, random_state=seed),
            LogisticRegression(max_iter=2000, random_state=seed),
        ).fit(X[train], y[train])
        oof[test] = clf.predict_proba(X[test])[:, 1]
    mask = ~np.isnan(oof)
    return float(roc_auc_score(y[mask], oof[mask]))
