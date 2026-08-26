import numpy as np


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, statistic,
                 b: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Cluster bootstrap: resample PATIENTS with replacement, not records."""
    rng = np.random.default_rng(seed)
    values, groups = np.asarray(values), np.asarray(groups)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    replicates = np.empty(b)
    for i in range(b):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        replicates[i] = statistic(values[np.concatenate([index[g] for g in drawn])])
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return float(statistic(values)), float(lo), float(hi)
