"""Protects: the dataset-identity probe."""
import numpy as np

from ecgcontam.probes.identity import identity_auroc


def test_identical_distributions_score_near_chance():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 32)), rng.normal(size=(200, 32))
    auc = identity_auroc(a, np.arange(200), b, np.arange(200, 400), n_components=8)
    assert 0.35 < auc < 0.65

def test_shifted_distributions_are_separable():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 32))
    b = rng.normal(size=(200, 32)) + 5.0
    auc = identity_auroc(a, np.arange(200), b, np.arange(200, 400), n_components=8)
    assert auc > 0.95

def test_n_components_is_clipped_to_available_dimensions():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(20, 4)), rng.normal(size=(20, 4)) + 3.0
    assert identity_auroc(a, np.arange(20), b, np.arange(20, 40), n_components=50) > 0.8


def test_survives_few_samples_many_features_under_cv():
    """Regression test for a crash the reviewer found: with 12 total samples
    (6+6 patients, one record each) and 50 features, the OLD code computed
    k = min(n_components, n_features, n_total_samples - 1) = min(50, 50, 11) = 11
    ONCE against the full dataset, then fit PCA(n_components=11) on each
    GroupKFold TRAIN fold -- which has only ~9 rows, fewer than 11. sklearn's
    PCA then raises ValueError. The fix must clip against the actual training
    fold's row count, computed per-fold, not once against the full dataset.
    """
    rng = np.random.default_rng(6)
    a = rng.normal(size=(6, 50)).astype(np.float32)
    b = rng.normal(size=(6, 50)).astype(np.float32) + 3.0
    ga = np.arange(6)
    gb = np.arange(6, 12)
    auc = identity_auroc(a, ga, b, gb)          # default n_components=50
    assert 0.0 <= auc <= 1.0


def test_pca_step_is_present_with_clipped_n_components(monkeypatch):
    """Mutation guard: catches the PCA step being dropped, or n_components being
    ignored/hardcoded instead of clipped to min(n_components, n_features, n_samples-1).

    Wraps whatever class ``identity.py`` binds as ``PCA`` and records every
    n_components it was constructed with. If PCA is dropped from the pipeline,
    nothing is ever recorded. If n_components is not clipped, the recorded value
    disagrees with the clip this test expects (4, given 4 input features).
    """
    import ecgcontam.probes.identity as identity_module

    original_pca_cls = identity_module.PCA
    captured: list[int] = []

    class SpyPCA(original_pca_cls):
        def __init__(self, n_components=None, **kwargs):
            captured.append(n_components)
            super().__init__(n_components=n_components, **kwargs)

    monkeypatch.setattr(identity_module, "PCA", SpyPCA)

    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(20, 4)), rng.normal(size=(20, 4)) + 3.0
    identity_auroc(a, np.arange(20), b, np.arange(20, 40), n_components=50)

    assert captured, "PCA was never constructed -- the PCA step was dropped"
    assert all(k == 4 for k in captured), (
        f"n_components not clipped to the 4 available features: {captured}"
    )


def test_groupkfold_never_splits_a_group_across_train_test(monkeypatch):
    """Mutation guard: catches patient grouping being lost inside identity_auroc
    (e.g. GroupKFold swapped for a plain KFold, or the groups array dropped).
    """
    import ecgcontam.probes.identity as identity_module

    original_splitter_cls = identity_module.GroupKFold
    captured = []

    class SpySplitter:
        def __init__(self, n_splits):
            self._inner = original_splitter_cls(n_splits=n_splits)

        def split(self, X, y=None, groups=None):
            groups_arr = np.asarray(groups)
            for train, test in self._inner.split(X, y, groups):
                captured.append((train, test, groups_arr))
                yield train, test

    monkeypatch.setattr(identity_module, "GroupKFold", SpySplitter)

    rng = np.random.default_rng(4)
    a = rng.normal(size=(200, 8))
    b = rng.normal(size=(200, 8)) + 2.0
    ga = np.repeat(np.arange(40), 5)           # 40 patients, 5 records each
    gb = np.repeat(np.arange(40, 80), 5)       # disjoint patient ids for dataset b

    identity_auroc(a, ga, b, gb, n_components=6)

    assert captured, "GroupKFold.split() was never invoked"
    for train_idx, test_idx, g in captured:
        train_groups = set(g[train_idx].tolist())
        test_groups = set(g[test_idx].tolist())
        assert train_groups.isdisjoint(test_groups), (
            "a patient's records appeared in both train and test -- "
            "grouping is not being respected"
        )
