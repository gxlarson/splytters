"""Guard the code listings of the splytters paper against API drift.

The paper (https://github.com/gxlarson/splytters-paper, section "Example Use")
shows short listings of the public API. Each test below runs one listing as
printed, with the paper's variable names (``X``, ``y``, ``clf``, ``dataset``),
and then checks the behavior that the surrounding text describes. If a test
fails, update the library or the paper so that the two agree again.

Same approach as ``test_readme.py`` and ``test_docs.py``, but the listings are
copied here rather than parsed from the LaTeX source, which lives in another
repository.

The listings keep the paper's line breaks, so import sorting (I001) is off.
"""
# ruff: noqa: I001

import inspect

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def X():
    return np.random.RandomState(0).normal(size=(200, 16))


@pytest.fixture
def y():
    return np.random.RandomState(1).randint(0, 2, size=200)


@pytest.fixture
def clf():
    return LogisticRegression(max_iter=500)


def _is_index_partition(tr, te, n):
    """Two integer index arrays that partition range(n). (The paper does not
    promise an order, and random_split returns its indices shuffled.)"""
    for idx in (tr, te):
        assert isinstance(idx, np.ndarray)
        assert np.issubdtype(idx.dtype, np.integer)
    assert sorted(np.concatenate([tr, te]).tolist()) == list(range(n))


def test_splitting(X, y):
    """Paragraph "Splitting": each splitter returns train and test indices."""
    from splytters import (random_split,
        minority_grow_split)

    # random baseline
    tr, te = random_split(X, train_size=0.8)
    _is_index_partition(tr, te, len(X))
    assert len(tr) == 160

    # hard, class-balanced split
    tr, te = minority_grow_split(
        X, y, train_size=0.8, stratify="per_class")
    _is_index_partition(tr, te, len(X))


def test_sorting(X):
    """Paragraph "Sorting": a list of (index, score) pairs in ascending order."""
    from splytters.sorters import distance_to_mean

    ranking = distance_to_mean(X)
    hardest = [i for i, _ in ranking[-50:]]

    assert sorted(i for i, _ in ranking) == list(range(len(X)))
    scores = [s for _, s in ranking]
    assert scores == sorted(scores)
    assert len(hardest) == 50


def test_sklearn(X, y, clf):
    """Paragraph "scikit-learn": SplytterSplit as cv=, and a train_test_split helper."""
    from sklearn.model_selection \
        import cross_validate
    from splytters.sklearn_api import (
        SplytterSplit,
        adversarial_train_test_split)

    cv = SplytterSplit(embeddings=X)
    scores = cross_validate(clf, X, y, cv=cv)

    Xtr, Xte, ytr, yte = \
        adversarial_train_test_split(X, y)

    assert len(scores["test_score"]) == cv.get_n_splits()
    assert len(Xtr) + len(Xte) == len(X)
    assert len(Xtr) == len(ytr) and len(Xte) == len(yte)


def test_cluster_kfold(X, y, clf):
    """cluster_kfold returns a fold id per sample, usable with PredefinedSplit."""
    from sklearn.model_selection import cross_validate
    from sklearn.model_selection \
        import PredefinedSplit
    from splytters import cluster_kfold

    folds = cluster_kfold(
        X, y, method="sds_kmeans")
    scores = cross_validate(clf, X, y,
        cv=PredefinedSplit(folds))

    assert len(folds) == len(X)
    assert len(scores["test_score"]) == len(np.unique(folds))


def test_torch(X, y):
    """Paragraph "PyTorch": to_torch_subsets returns two Subset views."""
    torch = pytest.importorskip("torch")
    from torch.utils.data import Subset, TensorDataset

    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))

    from splytters.interop import (
        to_torch_subsets)

    train_ds, test_ds = to_torch_subsets(
            dataset, X, train_size=0.8)

    assert isinstance(train_ds, Subset) and isinstance(test_ds, Subset)
    assert len(train_ds) + len(test_ds) == len(dataset)


def test_interop_default_splitter():
    """The text after the PyTorch listing: splitter= defaults to cluster_split,
    and split_dataframe and split_dataset work the same way."""
    from splytters import cluster_split
    from splytters.interop import split_dataframe, split_dataset, to_torch_subsets

    for fn in (to_torch_subsets, split_dataframe, split_dataset):
        assert inspect.signature(fn).parameters["splitter"].default is cluster_split
