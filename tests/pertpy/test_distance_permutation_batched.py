from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

from rapids_singlecell.ptg import Distance, DistanceTest


@pytest.mark.parametrize("use_sparse", [False, True], ids=["dense", "csr"])
@pytest.mark.parametrize(
    "metric",
    ["euclidean", "mean_absolute_error", "r2_distance"],
)
def test_permuted_means_match_individual_distances(use_sparse, metric):
    rng = np.random.default_rng(75)
    X = rng.integers(0, 4, size=(19, 6)).astype(np.float32)
    group = rng.permutation(np.arange(len(X)) < 7)
    adata = AnnData(sparse.csr_matrix(X) if use_sparse else X)
    adata.obs["group"] = np.where(group, "target", "ctrl")
    test = DistanceTest(metric, layer_key="X", random_state=42, n_perms=55)
    result = test(adata, "group", "ctrl", False).loc["target"]
    distance = Distance(metric)
    shuffle = np.random.default_rng(42)
    cells = cp.asarray(X)
    observed = distance(cells[group], cells[~group])
    scores = []
    for _ in range(test.n_perms):
        mask = shuffle.permutation(group)
        scores.append(distance(cells[mask], cells[~mask]))
    threshold = observed + 100 * np.finfo(float).eps * abs(observed)
    assert result["distance"] == pytest.approx(observed)
    assert result["pvalue"] == max(1, np.count_nonzero(np.asarray(scores) > threshold)) / test.n_perms


def test_permuted_means_preserve_large_offset():
    rng = np.random.default_rng(397)
    group = rng.permutation(np.arange(110) % 3 == 0)
    X = cp.asarray(rng.normal(size=(len(group), 50)) + 1e12)
    test = DistanceTest("pearson_distance", n_perms=31)
    assert not test._can_batch_means(X)
    actual = test._xy_distances(X, group, np.random.default_rng(42))
    distance = Distance("pearson_distance")
    shuffle = np.random.default_rng(42)
    masks = [group, *(shuffle.permutation(group) for _ in range(test.n_perms))]
    expected = [distance(X[mask], X[~mask]) for mask in masks]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_sparse_nonfinite_value_does_not_contaminate_other_group():
    X = np.array([[1.0, 1], [1, 1], [np.nan, 2], [3, 4], [4, 3]])
    adata = AnnData(sparse.csr_matrix(X))
    adata.obs["group"] = ["a", "a", "ref", "ref", "ref"]
    result = DistanceTest("r2_distance", layer_key="X", n_perms=19)(adata, "group", "ref", False)
    assert result.loc["a", "distance"] == 1  # R² convention for a constant target.
    assert np.isnan(result.loc["a", "pvalue"])
