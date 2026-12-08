from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad

from rapids_singlecell._cuda import _cooc_cuda
from rapids_singlecell.squidpy_gpu import _co_oc
from rapids_singlecell.squidpy_gpu._co_oc import (
    _count_spatial_tiles,
    _find_min_max,
    co_occurrence,
)


@pytest.fixture
def adata():
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    dummy_adata = read_h5ad(file)
    dummy_adata.obs["leiden"] = dummy_adata.obs.cluster.astype("category")

    return dummy_adata


def test_co_occurrence(adata: AnnData):
    """
    check co_occurrence score and shape
    """
    co_occurrence(adata, cluster_key="leiden")

    # assert occurrence in adata.uns
    assert "leiden_co_occurrence" in adata.uns.keys()
    assert "occ" in adata.uns["leiden_co_occurrence"].keys()
    assert "interval" in adata.uns["leiden_co_occurrence"].keys()

    # assert shapes
    arr = adata.uns["leiden_co_occurrence"]["occ"]
    assert arr.ndim == 3
    assert arr.shape[2] == 49
    assert arr.shape[1] == arr.shape[0] == adata.obs["leiden"].unique().shape[0]


def test_co_occurrence_reproducibility(adata: AnnData):
    """Check co_occurrence reproducibility results."""
    arr_1, interval_1 = co_occurrence(adata, cluster_key="leiden", copy=True)
    arr_2, interval_2 = co_occurrence(adata, cluster_key="leiden", copy=True)

    np.testing.assert_array_equal(sorted(interval_1), sorted(interval_2))
    np.testing.assert_allclose(arr_1, arr_2)


@pytest.mark.parametrize("size", [1, 3])
def test_co_occurrence_explicit_interval(adata: AnnData, size: int):
    minn, maxx = _find_min_max(cp.array(adata.obsm["spatial"]))
    interval = np.linspace(minn, maxx, size)
    if size == 1:
        with pytest.raises(ValueError, match=r"Expected interval to be of length"):
            _ = co_occurrence(adata, cluster_key="leiden", copy=True, interval=interval)
    else:
        _, interval_1 = co_occurrence(adata, cluster_key="leiden", copy=True, interval=interval)

        assert interval is not interval_1
        cp.testing.assert_allclose(interval, interval_1)  # allclose because in the func, we use f32


@pytest.mark.parametrize(
    ("n", "interval"),
    [(1, 3), (2, 3), (2, np.array([0.0, 0.5, 1.0], dtype=np.float32))],
)
def test_co_occurrence_smallest_inputs(n, interval):
    adata = AnnData(shape=(n, 0))
    spatial = np.zeros((n, 2), dtype=np.float32)
    spatial[:, 0] = np.arange(n, dtype=np.float32)
    adata.obsm["spatial"] = spatial
    adata.obs["cluster"] = pd.Categorical(np.zeros(n, dtype=int))
    occ, out_interval = co_occurrence(adata, "cluster", interval=interval, multi_gpu=False, copy=True)

    expected = (out_interval[1:] >= 1).astype(np.float32) if n == 2 else np.zeros(2)
    np.testing.assert_array_equal(occ[0, 0], expected)


@pytest.mark.parametrize("shape", [(4, 1), (4, 3), (0, 2)])
def test_co_occurrence_rejects_non_2d_spatial(shape):
    adata = AnnData(shape=(shape[0], 0))
    adata.obsm["spatial"] = np.zeros(shape, dtype=np.float32)
    adata.obs["cluster"] = pd.Categorical(np.zeros(shape[0], dtype=int))
    with pytest.raises(ValueError, match="2D spatial coordinates"):
        co_occurrence(adata, "cluster", interval=3, multi_gpu=False, copy=True)
    if shape[1] != 2:
        with pytest.raises(ValueError, match="2D spatial coordinates"):
            _count_spatial_tiles(
                cp.zeros(shape, dtype=cp.float32),
                cp.zeros(shape[0], dtype=cp.int32),
                cp.ones(2, dtype=cp.float32),
                1,
                [0],
            )


@pytest.mark.parametrize(
    ("spatial", "lower", "upper"),
    [
        ((0, 2), 2, 2),
        ((2, 0), 0, 0),
        ((2, 1), 1, 1),
        ((2, 3), 3, 3),
        ((2, 2), 1, 2),
        ((2, 2), 2, 3),
    ],
)
def test_spatial_bounds_rejects_inconsistent_shapes(spatial, lower, upper):
    with pytest.raises(ValueError, match="spatial_bounds"):
        _cooc_cuda.spatial_bounds(
            cp.zeros(spatial, cp.float32),
            cp.empty(lower, cp.float32),
            cp.empty(upper, cp.float32),
            cp.cuda.get_current_stream().ptr,
        )


@pytest.mark.parametrize(
    ("spatial", "labels", "lower", "upper", "keys"),
    [
        ((0, 2), 0, 2, 2, 0),
        ((2, 0), 2, 0, 0, 2),
        ((2, 1), 2, 1, 1, 2),
        ((2, 3), 2, 3, 3, 2),
        ((2, 2), 1, 2, 2, 2),
        ((2, 2), 2, 1, 2, 2),
        ((2, 2), 2, 2, 3, 2),
        ((2, 2), 2, 2, 2, 1),
    ],
)
def test_spatial_keys_rejects_inconsistent_shapes(spatial, labels, lower, upper, keys):
    with pytest.raises(ValueError, match="spatial_keys"):
        _cooc_cuda.spatial_keys(
            cp.zeros(spatial, cp.float32),
            cp.zeros(labels, cp.int32),
            cp.zeros(lower, cp.float32),
            cp.ones(upper, cp.float32),
            cp.empty(keys, cp.uint64),
            cp.cuda.get_current_stream().ptr,
        )


@pytest.fixture
def tile_inputs():
    points = cp.zeros((1, 2), cp.float32)
    offsets = cp.asarray([0, 1], cp.int32)
    tiles = cp.empty((1, _cooc_cuda.TILE_BYTES), cp.uint8)
    bounds = cp.empty((1, 2, 2), cp.float32)
    super_bounds = cp.empty((1, 2, 2), cp.float32)
    return points, offsets, tiles, bounds, super_bounds, cp.cuda.get_current_stream().ptr


def test_build_tiles_rejects_inconsistent_shapes(tile_inputs):
    points, offsets, tiles, bounds, super_bounds, stream = tile_inputs
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points[:0], offsets, offsets, tiles, bounds, stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points[:, :1], offsets, offsets, tiles, cp.empty((1, 1, 2), cp.float32), stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(
            cp.zeros((1, 3), cp.float32), offsets, offsets, tiles, cp.empty((1, 3, 2), cp.float32), stream
        )
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets[:1], offsets[:1], tiles, bounds, stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets, cp.zeros(3, cp.int32), tiles, bounds, stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets, offsets, tiles[:, :-1], bounds, stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets, offsets, tiles, cp.empty((1, 3, 2), cp.float32), stream)
    misaligned_tiles = cp.empty(tiles.size + 1, cp.uint8)[1:].reshape(tiles.shape)
    misaligned_bounds = cp.empty(bounds.size + 1, cp.float32)[1:].reshape(bounds.shape)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets, offsets, misaligned_tiles, bounds, stream)
    with pytest.raises(ValueError, match="build_tiles"):
        _cooc_cuda.build_tiles(points, offsets, offsets, tiles, misaligned_bounds, stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles[:, :-1], bounds, super_bounds, stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles, cp.empty((1, 1, 2), cp.float32), cp.empty((1, 1, 2), cp.float32), stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles, cp.empty((1, 3, 2), cp.float32), cp.empty((1, 3, 2), cp.float32), stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles, bounds, cp.empty((2, 2, 2), cp.float32), stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(misaligned_tiles, bounds, super_bounds, stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles, misaligned_bounds, super_bounds, stream)
    with pytest.raises(ValueError, match="build_super_bounds"):
        _cooc_cuda.build_super_bounds(tiles, bounds, misaligned_bounds, stream)
    counts = cp.zeros((2, 2, 3), cp.uint64)
    thresholds = cp.zeros(3, cp.float32)
    _cooc_cuda.build_tiles(points, offsets, offsets, tiles, bounds, stream)
    _cooc_cuda.build_super_bounds(tiles, bounds, super_bounds, stream)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points[:0], tiles, bounds, super_bounds, thresholds, counts, 0, 1, stream)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points[:, :1], tiles, bounds, super_bounds, thresholds, counts, 0, 1, stream)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(
            cp.zeros((1, 3), cp.float32), tiles, bounds, super_bounds, thresholds, counts, 0, 1, stream
        )
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points, misaligned_tiles, bounds, super_bounds, thresholds, counts, 0, 1, stream)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points, tiles, misaligned_bounds, super_bounds, thresholds, counts, 0, 1, stream)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points, tiles, bounds, misaligned_bounds, thresholds, counts, 0, 1, stream)


def test_bindings_reject_output_dtype_conversion(tile_inputs):
    points, offsets, tiles, bounds, super_bounds, stream = tile_inputs
    labels = cp.zeros(1, cp.int32)
    lower = cp.zeros(2, cp.float32)
    upper = cp.ones(2, cp.float32)
    with pytest.raises(TypeError):
        _cooc_cuda.spatial_bounds(points, cp.empty(2, cp.float64), upper, stream)
    with pytest.raises(TypeError):
        _cooc_cuda.spatial_bounds(points, lower, cp.empty(2, cp.float64), stream)
    with pytest.raises(TypeError):
        _cooc_cuda.spatial_keys(points, labels, lower, upper, cp.empty(1, cp.int64), stream)
    with pytest.raises(TypeError):
        _cooc_cuda.build_tiles(points, offsets, offsets, cp.empty(tiles.shape, cp.int8), bounds, stream)
    with pytest.raises(TypeError):
        _cooc_cuda.build_tiles(points, offsets, offsets, tiles, cp.empty(bounds.shape, cp.float64), stream)
    _cooc_cuda.build_tiles(points, offsets, offsets, tiles, bounds, stream)
    _cooc_cuda.build_super_bounds(tiles, bounds, super_bounds, stream)
    with pytest.raises(TypeError):
        _cooc_cuda.build_super_bounds(tiles, bounds, cp.empty(bounds.shape, cp.float64), stream)
    with pytest.raises(TypeError):
        _cooc_cuda.count_tiles(
            points, tiles, bounds, super_bounds, cp.ones(2, cp.float32), cp.zeros((1, 1, 2), cp.int64), 0, 1, stream
        )
    counts = cp.ones((2, 2, 2), cp.uint64)
    order = cp.arange(2, dtype=cp.int64)
    with pytest.raises(TypeError):
        _cooc_cuda.normalize(counts, order, cp.empty((2, 2), cp.float64), cp.empty((2, 2, 2), cp.float32), stream)
    with pytest.raises(TypeError):
        _cooc_cuda.normalize(counts, order, cp.empty((2, 2), cp.float32), cp.empty((2, 2, 2), cp.float64), stream)


@pytest.mark.parametrize(
    ("bins", "count_shape", "rank", "n_devices", "super_shape"),
    [
        (0, (2, 0), 0, 1, (1, 2, 2)),
        (3, (2, 2), 0, 1, (1, 2, 2)),
        (3, (2, 2, 2), 0, 1, (1, 2, 2)),
        (3, (2, 1, 3), 0, 1, (1, 2, 2)),
        (3, (6,), 0, 1, (1, 2, 2)),
        (3, (2, 2, 3), -1, 1, (1, 2, 2)),
        (3, (2, 2, 3), 1, 1, (1, 2, 2)),
        (3, (2, 2, 3), 0, 0, (1, 2, 2)),
        (3, (2, 2, 3), 0, 1, (1, 1, 2)),
        (3, (2, 2, 3), 0, 1, (1, 3, 2)),
        (3, (2, 2, 3), 0, 1, (2, 2, 2)),
    ],
)
def test_count_tiles_rejects_inconsistent_shapes(tile_inputs, bins, count_shape, *, rank, n_devices, super_shape):
    points, offsets, tiles, bounds, _, stream = tile_inputs
    _cooc_cuda.build_tiles(points, offsets, offsets, tiles, bounds, stream)
    thresholds = cp.zeros(bins, cp.float32)
    counts = cp.zeros(count_shape, cp.uint64)
    super_bounds = cp.empty(super_shape, cp.float32)
    with pytest.raises(ValueError, match="count_tiles"):
        _cooc_cuda.count_tiles(points, tiles, bounds, super_bounds, thresholds, counts, rank, n_devices, stream)


@pytest.mark.parametrize(
    ("buffer", "shape"),
    [
        ("counts", (0, 0, 3)),
        ("counts", (4, 3)),
        ("counts", (2, 1, 3)),
        ("counts", (2, 2, 1)),
        ("order", (2,)),
        ("order", (1, 3)),
        ("marginals", (6,)),
        ("marginals", (2, 3)),
        ("out", (4, 3)),
        ("out", (3, 2, 2)),
    ],
)
def test_normalize_rejects_inconsistent_shapes(buffer, shape):
    shapes = {"counts": (2, 2, 3), "order": (3,), "marginals": (3, 2), "out": (2, 2, 3)}
    shapes[buffer] = shape
    with pytest.raises(ValueError, match="normalize"):
        _cooc_cuda.normalize(
            cp.zeros(shapes["counts"], cp.uint64),
            cp.arange(np.prod(shapes["order"]), dtype=cp.int64).reshape(shapes["order"]),
            cp.empty(shapes["marginals"], cp.float32),
            cp.empty(shapes["out"], cp.float32),
            cp.cuda.get_current_stream().ptr,
        )


def _reference_counts(points, labels, thresholds):
    i, j = np.triu_indices(len(points), k=1)
    with np.errstate(invalid="ignore"):
        distances = np.square(points[i] - points[j]).sum(axis=1)
    k = int(labels.max()) + 1
    pairs = np.minimum(labels[i], labels[j]) * k + np.maximum(labels[i], labels[j])
    counts = [np.bincount(pairs[distances <= threshold], minlength=k * k) for threshold in thresholds]
    return np.stack(counts, axis=-1).reshape(k, k, len(thresholds))


@pytest.mark.parametrize("bins", [513, 3500])
def test_spatial_tiles_count_partial_and_empty_categories(bins):
    rng = np.random.default_rng(42)
    points = rng.integers(0, 32, size=(75, 2)).astype(np.float32)
    labels = rng.permutation(np.repeat([0, 2], [34, 41])).astype(np.int32)
    thresholds = np.arange(bins, dtype=np.float32)
    g_points = cp.asarray(points)
    g_labels = cp.asarray(labels)
    g_thresh = cp.asarray(thresholds)
    counts = _count_spatial_tiles(g_points, g_labels, g_thresh, 3, [0]).get()
    within = _count_spatial_tiles(g_points, g_labels, g_thresh, 3, [0], within_categories=True).get()

    ref = _reference_counts(points, labels, thresholds)
    np.testing.assert_array_equal(counts, ref)
    np.testing.assert_array_equal(within, ref[np.arange(3), np.arange(3)])


def test_spatial_tiles_scan_with_one_count_buffer(cupy_pool):
    k = 64
    thresholds = cp.arange(1024, dtype=cp.float32)
    points = cp.zeros((3, 2), dtype=cp.float32)
    points[:, 0] = cp.arange(3, dtype=cp.float32)
    labels = cp.asarray([0, k - 1, k - 1], dtype=cp.int32)
    count_bytes = k * k * len(thresholds) * np.dtype(np.uint64).itemsize
    cupy_pool.set_limit(size=count_bytes * 3 // 2)

    counts = _count_spatial_tiles(points, labels, thresholds, k, [points.device.id])

    expected = np.searchsorted([1, 4], np.arange(len(thresholds)), side="right")
    np.testing.assert_array_equal(counts[0, -1].get(), expected)


@pytest.mark.parametrize("scan_limit", [512, 1026])
def test_spatial_tiles_scan_in_batches(monkeypatch, scan_limit):
    thresholds = np.arange(513, dtype=np.float32)
    points = np.zeros((6, 2), dtype=np.float32)
    points[:, 0] = np.arange(6, dtype=np.float32)
    labels = np.repeat(np.arange(3, dtype=np.int32), 2)
    monkeypatch.setattr(_co_oc, "_MAX_SCAN_ELEMENTS", scan_limit)
    cumsum = cp.cumsum

    def bounded_cumsum(a, axis=None, out=None):
        if a.dtype == cp.uint64:
            assert out.data.ptr == a.data.ptr
            if axis is not None:
                assert a.size <= scan_limit
        return cumsum(a, axis=axis, out=out)

    monkeypatch.setattr(cp, "cumsum", bounded_cumsum)
    counts = _count_spatial_tiles(cp.asarray(points), cp.asarray(labels), cp.asarray(thresholds), 3, [0])
    np.testing.assert_array_equal(counts.get(), _reference_counts(points, labels, thresholds))


def test_spatial_tiles_skip_idle_devices(monkeypatch):
    points = cp.zeros((2, 2), dtype=cp.float32)
    labels = cp.zeros(2, dtype=cp.int32)
    source = points.device.id
    copy_inputs = _co_oc._copies_on_device

    def copy_to_active_device(arrays, device):
        assert device == source, "copied inputs to a GPU with no tile rows"
        return copy_inputs(arrays, device)

    monkeypatch.setattr(_co_oc, "_copies_on_device", copy_to_active_device)
    counts = _count_spatial_tiles(points, labels, cp.zeros(1, dtype=cp.float32), 1, [source, source + 1])

    np.testing.assert_array_equal(counts.get(), [[[1]]])


def test_co_occurrence_nonfinite_coordinates_and_signed_radii():
    points = np.zeros((9, 2), dtype=np.float32)
    points[:, -1] = [0, 0, 1, 2, 4, np.inf, np.inf, -np.inf, np.nan]
    labels = np.array([0, 1, 1, 0, 128, 0, 128, 1, 128], dtype=np.int32)
    radii = np.array([-8, -4, -1, 0, 1, np.inf, np.nan], dtype=np.float32)
    adata = AnnData(shape=(len(points), 0))
    adata.obsm["spatial"] = points
    adata.obs["cluster"] = pd.Categorical.from_codes(labels, categories=range(labels.max() + 1))
    occ, interval = co_occurrence(adata, "cluster", interval=radii, multi_gpu=False, copy=True)

    np.testing.assert_array_equal(interval, radii)
    counts = _reference_counts(points, labels, radii[1:] ** 2).astype(np.float64)
    directed = counts + counts.swapaxes(0, 1)
    marginal = directed.sum(axis=0)
    denominator = marginal[:, None, :] * marginal[None, :, :]
    expected = np.divide(
        directed * directed.sum(axis=(0, 1)), denominator, out=np.zeros_like(directed), where=denominator != 0
    )
    np.testing.assert_allclose(occ, expected, rtol=1e-6)


def test_co_occurrence_coincident_cells_and_radius_ties():
    # The first cluster contributes more than 2**32 unordered pairs at radius zero.
    n = 100_001
    spatial = cp.zeros((n + 2, 2), dtype=cp.float32)
    spatial[n:] = cp.asarray([3, 4])
    labels = cp.zeros(n + 2, dtype=cp.int32)
    labels[n:] = 1
    below_five = np.nextafter(np.float32(5), np.float32(0))
    radii = cp.asarray([0, 0, below_five, 5, 5], dtype=cp.float32)
    counts = _count_spatial_tiles(spatial, labels, radii[1:] ** 2, 2, [0]).get()
    for i, cross_pairs in enumerate([0, 0, 2 * n, 2 * n]):
        expected = np.array([[n * (n - 1) // 2, cross_pairs], [0, 1]], dtype=np.uint64)
        np.testing.assert_array_equal(counts[:, :, i], expected)


@pytest.mark.two_gpus
@pytest.mark.parametrize("devices", [[1], [1, 0]])
def test_co_occurrence_uses_requested_devices(adata: AnnData, devices, monkeypatch):
    single, _ = co_occurrence(adata, "leiden", copy=True, multi_gpu=False)
    count_tiles = _cooc_cuda.count_tiles
    launched = []

    def record_device(*args):
        launched.append(cp.cuda.Device().id)
        return count_tiles(*args)

    monkeypatch.setattr(_cooc_cuda, "count_tiles", record_device)
    actual, _ = co_occurrence(adata, "leiden", copy=True, multi_gpu=devices)

    assert sorted(launched) == sorted(devices)
    np.testing.assert_array_equal(actual, single)


@pytest.mark.two_gpus
def test_spatial_tiles_prep_uses_source_device():
    rng = np.random.default_rng(42)
    points = rng.integers(0, 32, size=(64, 2)).astype(np.float32)
    labels = rng.integers(0, 3, size=64, dtype=np.int32)
    thresholds = np.arange(32, dtype=np.float32)
    with cp.cuda.Device(1):
        dev_points = cp.asarray(points)
        dev_labels = cp.asarray(labels)
        dev_thresholds = cp.asarray(thresholds)
    with cp.cuda.Device(0):
        counts = _count_spatial_tiles(dev_points, dev_labels, dev_thresholds, 3, [0, 1])

    assert counts.device.id == 1
    np.testing.assert_array_equal(counts.get(), _reference_counts(points, labels, thresholds))


def test_co_occurrence_with_multi_gpu_param(adata: AnnData):
    """Test co_occurrence function with multi_gpu parameter."""
    # Test with multi_gpu=False (single GPU)
    arr_single, interval_single = co_occurrence(adata, cluster_key="leiden", copy=True, multi_gpu=False)

    arr_multi, interval_multi = co_occurrence(adata, cluster_key="leiden", copy=True, multi_gpu=True)

    # Results should match
    np.testing.assert_array_equal(interval_single, interval_multi)
    np.testing.assert_allclose(arr_single, arr_multi)


def test_find_min_max():
    """Test _find_min_max computes valid threshold bounds."""
    # Create random spatial data
    np.random.seed(42)
    spatial = cp.asarray(np.random.rand(100, 2).astype(np.float32))

    thresh_min, thresh_max = _find_min_max(spatial)

    # Both should be positive floats
    assert thresh_min > 0
    assert thresh_max > 0
    # thresh_min is distance between two closest points (by coordinate sum)
    # thresh_max is half the distance between points with min and max coordinate sums
    assert np.isfinite(float(thresh_min))
    assert np.isfinite(float(thresh_max))


@pytest.mark.parametrize(
    ("thresholds", "add_nonfinite"),
    [
        (np.linspace(0, 1500, 60, dtype=np.float32) ** 2, False),
        (np.linspace(0, 120, 200, dtype=np.float32) ** 2, False),
        (np.array([80.0**2], dtype=np.float32), False),
        (np.linspace(0, 300, 40, dtype=np.float32) ** 2, True),
    ],
)
def test_spatial_tiles_2d_fast_paths_and_pruning(thresholds, add_nonfinite):
    rng = np.random.default_rng(5)
    n, k = 2600, 4
    points = rng.integers(0, 1000, size=(n, 2)).astype(np.float32)
    labels = rng.choice(k, n, p=[0.85, 0.0, 0.0, 0.15]).astype(np.int32)
    if add_nonfinite:
        points[rng.integers(0, n, 7), rng.integers(0, 2, 7)] = [
            np.nan,
            np.inf,
            -np.inf,
            np.nan,
            np.inf,
            np.nan,
            np.inf,
        ]
    g_points = cp.asarray(points)
    g_labels = cp.asarray(labels)
    g_thresh = cp.asarray(thresholds)
    counts = _count_spatial_tiles(g_points, g_labels, g_thresh, k, [0]).get()
    within = _count_spatial_tiles(g_points, g_labels, g_thresh, k, [0], within_categories=True).get()
    ref = _reference_counts(points, labels, thresholds)
    np.testing.assert_array_equal(counts, ref)
    np.testing.assert_array_equal(within, ref[np.arange(k), np.arange(k)])


def test_co_occurrence_fma_boundary():
    # fmaf(0.2f, 0.2f, 0.1f * 0.1f) == 0.05f in FP32 (whereas non-FMA rounds up).
    # Include one origin cell in cluster 1 so the tile pair spans [lo, hi] and runs
    # both the 2D narrow fast path (full 32x32 tile) and the fallback path (partial tile).
    tile1 = np.tile(np.array([0.2, 0.1], dtype=np.float32), (32, 1))
    tile1[0] = (0.0, 0.0)
    t0 = np.float32(0.05)
    thresholds = cp.asarray([np.nextafter(t0, np.float32(0.0)), t0], dtype=cp.float32)
    for n1 in (32, 31):
        pts = np.vstack([np.zeros((32, 2), dtype=np.float32), tile1[:n1]])
        labels = np.repeat(np.array([0, 1], dtype=np.int32), [32, n1])
        counts = _count_spatial_tiles(cp.asarray(pts), cp.asarray(labels), thresholds, 2, [0]).get()
        assert counts[0, 1, 0] == 32
        assert counts[0, 1, 1] == 32 * n1


def test_normalize_large_directed_total():
    # Directed total exceeds 2**24 per lane, where FP32 accumulation stalls on +1.0f.
    k = 2048
    counts_cpu = np.triu(np.ones((k, k), dtype=np.uint64))[:, :, None]
    counts_cpu[0, :32, 0] = 1 << 24
    counts = cp.asarray(counts_cpu)
    order = cp.zeros(1, dtype=cp.int64)
    marginals = cp.empty((1, k), dtype=cp.float32)
    out = cp.empty((k, k, 1), dtype=cp.float32)
    _cooc_cuda.normalize(counts, order, marginals, out, cp.cuda.get_current_stream().ptr)
    actual = out.get()

    directed = counts_cpu.astype(np.float64)
    directed = directed + directed.swapaxes(0, 1)
    total = directed.sum()
    marg = directed.sum(axis=0)
    expected = directed * total / (marg[:, None, :] * marg[None, :, :])
    np.testing.assert_allclose(actual, expected, rtol=1e-4)


@pytest.mark.parametrize(
    "coords",
    [
        [[-3e38, 0.0], [0.0, 0.0], [3e38, 0.0]],
        [[-3e38, -3e38], [0.0, 0.0], [3e38, 3e38]],
    ],
)
def test_spatial_keys_extreme_finite_span(coords):
    points = cp.asarray(coords, dtype=cp.float32)
    labels = cp.zeros(3, dtype=cp.int32)
    lower = cp.empty(2, dtype=cp.float32)
    upper = cp.empty(2, dtype=cp.float32)
    keys = cp.empty(3, dtype=cp.uint64)
    stream = cp.cuda.get_current_stream().ptr
    _cooc_cuda.spatial_bounds(points, lower, upper, stream)
    _cooc_cuda.spatial_keys(points, labels, lower, upper, keys, stream)
    keys_cpu = keys.get()
    assert keys_cpu[0] < keys_cpu[1] < keys_cpu[2]


def test_co_occurrence_auto_interval_with_nonfinite():
    adata = AnnData(shape=(4, 0))
    adata.obsm["spatial"] = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [np.nan, 0.0]], dtype=np.float32)
    adata.obs["cluster"] = pd.Categorical([0, 1, 0, 1])
    occ, interval = co_occurrence(adata, "cluster", interval=5, multi_gpu=False, copy=True)
    assert np.all(np.isfinite(interval))
    assert np.any(occ > 0)


def test_co_occurrence_auto_interval_precision():
    adata_large = AnnData(shape=(3, 0))
    adata_large.obsm["spatial"] = np.array([[0.0, 0.0], [1e19, 0.0], [2e19, 0.0]], dtype=np.float32)
    adata_large.obs["cluster"] = pd.Categorical([0, 0, 0])
    _, interval_large = co_occurrence(adata_large, "cluster", interval=3, multi_gpu=False, copy=True)
    assert np.all(np.isfinite(interval_large))
    np.testing.assert_array_equal(interval_large, np.array([1e19, 1e19, 1e19], dtype=np.float32))

    for second_pt in ([1.0, 1.0], [0.1, 0.4]):
        adata_pair = AnnData(shape=(2, 0))
        adata_pair.obsm["spatial"] = np.array([[0.0, 0.0], second_pt], dtype=np.float32)
        adata_pair.obs["cluster"] = pd.Categorical([0, 0])
        occ_pair, _ = co_occurrence(adata_pair, "cluster", interval=3, multi_gpu=False, copy=True)
        np.testing.assert_array_equal(occ_pair[0, 0], np.array([0.0, 1.0], dtype=np.float32))


def test_co_occurrence_managed_memory_allocator():
    prev_alloc = cp.cuda.get_allocator()
    cp.cuda.set_allocator(cp.cuda.memory.malloc_managed)
    try:
        managed_pts = cp.zeros((3, 2), dtype=cp.float32)
        managed_labs = cp.zeros(3, dtype=cp.int32)
        managed_thresh = cp.array([1.0], dtype=cp.float32)
        same_managed = _co_oc._to_device_array(managed_pts, managed_pts.device.id, dtype=cp.float32, order="C")
        assert same_managed.data.ptr == managed_pts.data.ptr
    finally:
        cp.cuda.set_allocator(prev_alloc)

    ordinary_pts = cp.zeros((3, 2), dtype=cp.float32)
    same_ordinary = _co_oc._to_device_array(ordinary_pts, ordinary_pts.device.id, dtype=cp.float32, order="C")
    assert same_ordinary.data.ptr == ordinary_pts.data.ptr

    adata = AnnData(shape=(3, 0))
    adata.obsm["spatial"] = managed_pts
    adata.obs["cluster"] = pd.Categorical([0, 0, 0])
    occ, _ = co_occurrence(adata, "cluster", interval=[0, 1], multi_gpu=False, copy=True)
    np.testing.assert_array_equal(occ, np.ones((1, 1, 1), dtype=np.float32))

    counts = _count_spatial_tiles(managed_pts, managed_labs, managed_thresh, 1, [managed_pts.device.id]).get()
    np.testing.assert_array_equal(counts, np.array([[[3]]], dtype=np.uint64))


def test_normalize_category_renumbering_invariance():
    pts = np.vstack(
        [
            np.zeros((5000, 2), dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
            np.tile(np.array([2.0, 0.0], dtype=np.float32), (4095, 1)),
        ]
    )
    labels_fwd = np.array([0] * 5001 + list(range(1, 4096)), dtype=np.int32)
    labels_rev = 4095 - labels_fwd

    scores = []
    for labels, cat_a in ((labels_fwd, 0), (labels_rev, 4095)):
        adata = AnnData(shape=(len(pts), 0))
        adata.obsm["spatial"] = pts
        adata.obs["cluster"] = pd.Categorical.from_codes(labels, categories=range(4096))
        occ, _ = co_occurrence(adata, "cluster", interval=[0.0, 1.0], multi_gpu=False, copy=True)
        scores.append(float(occ[cat_a, cat_a, 0]))

    assert scores[0] == scores[1]
    analytical = 25_005_000 * 41_778_120 / (25_009_095**2)
    assert np.isclose(scores[0], analytical, rtol=1e-6)


@pytest.mark.two_gpus
@pytest.mark.parametrize("devices", [[1], [0]])
def test_co_occurrence_foreign_device_async_pool(adata: AnnData, devices):
    expected, expected_interval = co_occurrence(adata, "leiden", copy=True, multi_gpu=False)
    prev_alloc = cp.cuda.get_allocator()
    pool = cp.cuda.MemoryAsyncPool()
    cp.cuda.set_allocator(pool.malloc)
    try:
        adata_gpu = adata.copy()
        with cp.cuda.Device(1):
            adata_gpu.obsm["spatial"] = cp.asarray(adata.obsm["spatial"], dtype=cp.float32)
        with cp.cuda.Device(0):
            actual, actual_interval = co_occurrence(adata_gpu, "leiden", copy=True, multi_gpu=devices)
    finally:
        cp.cuda.set_allocator(prev_alloc)
    np.testing.assert_array_equal(actual_interval, expected_interval)
    np.testing.assert_array_equal(actual, expected)
