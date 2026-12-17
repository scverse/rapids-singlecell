from __future__ import annotations

from types import SimpleNamespace

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_records as records


@pytest.mark.parametrize(
    "error",
    [
        cp.cuda.runtime.CUDARuntimeError(2),
        cp.cuda.cusparse.CuSparseError(2),
        RuntimeError("Wilcoxon sort failed: out of memory"),
        RuntimeError("std::bad_alloc: out_of_memory: RMM failure"),
    ],
)
@pytest.mark.parametrize("recover_oom", [True, False])
def test_retry_rank_columns(monkeypatch, error, recover_oom):
    seen = []

    def rank(_blocks, lo, hi, *_args):
        seen.append((lo, hi))
        if hi - lo > 1:
            raise error
        return (cp.array([[lo]]),)

    monkeypatch.setattr(records, "rank_records", rank)
    block = (np.array([0, 1, 2]), np.ones(2, np.uint32), np.zeros(2, np.uint16), 0)
    ctx = SimpleNamespace(group_sizes=[1, 1])
    arrays, failed = records._rank_columns([block], ctx, {}, budget=1024, recover_oom=recover_oom)
    assert seen == [(0, 2), (0, 1), (1, 2)]
    assert not failed.any()
    np.testing.assert_array_equal(arrays[0], [[0, 1]])


@pytest.mark.parametrize(
    "error",
    [
        cp.cuda.runtime.CUDARuntimeError(100),  # cudaErrorNoDevice
        cp.cuda.cusparse.CuSparseError(3),  # CUSPARSE_STATUS_INVALID_VALUE
        RuntimeError("Wilcoxon sort failed: invalid argument"),
        RuntimeError("worker exited: out of memory"),
    ],
)
def test_translate_oom_propagates_other_errors(error):
    with pytest.raises(type(error)) as exc, records._translate_oom():
        raise error
    assert exc.value is error


def test_single_gene_oom_propagates_for_large_groups(monkeypatch):
    def rank(*_args):
        raise cp.cuda.runtime.CUDARuntimeError(2)

    monkeypatch.setattr(records, "rank_records", rank)
    block = (np.array([0, 1]), np.ones(1, np.uint32), np.zeros(1, np.uint16), 0)
    ctx = SimpleNamespace(group_sizes=[1, 1])
    with pytest.raises(MemoryError) as exc:
        records._rank_columns([block], ctx, {}, budget=1024, recover_oom=False)
    assert isinstance(exc.value.__cause__, cp.cuda.runtime.CUDARuntimeError)


@pytest.mark.parametrize("cls", [cpsp.csr_matrix, cpsp.csc_matrix])
@pytest.mark.parametrize("duplicates", [True, False])
def test_unsorted_records(cls, duplicates):
    rng = np.random.default_rng(42)
    n = 128
    indices = rng.integers(n, size=(n, n)) if duplicates else rng.permuted(np.tile(np.arange(n), (n, 1)), axis=1)
    # CuPy uses atomic adds for duplicates. Keep every possible partial sum exact.
    values = cp.asarray(rng.integers(-10, 11, size=n * n), dtype=cp.float32)
    x = cls((values, cp.asarray(indices.ravel()), cp.arange(n + 1) * n), shape=(n, n))
    original = x.copy()
    canonical = x.copy()
    canonical.sum_duplicates()
    labels = np.arange(n, dtype=np.uint16) % 3

    def unpacked(a):
        yield records.csc_records(a, cp.asarray(labels))
        for piece in records.pack_records(a, labels, [13, 30, 50]):
            yield records._gather_keys([piece], 0, len(piece[0]) - 1, 3)

    for got, expected in zip(unpacked(x), unpacked(canonical), strict=True):
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))
    for attr in ("data", "indices", "indptr"):
        cp.testing.assert_array_equal(getattr(x, attr), getattr(original, attr))


def test_csr_pack_late_window():
    rng = np.random.default_rng(42)
    values = rng.integers(0, 5, (513, 400)).astype(np.float32)
    x = cpsp.csr_matrix(cp.asarray(values))
    labels = np.arange(len(values), dtype=np.uint16) % 3
    bounds = [237, 240, 399]
    packed = records.pack_records(x, labels, bounds)
    for (lo, hi), part in zip(zip(bounds[:-1], bounds[1:], strict=True), packed, strict=True):
        # SciPy's CSC constructor supplies a deterministic row order within each gene.
        expected = records.csc_records(csc_matrix(values[:, lo:hi]), cp.asarray(labels))
        for actual, ref in zip(
            records._gather_keys([part], 0, hi - lo, 3),
            records._gather_keys([expected], 0, hi - lo, 3),
            strict=True,
        ):
            cp.testing.assert_array_equal(actual, ref)
