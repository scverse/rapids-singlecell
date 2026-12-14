from __future__ import annotations

import math
from fractions import Fraction
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import cupy as cp
import cupyx.scipy.sparse as cpx_sparse
import numpy as np
from packaging.version import Version
from scipy import sparse

from rapids_singlecell._cuda import _leiden_cuda
from rapids_singlecell._utils._random import _seed_from_rng
from rapids_singlecell.get import X_to_GPU

from ._leiden import (
    _HOST_ZERO_COPY,
    _N_ITER_WARN,
    _as_aligned_contiguous_cupy,
    _as_csr,
    _as_finite_float,
    _canonicalize,
    _compact_initial_membership,
    _cuda_memory_errors,
    _current_memory_kind,
    _drop_ignored_entries,
    _ingest,
    _input_device,
    _is_aligned_contiguous_cupy,
    _lease_pinned,
    _memory_kind,
    _nonzero_mask,
    _reads_host_memory,
    _retry_ingest_oom,
    _size_ordered_codes,
    _to_device,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_ld: Any = _leiden_cuda

# CuPy < 14.1 narrows CSR offsets to int32 even for arrays with wider indices.
_CSR_NNZ_LIMIT: int | None = (
    int(np.iinfo(np.int32).max) if Version(cp.__version__) < Version("14.1") else None  # type: ignore[attr-defined]
)


def _validate_float_sequence(values: Sequence[float], *, n_layers: int, name: str) -> list[float]:
    parsed: list[float] = []
    for value in values:
        val = _as_finite_float(value)
        if val is None or val < 0.0:
            msg = f"`{name}` must be finite and non-negative, but {value!r} was passed."
            raise ValueError(msg)
        parsed.append(val)
    if len(parsed) != n_layers:
        msg = f"`{name}` needs one value per layer ({n_layers} layers)."
        raise ValueError(msg)
    return parsed


def _validate_layer_shapes(graphs: Sequence[Any]) -> int:
    if not graphs:
        raise ValueError("Multiplex Leiden requires at least one graph.")
    shapes: list[tuple[int, int]] = []
    for graph in graphs:
        shape = getattr(graph, "shape", None)
        if shape is None:
            shape = np.asarray(graph).shape
        if len(shape) != 2 or shape[0] != shape[1]:
            msg = f"adjacency must be square, but has shape {shape}."
            raise ValueError(msg)
        shapes.append((int(shape[0]), int(shape[1])))
    n = shapes[0][0]
    if any(shape != (n, n) for shape in shapes):
        raise ValueError("All multiplex graphs must have the same shape.")
    return n


def _validate_directed_sequence(*, values: bool | Sequence[bool], n_layers: int) -> list[bool]:
    if isinstance(values, bool | np.bool_):
        return [bool(values)] * n_layers
    if isinstance(values, str | bytes):
        raise ValueError("`directed` must be a bool or sequence of bools.")
    parsed: list[bool] = []
    for value in values:
        if not isinstance(value, bool | np.bool_):
            msg = f"`directed` values must be bool, but {value!r} was passed."
            raise ValueError(msg)
        parsed.append(bool(value))
    if len(parsed) != n_layers:
        msg = f"`directed` needs one value per layer ({n_layers} layers)."
        raise ValueError(msg)
    return parsed


def _transpose_csr(graph: SimpleNamespace, n: int) -> SimpleNamespace:
    """Build canonical sorted CSR transpose A.T on the same host/device and stream."""
    host = graph.host or graph.nnz >= 2**31 or (_CSR_NNZ_LIMIT is not None and graph.nnz > _CSR_NNZ_LIMIT)
    if host:
        data, indices, indptr = (cp.asnumpy(a) for a in (graph.data, graph.indices, graph.indptr))
        mat_t = sparse.csr_matrix((data, indices, indptr), shape=(n, n)).T.tocsr()
        mat_t.sort_indices()
        if graph.host:
            return SimpleNamespace(
                indptr=np.require(mat_t.indptr, requirements=("C", "A")),
                indices=np.require(mat_t.indices, requirements=("C", "A")),
                data=np.require(mat_t.data, requirements=("C", "A")),
                host=True,
                nnz=int(mat_t.indices.shape[0]),
            )
        out = _to_device(mat_t)
        out.nnz = int(out.indices.shape[0])
        return out
    indices = graph.indices.astype(cp.int32, copy=False)
    indptr = graph.indptr.astype(cp.int32, copy=False)
    gpu_t: Any = cpx_sparse.csr_matrix((graph.data, indices, indptr), shape=(n, n)).T.tocsr()
    gpu_t.sort_indices()
    return SimpleNamespace(
        indptr=cp.ascontiguousarray(gpu_t.indptr),
        indices=cp.ascontiguousarray(gpu_t.indices),
        data=cp.ascontiguousarray(gpu_t.data),
        host=False,
        nnz=int(gpu_t.indices.shape[0]),
    )


def _ingest_directed_csr(
    csr: Any,
    *,
    use_weights: bool,
    host_input: bool,
) -> tuple[SimpleNamespace, dict[str, Any], bool, int]:
    """Validate and canonicalize a directed CSR without symmetrizing A + A.T."""
    if cpx_sparse.issparse(csr):
        csr_gpu: Any = csr
        raw_arrays = (csr_gpu.indptr, csr_gpu.indices, csr_gpu.data)
        kind = _current_memory_kind()
        if kind is None:
            kind = (
                _memory_kind(raw_arrays[0])
                if isinstance(raw_arrays[0], cp.ndarray)
                else _memory_kind(cp.empty(1, dtype=cp.uint8))
            )
        aligned = [
            a
            if _is_aligned_contiguous_cupy(a) and _memory_kind(a) == kind
            else _as_aligned_contiguous_cupy(a).copy(order="C")
            for a in raw_arrays
        ]
        graph = SimpleNamespace(indptr=aligned[0], indices=aligned[1], data=aligned[2], host=False)
    elif host_input:
        graph = SimpleNamespace(
            indptr=np.require(csr.indptr, requirements=("C", "A")),
            indices=np.require(csr.indices, requirements=("C", "A")),
            data=np.require(csr.data, requirements=("C", "A")),
            host=True,
        )
    else:
        graph = _to_device(csr)
    scale_exp = 0
    stream = cp.cuda.get_current_stream().ptr
    current_device: Any = cp.cuda.Device()
    with _lease_pinned(int(current_device.id)) as pinned:
        graph.nnz = int(graph.indices.shape[0])
        info = _ld.ingest_check(
            graph.indptr,
            indices=graph.indices,
            data=graph.data,
            use_weights=use_weights,
            pinned=pinned.ptr,
            stream=stream,
        )
        if info["neg"] or info["nonfinite"]:
            raise ValueError("adjacency weights must be finite and non-negative.")
        if info["nnz_counted"] == 0:
            return graph, info, use_weights, scale_exp
        if not info["canonical"]:
            if not use_weights:
                graph.data = _nonzero_mask(graph.data).astype(np.float32)
                use_weights = True
            if info["nnz_counted"] < graph.nnz:
                graph = _drop_ignored_entries(graph, info["nnz_counted"])
                graph.nnz = int(graph.indices.shape[0])
            if graph.nnz:
                graph, _, can_scale_exp = _canonicalize(graph, info["wmax"], pinned_ptr=pinned.ptr)
                scale_exp += can_scale_exp
                graph.nnz = int(graph.indices.shape[0])
                info = _ld.ingest_check(
                    graph.indptr,
                    indices=graph.indices,
                    data=graph.data,
                    use_weights=use_weights,
                    pinned=pinned.ptr,
                    stream=stream,
                )
        elif info["nnz_counted"] < graph.nnz:
            graph = _drop_ignored_entries(graph, info["nnz_counted"])
            graph.nnz = int(graph.indices.shape[0])
    return graph, info, use_weights, scale_exp


@_retry_ingest_oom
def _ingest_layer(
    adjacency: Any,
    *,
    use_weights: bool,
    directed: bool,
    device: int,
    host_zero_copy: bool,
) -> tuple[SimpleNamespace | None, SimpleNamespace | None, bool, int, int]:
    """Apply native Leiden's CSR and weight semantics without CPU float32 widening."""
    source = _input_device(adjacency)
    device_ctx: Any = cp.cuda.Device(device if source is None else source)
    with device_ctx:
        csr = _as_csr(adjacency, use_weights=use_weights)
    n = int(csr.shape[0])
    if not csr.nnz:
        return None, None, use_weights, 0, 0
    if source not in (None, device):
        csr = X_to_GPU(csr, device=device)
    host_input = host_zero_copy and source is None
    if directed:
        graph, info, weighted, scale_exp = _ingest_directed_csr(csr, use_weights=use_weights, host_input=host_input)
    else:
        graph, info, weighted, scale_exp = _ingest(csr, use_weights=use_weights, host_input=host_input)
    if _CSR_NNZ_LIMIT is not None and info["nnz_counted"] > _CSR_NNZ_LIMIT:
        raise ValueError("Multiplex layers with 2**31 or more stored edges require CuPy 14.1 or later.")
    if not info["nnz_counted"]:
        return None, None, weighted, 0, 0
    wmax = float(info["wmax"])
    if weighted and wmax > 0.0:
        _, exp_w = math.frexp(wmax)
        val_shift = -exp_w
    else:
        val_shift = 0
    graph_t = _transpose_csr(graph, n) if directed else None
    return graph, graph_t, weighted, val_shift, scale_exp


def _scaled_mass(weight: float, scaled_vol: float, val_shift: int, scale_exp: int = 0) -> tuple[float, int]:
    """Represent ``weight * scaled_vol * 2**(scale_exp - val_shift)`` as ``(mantissa, exp)`` without overflow/underflow."""
    if weight <= 0.0 or scaled_vol <= 0.0:
        return 0.0, 0
    mw, ew = math.frexp(weight)
    mv, ev = math.frexp(scaled_vol)
    mm, em = math.frexp(mw * mv)
    return mm, ew + ev + em - val_shift + scale_exp


def _sum_quality_terms(
    factors: Sequence[tuple[float, float, int]],
    modularities: Sequence[float],
) -> float:
    """Sum ``weight * scaled_vol * 2**exp_shift * modularity`` exactly before converting to float64."""
    total = Fraction(0)
    for (weight, scaled_vol, exp_shift), q in zip(factors, modularities, strict=True):
        if weight == 0.0 or scaled_vol == 0.0 or q == 0.0:
            continue
        if not math.isfinite(q):
            raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
        term = Fraction(weight) * Fraction(scaled_vol) * Fraction(q)
        if exp_shift >= 0:
            term *= 1 << exp_shift
        else:
            term /= 1 << -exp_shift
        total += term
    try:
        quality = float(total)
    except OverflowError as err:
        raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.") from err
    if not math.isfinite(quality):
        raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
    return quality


def _sum_cpm_quality(weights: Sequence[float], scores: Sequence[float]) -> float:
    """Sum ``weight * score`` exactly before converting to float64."""
    total = Fraction(0)
    for weight, q in zip(weights, scores, strict=True):
        if weight == 0.0 or q == 0.0:
            continue
        if not math.isfinite(q):
            raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
        total += Fraction(weight) * Fraction(q)
    try:
        quality = float(total)
    except OverflowError as err:
        raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.") from err
    if not math.isfinite(quality):
        raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
    return quality


def _compute_cpm_scales(
    active_edges: list[int],
    active_null: list[int],
    *,
    weights: list[float],
    min_edges: list[float],
    shifts: list[int],
    scale_exps: list[int],
    resolutions: list[float],
    directed: list[bool],
    n: int,
) -> tuple[list[float], float, int]:
    """Validate float64 dynamic range for multiplex CPM and return ``(fuse_scales, alpha, b)``."""
    tiny = float(np.finfo(np.float64).tiny)
    log_tiny = math.log(tiny)
    ln2 = math.log(2.0)
    underflow_msg = "Multiplex edge weights span too wide a range for float64. Rescale the layers or weights."

    exps: list[int] = []
    for i in active_edges:
        _, ew = math.frexp(weights[i])
        exps.append(ew + scale_exps[i] - shifts[i])
    for i in active_null:
        mw, ew = math.frexp(weights[i])
        mg, eg = math.frexp(resolutions[i])
        _, ep = math.frexp(mw * mg)
        exps.append(ew + eg + ep + (1 if directed[i] else 0))
    max_exp = max(exps)

    fuse_scales: list[float] = []
    for i in active_edges:
        shift_diff = scale_exps[i] - shifts[i] - max_exp
        fuse_scale = math.ldexp(weights[i], shift_diff)
        log_scale = math.log(weights[i]) + shift_diff * ln2
        min_edge = min_edges[i]
        if fuse_scale <= 0.0 or not math.isfinite(fuse_scale) or min_edge <= 0.0:
            raise ValueError(underflow_msg)
        if math.log(min_edge) + log_scale < log_tiny:
            raise ValueError(underflow_msg)
        fuse_scales.append(fuse_scale)

    b = max(n - 1, 0).bit_length()
    beta_frac = Fraction(0)
    net_shift = 2 * b - max_exp
    for i in active_null:
        log_beta = math.log(weights[i]) + math.log(resolutions[i]) + (ln2 if directed[i] else 0.0) - max_exp * ln2
        if log_beta < log_tiny:
            raise ValueError(underflow_msg)
        term = Fraction(weights[i]) * Fraction(resolutions[i]) * (2 if directed[i] else 1)
        if net_shift >= 0:
            term *= 1 << net_shift
        else:
            term /= 1 << -net_shift
        beta_frac += term
    try:
        alpha_total = float(beta_frac)
    except OverflowError as err:
        raise ValueError(underflow_msg) from err
    if not math.isfinite(alpha_total):
        raise ValueError(underflow_msg)
    return fuse_scales, alpha_total, b


def _compute_active_scales(
    active: list[int],
    *,
    volumes: list[float],
    masses: list[tuple[float, int]],
    min_edges: list[float],
    min_k_outs: list[float],
    min_k_ins: list[float],
    resolutions: list[float],
    directed: list[bool],
) -> tuple[list[float], list[float]]:
    """Validate float64 dynamic range (linear edge + quadratic null model) and return ``(scales, alphas)``."""
    tiny = float(np.finfo(np.float64).tiny)
    log_tiny = math.log(tiny)
    ln2 = math.log(2.0)
    underflow_msg = "Multiplex edge weights span too wide a range for float64. Rescale the layers or weights."
    if any(masses[i][0] <= 0.0 for i in active):
        raise ValueError(underflow_msg)
    max_mass_exp, max_mass_mant = max((exp, mant) for mant, exp in (masses[i] for i in active))

    scales: list[float] = []
    alphas: list[float] = []
    for i in active:
        vol = volumes[i]
        gamma = resolutions[i]
        is_dir = directed[i]
        mass_mant, mass_exp = masses[i]
        exp_diff = mass_exp - max_mass_exp
        mant_ratio = mass_mant / max_mass_mant
        factor = math.ldexp(mant_ratio, exp_diff)
        scale = factor / vol
        edge_scale = 0.5 * scale if is_dir else scale
        log_factor = math.log(mant_ratio) + exp_diff * ln2
        log_vol = math.log(vol)
        min_edge = min_edges[i]
        if factor <= 0.0 or edge_scale <= 0.0 or not math.isfinite(scale) or min_edge <= 0.0:
            raise ValueError(underflow_msg)
        if math.log(min_edge) + log_factor - log_vol - (ln2 if is_dir else 0.0) < log_tiny:
            raise ValueError(underflow_msg)
        alpha = factor * gamma
        if gamma > 0.0 and min_k_outs[i] > 0.0 and min_k_ins[i] > 0.0:
            # The kernel multiplies normalized strengths before applying alpha.
            # A large resolution can hide a subnormal intermediate product.
            log_product = math.log(min_k_outs[i]) + math.log(min_k_ins[i]) - 2.0 * log_vol
            log_null = log_factor + math.log(gamma) + log_product - (ln2 if is_dir else 0.0)
            if not math.isfinite(alpha) or log_product < log_tiny or log_null < log_tiny:
                raise ValueError(underflow_msg)
        scales.append(scale)
        alphas.append(alpha)
    return scales, alphas


@_cuda_memory_errors()
def leiden_multiplex(
    graphs: Sequence[Any],
    resolutions: Sequence[float],
    weights: Sequence[float],
    *,
    directed: bool | Sequence[bool] = False,
    use_weights: bool,
    n_iterations: int,
    rng: np.random.Generator,
    initial_membership: Any = None,
    objective_function: str = "modularity",
    compute_quality: bool = True,
) -> SimpleNamespace:
    """Optimize one partition for the layer-weighted sum of RBConfiguration or CPM qualities."""
    objective = objective_function.lower()
    if objective not in ("modularity", "cpm"):
        msg = f"flavor='rsc' supports objective_function='modularity' or 'cpm', got {objective_function!r}."
        raise ValueError(msg)
    is_cpm = objective == "cpm"

    n = _validate_layer_shapes(graphs)
    n_layers = len(graphs)
    res_list = _validate_float_sequence(resolutions, n_layers=n_layers, name="resolution")
    weight_list = _validate_float_sequence(weights, n_layers=n_layers, name="layer_weights")
    dir_list = _validate_directed_sequence(values=directed, n_layers=n_layers)

    current_device: Any = cp.cuda.Device()
    device = int(current_device.id)
    host_zero_copy = _HOST_ZERO_COPY and _reads_host_memory(device)
    stream = cp.cuda.get_current_stream().ptr

    layer_graphs: list[SimpleNamespace | None] = []
    layer_graphs_t: list[SimpleNamespace | None] = []
    layer_weighted: list[bool] = []
    layer_shifts: list[int] = []
    layer_scale_exps: list[int] = []
    for graph, is_dir in zip(graphs, dir_list, strict=True):
        ingested, ingested_t, weighted, val_shift, scale_exp = _ingest_layer(
            graph,
            use_weights=use_weights,
            directed=is_dir,
            device=device,
            host_zero_copy=host_zero_copy,
        )
        layer_graphs.append(ingested)
        layer_graphs_t.append(ingested_t)
        layer_weighted.append(weighted)
        layer_shifts.append(val_shift)
        layer_scale_exps.append(scale_exp)

    init_labels = _compact_initial_membership(initial_membership, n)

    k_out_raws: list[Any] = []
    k_in_raws: list[Any] = []
    volumes: list[float] = []
    min_edges: list[float] = []
    min_k_outs: list[float] = []
    min_k_ins: list[float] = []
    for graph, graph_t, weighted, val_shift, is_dir in zip(
        layer_graphs, layer_graphs_t, layer_weighted, layer_shifts, dir_list, strict=True
    ):
        if graph is None:
            k_out_raws.append(None)
            k_in_raws.append(None)
            volumes.append(0.0)
            min_edges.append(0.0)
            min_k_outs.append(0.0)
            min_k_ins.append(0.0)
            continue
        k_out = cp.empty(n, dtype=cp.float64)
        stats = _ld.multiplex_layer_stats(
            graph.indptr,
            graph.indices,
            graph.data,
            weighted,
            k_out,
            stream,
            val_shift=val_shift,
        )
        k_out_raws.append(k_out)
        volumes.append(float(stats["volume"]))
        min_edges.append(float(stats["min_edge"]))
        min_k_outs.append(float(stats["min_k"]))
        if is_dir and not is_cpm:
            assert graph_t is not None
            k_in = cp.empty(n, dtype=cp.float64)
            stats_in = _ld.multiplex_layer_stats(
                graph_t.indptr,
                graph_t.indices,
                graph_t.data,
                weighted,
                k_in,
                stream,
                val_shift=val_shift,
            )
            k_in_raws.append(k_in)
            min_k_ins.append(float(stats_in["min_k"]))
        else:
            k_in_raws.append(None)
            min_k_ins.append(float(stats["min_k"]))

    if any(not math.isfinite(v) for v in volumes):
        raise ValueError("Multiplex layer volumes must be finite. Rescale the input weights.")

    labels_out: cp.ndarray
    if is_cpm:
        active_edges = [i for i in range(n_layers) if weight_list[i] > 0.0 and volumes[i] > 0.0]
        active_null = [i for i in range(n_layers) if weight_list[i] > 0.0 and res_list[i] > 0.0]
        if active_edges:
            fuse_scales, alpha_total, b = _compute_cpm_scales(
                active_edges,
                active_null,
                weights=weight_list,
                min_edges=min_edges,
                shifts=layer_shifts,
                scale_exps=layer_scale_exps,
                resolutions=res_list,
                directed=dir_list,
                n=n,
            )
            layer_tuples = []
            for i, fuse_scale in zip(active_edges, fuse_scales, strict=True):
                graph = layer_graphs[i]
                assert graph is not None
                layer_tuples.append(
                    (graph.indptr, graph.indices, graph.data, layer_weighted[i], fuse_scale, layer_shifts[i])
                )
                if dir_list[i]:
                    graph_t = layer_graphs_t[i]
                    assert graph_t is not None
                    layer_tuples.append(
                        (graph_t.indptr, graph_t.indices, graph_t.data, layer_weighted[i], fuse_scale, layer_shifts[i])
                    )
            fused_indptr, fused_indices, fused_data = _ld.multiplex_fuse(layer_tuples, n, stream)
            k_norm = cp.full((n, 1), math.ldexp(1.0, -b), dtype=cp.float64, order="C")
            alpha_dev = cp.asarray([alpha_total], dtype=cp.float64, order="C")
            eff_n_iterations = -1 if n_iterations > _N_ITER_WARN else int(n_iterations)
            seed_raw = _seed_from_rng(rng, allow_none=False)
            assert seed_raw is not None
            seed = seed_raw & 0xFFFFFFFF
            labels_out = cp.empty(n, dtype=cp.int32)
            n_comms, _ = _ld.multiplex_leiden(
                fused_indptr,
                fused_indices,
                fused_data,
                k_norm,
                alpha_dev,
                eff_n_iterations,
                seed,
                init_labels,
                labels_out,
                stream,
                directed=False,
            )
            del fused_indptr, fused_indices, fused_data, k_norm, alpha_dev
        elif init_labels is not None and not active_null:
            labels_out = init_labels
            n_comms = int(init_labels.max()) + 1 if n > 0 else 0
        else:
            labels_out = cp.arange(n, dtype=cp.int32)
            n_comms = n

        labels_host = np.asarray(labels_out.get(), dtype=np.int32)
        modularity: list[float] | None = None
        quality: float | None = None
        if compute_quality:
            modularity = [0.0] * n_layers
            empty_possible: float | None = None
            for i, (graph, weighted, val_shift, scale_exp, gamma, is_dir) in enumerate(
                zip(layer_graphs, layer_weighted, layer_shifts, layer_scale_exps, res_list, dir_list, strict=True)
            ):
                if graph is None:
                    if gamma > 0.0 and n > 0:
                        if empty_possible is None:
                            counts = np.bincount(labels_host, minlength=int(n_comms)).astype(np.int64, copy=False)
                            empty_possible = float(np.sum(counts * (counts - 1), dtype=np.int64))
                        q_val = -gamma * empty_possible * (1.0 if is_dir else 0.5)
                        if not math.isfinite(q_val):
                            raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
                        modularity[i] = float(q_val)
                    continue
                q_val = float(
                    _ld.multiplex_layer_cpm(
                        graph.indptr,
                        graph.indices,
                        graph.data,
                        weighted,
                        labels_out,
                        int(n_comms),
                        gamma,
                        is_dir,
                        stream,
                        val_shift=val_shift,
                        scale_exp=scale_exp,
                    )
                )
                if not math.isfinite(q_val):
                    raise ValueError("Multiplex quality exceeds float64 range. Rescale the layer weights.")
                modularity[i] = q_val
            quality = _sum_cpm_quality(weight_list, modularity)

        membership, n_clusters = _size_ordered_codes(labels_host)
        return SimpleNamespace(
            membership=membership,
            modularity=modularity,
            quality=quality,
            n_clusters=n_clusters,
        )

    masses = [
        _scaled_mass(w, v, shift, scale_exp)
        for w, v, shift, scale_exp in zip(weight_list, volumes, layer_shifts, layer_scale_exps, strict=True)
    ]
    quality_factors = [
        (w, v, scale_exp - shift)
        for w, v, shift, scale_exp in zip(weight_list, volumes, layer_shifts, layer_scale_exps, strict=True)
    ]

    active = [i for i in range(n_layers) if weight_list[i] > 0.0 and volumes[i] > 0.0]
    if active:
        scales, alphas = _compute_active_scales(
            active,
            volumes=volumes,
            masses=masses,
            min_edges=min_edges,
            min_k_outs=min_k_outs,
            min_k_ins=min_k_ins,
            resolutions=res_list,
            directed=dir_list,
        )
        layer_tuples = []
        for i, scale in zip(active, scales, strict=True):
            graph = layer_graphs[i]
            assert graph is not None
            if dir_list[i]:
                graph_t = layer_graphs_t[i]
                assert graph_t is not None
                half_scale = 0.5 * scale
                layer_tuples.append(
                    (graph.indptr, graph.indices, graph.data, layer_weighted[i], half_scale, layer_shifts[i])
                )
                layer_tuples.append(
                    (graph_t.indptr, graph_t.indices, graph_t.data, layer_weighted[i], half_scale, layer_shifts[i])
                )
            else:
                layer_tuples.append(
                    (graph.indptr, graph.indices, graph.data, layer_weighted[i], scale, layer_shifts[i])
                )
        fused_indptr, fused_indices, fused_data = _ld.multiplex_fuse(layer_tuples, n, stream)
        any_directed = any(dir_list[i] for i in active)
        if any_directed:
            k_norm = cp.empty((n, 2 * len(active)), dtype=cp.float64, order="C")
            for col, i in enumerate(active):
                k_out = k_out_raws[i]
                assert k_out is not None
                vol = volumes[i]
                k_norm[:, 2 * col] = k_out / vol
                if dir_list[i]:
                    k_in = k_in_raws[i]
                    assert k_in is not None
                    k_norm[:, 2 * col + 1] = k_in / vol
                else:
                    k_norm[:, 2 * col + 1] = k_out / vol
        else:
            k_norm = cp.empty((n, len(active)), dtype=cp.float64, order="C")
            for col, i in enumerate(active):
                k_out = k_out_raws[i]
                assert k_out is not None
                k_norm[:, col] = k_out / volumes[i]
        alpha_dev = cp.asarray(alphas, dtype=cp.float64, order="C")
        eff_n_iterations = -1 if n_iterations > _N_ITER_WARN else int(n_iterations)
        seed_raw = _seed_from_rng(rng, allow_none=False)
        assert seed_raw is not None
        seed = seed_raw & 0xFFFFFFFF
        labels_out = cp.empty(n, dtype=cp.int32)
        n_comms, _ = _ld.multiplex_leiden(
            fused_indptr,
            fused_indices,
            fused_data,
            k_norm,
            alpha_dev,
            eff_n_iterations,
            seed,
            init_labels,
            labels_out,
            stream,
            directed=any_directed,
        )
        del fused_indptr, fused_indices, fused_data, k_norm, alpha_dev
    elif init_labels is not None:
        labels_out = init_labels
        n_comms = int(init_labels.max()) + 1 if n > 0 else 0
    else:
        labels_out = cp.arange(n, dtype=cp.int32)
        n_comms = n

    modularity = None
    quality = None
    if compute_quality:
        modularity = [0.0] * n_layers
        for i, (graph, weighted, val_shift, k_out, k_in, vol, gamma) in enumerate(
            zip(layer_graphs, layer_weighted, layer_shifts, k_out_raws, k_in_raws, volumes, res_list, strict=True)
        ):
            if graph is None or k_out is None or vol <= 0.0:
                continue
            modularity[i] = float(
                _ld.multiplex_layer_modularity(
                    graph.indptr,
                    graph.indices,
                    graph.data,
                    weighted,
                    labels_out,
                    int(n_comms),
                    k_out,
                    vol,
                    gamma,
                    stream,
                    val_shift=val_shift,
                    k_in_raw=k_in,
                )
            )
        quality = _sum_quality_terms(quality_factors, modularity)

    membership, n_clusters = _size_ordered_codes(labels_out.get())
    return SimpleNamespace(
        membership=membership,
        modularity=modularity,
        quality=quality,
        n_clusters=n_clusters,
    )
