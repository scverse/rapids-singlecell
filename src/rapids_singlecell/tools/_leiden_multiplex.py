from __future__ import annotations

import math
from fractions import Fraction
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np
from packaging.version import Version

from rapids_singlecell._cuda import _leiden_cuda
from rapids_singlecell._utils._random import _seed_from_rng
from rapids_singlecell.get import X_to_GPU

from ._leiden import (
    _HOST_ZERO_COPY,
    _N_ITER_WARN,
    _as_csr,
    _as_finite_float,
    _compact_initial_membership,
    _cuda_memory_errors,
    _ingest,
    _input_device,
    _reads_host_memory,
    _retry_ingest_oom,
    _size_ordered_codes,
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


@_retry_ingest_oom
def _ingest_layer(
    adjacency: Any,
    *,
    use_weights: bool,
    device: int,
    host_zero_copy: bool,
) -> tuple[SimpleNamespace | None, bool, int, int]:
    """Apply native Leiden's CSR and weight semantics without CPU float32 widening."""
    source = _input_device(adjacency)
    device_ctx: Any = cp.cuda.Device(device if source is None else source)
    with device_ctx:
        csr = _as_csr(adjacency, use_weights=use_weights)
    if not csr.nnz:
        return None, use_weights, 0, 0
    if source not in (None, device):
        csr = X_to_GPU(csr, device=device)
    host_input = host_zero_copy and source is None
    graph, info, weighted, scale_exp = _ingest(csr, use_weights=use_weights, host_input=host_input)
    if _CSR_NNZ_LIMIT is not None and info["nnz_counted"] > _CSR_NNZ_LIMIT:
        raise ValueError("Multiplex layers with 2**31 or more stored edges require CuPy 14.1 or later.")
    if not info["nnz_counted"]:
        return None, weighted, 0, 0
    wmax = float(info["wmax"])
    if weighted and wmax > 0.0:
        _, exp_w = math.frexp(wmax)
        val_shift = -exp_w
    else:
        val_shift = 0
    return graph, weighted, val_shift, scale_exp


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


def _compute_active_scales(
    active: list[int],
    *,
    volumes: list[float],
    masses: list[tuple[float, int]],
    min_edges: list[float],
    min_ks: list[float],
    resolutions: list[float],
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
        mass_mant, mass_exp = masses[i]
        exp_diff = mass_exp - max_mass_exp
        mant_ratio = mass_mant / max_mass_mant
        factor = math.ldexp(mant_ratio, exp_diff)
        scale = factor / vol
        log_factor = math.log(mant_ratio) + exp_diff * ln2
        log_vol = math.log(vol)
        min_edge = min_edges[i]
        if factor <= 0.0 or scale <= 0.0 or not math.isfinite(scale) or min_edge <= 0.0:
            raise ValueError(underflow_msg)
        if math.log(min_edge) + log_factor - log_vol < log_tiny:
            raise ValueError(underflow_msg)
        alpha = factor * gamma
        if gamma > 0.0 and min_ks[i] > 0.0:
            # The kernel squares normalized strengths before applying alpha.
            # A large resolution can hide a subnormal intermediate product.
            log_product = 2.0 * (math.log(min_ks[i]) - log_vol)
            log_null = log_factor + math.log(gamma) + log_product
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
    use_weights: bool,
    n_iterations: int,
    rng: np.random.Generator,
    initial_membership: Any = None,
    compute_quality: bool = True,
) -> SimpleNamespace:
    """Optimize one partition for the layer-weighted sum of RBConfiguration qualities."""
    n = _validate_layer_shapes(graphs)
    n_layers = len(graphs)
    res_list = _validate_float_sequence(resolutions, n_layers=n_layers, name="resolution")
    weight_list = _validate_float_sequence(weights, n_layers=n_layers, name="layer_weights")

    current_device: Any = cp.cuda.Device()
    device = int(current_device.id)
    host_zero_copy = _HOST_ZERO_COPY and _reads_host_memory(device)
    stream = cp.cuda.get_current_stream().ptr

    layer_graphs: list[SimpleNamespace | None] = []
    layer_weighted: list[bool] = []
    layer_shifts: list[int] = []
    layer_scale_exps: list[int] = []
    for graph in graphs:
        ingested, weighted, val_shift, scale_exp = _ingest_layer(
            graph,
            use_weights=use_weights,
            device=device,
            host_zero_copy=host_zero_copy,
        )
        layer_graphs.append(ingested)
        layer_weighted.append(weighted)
        layer_shifts.append(val_shift)
        layer_scale_exps.append(scale_exp)

    init_labels = _compact_initial_membership(initial_membership, n)

    k_raws: list[Any] = []
    volumes: list[float] = []
    min_edges: list[float] = []
    min_ks: list[float] = []
    for graph, weighted, val_shift in zip(layer_graphs, layer_weighted, layer_shifts, strict=True):
        if graph is None:
            k_raws.append(None)
            volumes.append(0.0)
            min_edges.append(0.0)
            min_ks.append(0.0)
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
        k_raws.append(k_out)
        volumes.append(float(stats["volume"]))
        min_edges.append(float(stats["min_edge"]))
        min_ks.append(float(stats["min_k"]))

    if any(not math.isfinite(v) for v in volumes):
        raise ValueError("Multiplex layer volumes must be finite. Rescale the input weights.")
    masses = [
        _scaled_mass(w, v, shift, scale_exp)
        for w, v, shift, scale_exp in zip(weight_list, volumes, layer_shifts, layer_scale_exps, strict=True)
    ]
    quality_factors = [
        (w, v, scale_exp - shift)
        for w, v, shift, scale_exp in zip(weight_list, volumes, layer_shifts, layer_scale_exps, strict=True)
    ]

    active = [i for i in range(n_layers) if weight_list[i] > 0.0 and volumes[i] > 0.0]
    labels_out: cp.ndarray
    if active:
        scales, alphas = _compute_active_scales(
            active,
            volumes=volumes,
            masses=masses,
            min_edges=min_edges,
            min_ks=min_ks,
            resolutions=res_list,
        )
        layer_tuples = []
        for i, scale in zip(active, scales, strict=True):
            graph = layer_graphs[i]
            assert graph is not None
            layer_tuples.append((graph.indptr, graph.indices, graph.data, layer_weighted[i], scale, layer_shifts[i]))
        fused_indptr, fused_indices, fused_data = _ld.multiplex_fuse(layer_tuples, n, stream)
        k_norm = cp.empty((n, len(active)), dtype=cp.float64, order="C")
        for col, i in enumerate(active):
            k_raw = k_raws[i]
            assert k_raw is not None
            k_norm[:, col] = k_raw / volumes[i]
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
        )
        del fused_indptr, fused_indices, fused_data, k_norm, alpha_dev
    elif init_labels is not None:
        labels_out = init_labels
        n_comms = int(init_labels.max()) + 1 if n > 0 else 0
    else:
        labels_out = cp.arange(n, dtype=cp.int32)
        n_comms = n

    modularity: list[float] | None = None
    quality: float | None = None
    if compute_quality:
        modularity = [0.0] * n_layers
        for i, (graph, weighted, val_shift, k_raw, vol, gamma) in enumerate(
            zip(layer_graphs, layer_weighted, layer_shifts, k_raws, volumes, res_list, strict=True)
        ):
            if graph is None or k_raw is None or vol <= 0.0:
                continue
            modularity[i] = float(
                _ld.multiplex_layer_modularity(
                    graph.indptr,
                    graph.indices,
                    graph.data,
                    weighted,
                    labels_out,
                    int(n_comms),
                    k_raw,
                    vol,
                    gamma,
                    stream,
                    val_shift=val_shift,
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
