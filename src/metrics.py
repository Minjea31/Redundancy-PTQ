"""Representation similarity, subspace alignment, rank correlation, and paired bootstrap metrics."""

from __future__ import annotations

import numpy as np


def similarity(x: np.ndarray, seed: int = 2026) -> dict[str, np.ndarray]:
    """Compute layer-wise representation similarity metrics for [layers, tokens, hidden] activations."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D array [layers, tokens, hidden], got shape {arr.shape}"
        )

    layers, tokens, _ = arr.shape
    if layers == 0:
        empty_mat = np.zeros((0, 0), dtype=np.float64)
        return {
            "cosine": empty_mat,
            "cka": empty_mat.copy(),
            "shuffled": empty_mat.copy(),
            "norm": np.zeros((0,), dtype=np.float64),
        }

    if tokens == 0:
        zero_mat = np.zeros((layers, layers), dtype=np.float64)
        return {
            "cosine": zero_mat,
            "cka": zero_mat.copy(),
            "shuffled": zero_mat.copy(),
            "norm": np.zeros((layers,), dtype=np.float64),
        }

    norms = np.linalg.norm(arr, axis=-1)
    norm_vec = norms.mean(axis=1)

    safe_norms = np.where(norms > 0.0, norms, 1.0)
    unit = np.where(norms[..., None] > 0.0, arr / safe_norms[..., None], 0.0)

    unit_flat = unit.reshape(layers, -1)
    cosine = (unit_flat @ unit_flat.T) / tokens
    np.clip(cosine, -1.0, 1.0, out=cosine)

    rng = np.random.default_rng(seed)
    shuffled_unit = np.empty_like(unit)
    for layer_idx in range(layers):
        perm = rng.permutation(tokens)
        shuffled_unit[layer_idx] = unit[layer_idx, perm]
    shuf_flat = shuffled_unit.reshape(layers, -1)
    shuffled = (shuf_flat @ shuf_flat.T) / tokens
    np.clip(shuffled, -1.0, 1.0, out=shuffled)

    # Batched centered token Gram matrices: G[l] = X_c[l] @ X_c[l]^T.
    centered = arr - arr.mean(axis=1, keepdims=True)
    gram = centered @ np.swapaxes(centered, -1, -2)
    gram_flat = gram.reshape(layers, tokens * tokens)
    gram_norms = np.linalg.norm(gram_flat, axis=1)
    safe_gram_norms = np.where(gram_norms > 0.0, gram_norms, 1.0)
    gram_unit = np.where(
        gram_norms[:, None] > 0.0, gram_flat / safe_gram_norms[:, None], 0.0
    )
    cka = gram_unit @ gram_unit.T
    np.clip(cka, 0.0, 1.0, out=cka)

    return {
        "cosine": cosine,
        "cka": cka,
        "shuffled": shuffled,
        "norm": norm_vec,
    }


def subspace(v: np.ndarray) -> np.ndarray:
    """Compute pairwise mean squared principal cosine matrix for [layers, rank, width] row-orthonormal bases."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D array [layers, rank, width], got shape {arr.shape}"
        )

    layers, rank, _ = arr.shape
    if layers == 0 or rank == 0:
        return np.zeros((layers, layers), dtype=np.float64)

    flat = arr.reshape(layers * rank, -1)
    overlaps = (flat @ flat.T).reshape(layers, rank, layers, rank)
    mat = np.sum(overlaps * overlaps, axis=(1, 3)) / rank
    np.clip(mat, 0.0, 1.0, out=mat)
    return mat


def _average_ranks(a: np.ndarray) -> np.ndarray:
    """Return 1-based ranks of a 1D array using average ranks for ties."""
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_a[1:] != sorted_a[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    avg_ranks = 0.5 * (starts + ends + 1)
    counts = ends - starts
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation with average tie handling."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"Input lengths must match, got {x_arr.size} and {y_arr.size}")
    if x_arr.size < 2:
        return float("nan")
    if np.isnan(x_arr).any() or np.isnan(y_arr).any():
        return float("nan")

    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    if denom == 0.0:
        return float("nan")
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def bootstrap(
    delta: np.ndarray,
    counts: np.ndarray,
    seed: int = 2026,
    draws: int = 10000,
) -> tuple[float, float]:
    """Compute 95% paired bootstrap CI (low, high) for relative PPL change expm1(sum(delta)/sum(counts))."""
    delta_arr = np.asarray(delta, dtype=np.float64).ravel()
    counts_arr = np.asarray(counts, dtype=np.float64).ravel()
    if delta_arr.size != counts_arr.size:
        raise ValueError(
            f"Input lengths must match, got {delta_arr.size} and {counts_arr.size}"
        )
    n = delta_arr.size
    if n == 0:
        raise ValueError("Inputs must not be empty")
    if draws <= 0:
        raise ValueError(f"draws must be positive, got {draws}")
    if np.any(counts_arr < 0) or np.sum(counts_arr) <= 0:
        raise ValueError("counts must be non-negative with positive total")

    rng = np.random.default_rng(seed)
    rel_ppl = np.empty(draws, dtype=np.float64)
    # Bound memory per chunk for large datasets.
    chunk_size = max(1, min(draws, 4_000_000 // n))
    for start in range(0, draws, chunk_size):
        end = min(start + chunk_size, draws)
        c = end - start
        idx = rng.integers(0, n, size=(c, n))
        num = delta_arr[idx].sum(axis=1)
        den = counts_arr[idx].sum(axis=1)
        ratio = np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)
        rel_ppl[start:end] = np.expm1(ratio)

    low, high = np.percentile(rel_ppl, [2.5, 97.5])
    return float(low), float(high)
