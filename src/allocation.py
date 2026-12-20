"""Node allocation / selection methods (B3-B9)."""

from __future__ import annotations

import numpy as np

VALID_METHODS = ("B3", "B4", "B5", "B6", "B7", "B8", "B9")


def _validate_1d(arr: object, name: str, n: int) -> np.ndarray:
    """Validate and convert a 1D metric array of length n."""
    out = np.asarray(arr, dtype=float)
    if out.ndim != 1 or out.shape[0] != n:
        raise ValueError(
            f"{name} must be a 1D array of length {n}, got shape {out.shape}"
        )
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _validate_inputs(
    method: str,
    sim: object,
    kl: object,
    weight: object,
    activation: object,
    k: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate all inputs for choose() and return float64 numpy arrays."""
    if not isinstance(method, str) or method not in VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {VALID_METHODS}")

    sim_arr = np.asarray(sim, dtype=float)
    if sim_arr.ndim != 2 or sim_arr.shape[0] != sim_arr.shape[1]:
        raise ValueError(f"sim must be a square 2D matrix, got shape {sim_arr.shape}")
    if not np.all(np.isfinite(sim_arr)):
        raise ValueError("sim must contain only finite values")
    if not np.allclose(sim_arr, sim_arr.T, atol=1e-8, rtol=1e-5):
        raise ValueError("sim must be symmetric")

    n = sim_arr.shape[0]
    kl_arr = _validate_1d(kl, "kl", n)
    weight_arr = _validate_1d(weight, "weight", n)
    activation_arr = _validate_1d(activation, "activation", n)

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {type(k).__name__}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, {n}], got {k}")

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
        raise ValueError(f"alpha must be a real number, got {type(alpha).__name__}")
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or alpha_f < 0.0 or alpha_f > 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    return sim_arr, kl_arr, weight_arr, activation_arr


def _max_offdiag_similarity(sim: np.ndarray) -> np.ndarray:
    """Return max off-diagonal similarity for each row of a square matrix."""
    m = sim.shape[0]
    if m == 0:
        return np.array([], dtype=float)
    if m == 1:
        return np.array([0.0], dtype=float)
    masked = np.where(np.eye(m, dtype=bool), -np.inf, sim)
    return masked.max(axis=1)


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Compute normalized [0, 1] percentile ranks using average ties."""
    m = len(values)
    if m == 0:
        return np.array([], dtype=float)
    if m == 1:
        return np.array([0.0], dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(m, dtype=float)
    i = 0
    while i < m:
        j = i + 1
        while j < m and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks / (m - 1)


def _topk_indices(scores: np.ndarray, k: int, descending: bool = False) -> list[int]:
    """Return top-k indices sorted by score, breaking ties by lowest index."""
    if k == 0:
        return []
    n = len(scores)
    key = -scores if descending else scores
    order = np.lexsort((np.arange(n), key))
    return [int(i) for i in order[:k]]


def choose(
    method: str,
    sim: object,
    kl: object,
    weight: object,
    activation: object,
    k: int,
    seed: int = 2026,
    alpha: float = 0.5,
) -> list[int]:
    """Select k unique node indices according to the specified allocation method.

    Args:
        method: One of "B3".."B9".
        sim: NxN symmetric cosine similarity matrix.
        kl: 1D array of length N with KL divergence values.
        weight: 1D array of length N with weight MSE values.
        activation: 1D array of length N with activation MSE values.
        k: Number of nodes to select (0 <= k <= N).
        seed: Random seed used by B3.
        alpha: Tradeoff weight in [0, 1] used by B8 and B9.

    Returns:
        List of k unique integer indices in [0, N - 1].
    """
    sim_arr, kl_arr, weight_arr, activation_arr = _validate_inputs(
        method, sim, kl, weight, activation, k, alpha
    )
    n = sim_arr.shape[0]
    k_int = int(k)

    if k_int == 0:
        return []

    if method == "B3":
        rng = np.random.default_rng(seed)
        chosen = rng.choice(n, size=k_int, replace=False)
        return [int(i) for i in chosen]

    if method == "B4":
        return _topk_indices(weight_arr, k_int, descending=False)

    if method == "B5":
        return _topk_indices(activation_arr, k_int, descending=False)

    if method == "B6":
        return _topk_indices(kl_arr, k_int, descending=False)

    if method == "B7":
        max_sim = _max_offdiag_similarity(sim_arr)
        return _topk_indices(max_sim, k_int, descending=True)

    alpha_f = float(alpha)

    if method == "B8":
        max_sim = _max_offdiag_similarity(sim_arr)
        score = alpha_f * _percentile_ranks(max_sim) - (
            1.0 - alpha_f
        ) * _percentile_ranks(kl_arr)
        return _topk_indices(score, k_int, descending=True)

    # method == "B9"
    remaining = np.arange(n, dtype=int)
    selected: list[int] = []
    for _ in range(k_int):
        if len(remaining) == 1:
            selected.append(int(remaining[0]))
            break
        sub_sim = sim_arr[np.ix_(remaining, remaining)]
        max_sim = _max_offdiag_similarity(sub_sim)
        p_sim = _percentile_ranks(max_sim)
        p_kl = _percentile_ranks(kl_arr[remaining])
        score = alpha_f * p_sim - (1.0 - alpha_f) * p_kl
        best_pos = int(np.lexsort((remaining, -score))[0])
        selected.append(int(remaining[best_pos]))
        remaining = np.delete(remaining, best_pos)
    return selected
