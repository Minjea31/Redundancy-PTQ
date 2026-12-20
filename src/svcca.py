"""Singular Vector Canonical Correlation Analysis (SVCCA) in NumPy."""

import numpy as np


def _validate_inputs(x, rank, energy):
    """Validate x, rank, and energy; return x as an ndarray."""
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError(f"rank must be a positive integer, got {rank!r}")

    if (
        isinstance(energy, bool)
        or not isinstance(energy, (int, float, np.integer, np.floating))
        or not np.isfinite(energy)
        or energy <= 0.0
        or energy > 1.0
    ):
        raise ValueError(f"energy must be a finite float in (0, 1], got {energy!r}")

    arr = np.asarray(x)
    if arr.ndim != 3:
        raise ValueError(
            f"x must be 3D [layers, examples, features], got shape {arr.shape}"
        )

    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(
        arr.dtype, np.complexfloating
    ):
        raise ValueError(f"x must have a real numeric dtype, got {arr.dtype}")

    layers, examples, features = arr.shape
    if layers < 1 or features < 1:
        raise ValueError(
            f"x must have positive layers and features, got shape {arr.shape}"
        )
    if examples < 4:
        raise ValueError(f"examples dimension must be >= 4, got {examples}")

    return arr


def _layer_left_singular_vectors(layer, max_rank, energy):
    """Extract orthonormal left singular vectors U (n x r) for one layer."""
    a = np.asarray(layer, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("x must contain only finite values")

    n, d = a.shape
    scale = float(np.einsum("ij,ij->", a, a))
    a = a - np.mean(a, axis=0, keepdims=True)

    # Compare centered energy to uncentered energy to detect constant layers scale-invariantly.
    total_energy = float(np.einsum("ij,ij->", a, a))
    if total_energy <= 1e-24 * scale:
        return np.empty((n, 0), dtype=np.float64)

    # Compute the smaller Gram matrix for CPU/memory efficiency.
    use_token_gram = n <= d
    gram = a @ a.T if use_token_gram else a.T @ a

    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals[::-1], 0.0)
    evecs = evecs[:, ::-1]

    if evals[0] <= 0.0:
        return np.empty((n, 0), dtype=np.float64)

    valid_count = int(np.sum(evals > 1e-24 * evals[0]))
    cap = min(max_rank, valid_count)
    if cap == 0:
        return np.empty((n, 0), dtype=np.float64)

    evals_sum = float(np.sum(evals))
    if evals_sum <= 0.0:
        return np.empty((n, 0), dtype=np.float64)

    cum_energy = np.cumsum(evals) / evals_sum
    r = min(int(np.searchsorted(cum_energy, energy, side="left")) + 1, cap)

    if use_token_gram:
        u = evecs[:, :r]
    else:
        v = evecs[:, :r]
        u = (a @ v) / np.sqrt(evals[:r])[None, :]
        u, _ = np.linalg.qr(u, mode="reduced")

    return u


def svcca(x, rank=16, energy=0.99):
    """Compute pairwise SVCCA similarity matrix and retained ranks across layers.

    Parameters
    ----------
    x : array_like
        Real finite activations of shape (layers, examples, features) with examples >= 4.
    rank : int, optional
        Maximum subspace rank per layer (also capped at floor((examples - 1) / 3)).
    energy : float, optional
        Cumulative variance/energy threshold in (0, 1] for subspace selection.

    Returns
    -------
    similarity : np.ndarray
        Symmetric (layers, layers) float64 matrix of mean singular values of U_i^T U_j.
    ranks : np.ndarray
        1D int64 array of length layers with the retained rank for each layer.
    """
    arr = _validate_inputs(x, rank, energy)
    layers, examples, _ = arr.shape
    max_rank = min(int(rank), (examples - 1) // 3)

    bases = []
    ranks = np.zeros(layers, dtype=np.int64)
    for i in range(layers):
        u = _layer_left_singular_vectors(arr[i], max_rank, float(energy))
        bases.append(u)
        ranks[i] = u.shape[1]

    similarity = np.zeros((layers, layers), dtype=np.float64)
    for i in range(layers):
        u_i = bases[i]
        if u_i.shape[1] == 0:
            continue
        similarity[i, i] = 1.0
        for j in range(i + 1, layers):
            u_j = bases[j]
            if u_j.shape[1] == 0:
                continue
            s = np.linalg.svd(u_i.T @ u_j, compute_uv=False)
            score = float(np.clip(np.mean(s), 0.0, 1.0))
            similarity[i, j] = score
            similarity[j, i] = score

    return similarity, ranks
