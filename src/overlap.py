"""Estimate whether layer interventions disproportionately affect the same inputs."""

import numpy as np

from allocation import _percentile_ranks


def tail_overlap(kl, fraction=0.1):
    """Tie-aware upper-tail intersection divided by tail size; constant rows carry no signal."""
    x = np.asarray(kl, dtype=float)
    if (
        x.ndim != 2
        or min(x.shape) < 2
        or not np.isfinite(x).all()
        or not 0 < fraction < 1
    ):
        raise ValueError("Expected finite layer x sample KLs and fraction in (0,1)")
    count = max(1, int(np.ceil(x.shape[1] * fraction)))
    cut = np.partition(x, -count, axis=1)[:, -count, None]
    above = x > cut
    tied = x == cut
    weights = above + tied * (
        (count - above.sum(1, keepdims=True)) / tied.sum(1, keepdims=True)
    )
    weights[np.ptp(x, axis=1) == 0] = 0
    return weights @ weights.T / count


def diversify(kl, k, penalty=0.25):
    """Start with the safest projection, penalize overlap with already downgraded ones."""
    x = np.asarray(kl, dtype=float)
    overlap = tail_overlap(x)
    if not 0 <= k <= len(x) or not 0 <= penalty <= 1:
        raise ValueError("Invalid budget or penalty")
    base = _percentile_ranks(x.mean(1))
    order = []
    for _ in range(k):
        cost = base.copy()
        if order:
            cost += penalty * overlap[:, order].max(1)
        cost[order] = np.inf
        order.append(int(cost.argmin()))
    return order
