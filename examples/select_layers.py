"""Minimal NumPy example. Inputs are synthetic. No checkpoint or GPU required."""

import numpy as np

from allocation import choose
from metrics import similarity
from overlap import diversify
from svcca import svcca


def main():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(12, 128, 32))
    x[5] = x[1] + 0.02 * rng.normal(size=x[1].shape)
    kl = rng.lognormal(size=x.shape[:2])
    kl[5] = kl[1]
    cos = similarity(x)["cosine"]
    cca, ranks = svcca(x)
    print("Retained ranks", ranks)
    # The policies below do not use weight and activation MSE.
    unused = np.zeros(len(x))
    for method, mat, tag in [
        ("B6", cos, "Sensitivity"),
        ("B9", cos, "Cosine"),
        ("B9", cca, "SVCCA"),
    ]:
        print(tag, choose(method, mat, kl.mean(1), unused, unused, k=6))
    print("Tail overlap", diversify(kl, k=6))


if __name__ == "__main__":
    main()
