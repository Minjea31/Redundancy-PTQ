"""Separate calibration examples for estimating similarity and single-layer sensitivity."""

import csv
from pathlib import Path

import numpy as np

from metrics import similarity, spearman
from overlap import tail_overlap
from svcca import svcca


def analyze(path):
    with np.load(path) as stats:
        n = 1024 if "vision" in stats else 512
        order = np.random.default_rng(2026).permutation(stats["kl"].shape[1])
        train, test = order[:n], order[n:]
        if len(test) == 0:
            return
        x = stats["x"][:, train]
        sim = similarity(x)
        target = stats["kl"][:, test].mean(1)
        prior = stats["kl"][:, train].mean(1)
        yield dict(
            model=path.parents[2].name,
            metric="kl",
            fit=len(train),
            probe=len(test),
            layers=len(x),
            rho=spearman(prior, target),
        )
        cos = sim["cosine"]
        cc, ranks = svcca(x)
        mats = {
            "cosine": cos,
            "cka": sim["cka"],
            "svcca": cc,
            "svd": stats["svd"],
            "shuffled": sim["shuffled"],
            "tail_overlap": tail_overlap(stats["kl"][:, train]),
        }
        for name, mat in mats.items():
            s = mat.copy()
            np.fill_diagonal(s, -np.inf)
            yield dict(
                model=path.parents[2].name,
                metric=name,
                fit=len(train),
                probe=len(test),
                layers=len(x),
                rho=spearman(s.max(1), target),
            )


def main():
    rows = [
        row
        for f in sorted(Path("results").glob("*/full/projection/stats.npz"))
        for row in analyze(f)
    ]
    if rows:
        target = Path("tables/diagnostics.csv")
        with target.with_suffix(".tmp").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
