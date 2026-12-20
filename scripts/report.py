"""Render only finished measurements. Pilot output never enters full tables."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, stem):
    for ext in ["pdf", "svg"]:
        fig.savefig(f"figures/{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def tex(df, name):
    df.to_csv("tables/" + name + ".csv", index=False)

    def fmt(v):
        if isinstance(v, list):
            return str(v)
        if pd.isna(v):
            return "--"
        if isinstance(v, float):
            return f"{v:.5g}"
        return str(v).replace("%", r"\%").replace("_", r"\_")

    with open("tables/" + name + ".tex", "w") as f:
        print(r"\begin{tabular}{" + "l" * len(df.columns) + "}", file=f)
        for r in [df.columns, *df.itertuples(index=False, name=None)]:
            print(" & ".join(map(fmt, r)) + r" \\", file=f)
        print(r"\end{tabular}", file=f)


def read(f):
    return json.loads(f.read_text())


allrows = []
primary = []
pairs = []
perf = []
corr = []
task = []
for path in sorted(Path("results").glob("*/full/*")):
    if not path.is_dir() or not (path / "selection.json").exists():
        continue
    name, scope = path.parents[1].name, path.name
    tag = name + "_" + scope
    d = read(path / "selection.json")["statistics"]["2026"]
    z = np.load(path / "stats.npz")
    if scope == "projection":
        keys = ["cosine", "cka", "shuffled", "weight_cos", "svd", "error_cos"]
        fig, axs = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
        for ax, k in zip(axs.flat, keys):
            mat = np.array(d[k] if k in d else z[k])
            np.fill_diagonal(mat, np.nan)
            im = ax.imshow(mat, cmap="viridis")
            ax.set_title(k.replace("_", " "))
            ax.set_xlabel("Decoder layer")
            fig.colorbar(im, ax=ax, shrink=0.75)
        fig.suptitle(name + " · calibration (off-diagonal)")
        save(fig, tag + "_heatmaps")
        r = np.asarray(d["cosine"])
        mx = (r - 3 * np.eye(len(r))).max(1)
        cov = np.stack(
            [np.ones(len(r)), np.arange(len(r)), rankdata(d["norm"])], axis=1
        )

        def residual(x):
            return rankdata(x) - cov @ np.linalg.lstsq(cov, rankdata(x), rcond=None)[0]

        corr.append(
            dict(
                model=name,
                rho=d["rho"],
                partial_rho=np.corrcoef(residual(mx), residual(d["kl"]))[0, 1],
            )
        )
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        sc = ax.scatter(mx, d["kl"], c=range(len(r)), cmap="viridis")
        ax.set(
            xlabel="Maximum cross-layer cosine", ylabel="Single-layer KL", title=name
        )
        fig.colorbar(sc, ax=ax, label="Layer")
        save(fig, tag + "_correlation")
    for f in path.glob("*_profile.json"):
        for mode, row in read(f).items():
            perf.append(
                dict(
                    model=name,
                    method=f.stem[:-8],
                    mode=mode,
                    ms=row["median_ms"],
                    peak_MiB=row["peak_bytes"] / 2**20,
                    prompts_s=row["prompts_per_second"],
                )
            )
    for typ in ["pope", "scienceqa"]:
        for f in path.glob(typ + "_*.json"):
            vals = read(f)
            for category, x in vals.items() if typ == "pope" else [("image", vals)]:
                task.append(
                    dict(
                        model=name,
                        task=typ,
                        category=category,
                        method=f.stem[len(typ) + 1 :],
                        **x,
                    )
                )
    if not (path / "scores.json").exists():
        continue
    scores = read(path / "scores.json")
    for split, rows in scores.items():
        for method, x in rows.items():
            allrows.append(
                dict(model=name, scope=scope, split=split, method=method, **x)
            )
        if (
            split == ("held" if name == "tinyllava" else "test")
            and "B9_50_2026" in rows
        ):
            a, b = rows["B9_50_2026"], rows["B6_50_2026"]
            assert a["payload"] == b["payload"]
            primary.append(
                dict(
                    model=name,
                    scope=scope,
                    split=split,
                    tokens=a["tokens"],
                    B0=rows["B0"]["ppl"],
                    B1=rows["B1"]["ppl"],
                    B6=b["ppl"],
                    B9=a["ppl"],
                    delta_pct=100 * a["relative_change"],
                    low=100 * a["ci"][0],
                    high=100 * a["ci"][1],
                )
            )
        if split != "held":
            continue
        for dist in ["adjacent", "far"]:
            for kind in ["low", "high"]:
                keys = [
                    "pair_" + dist + "_" + kind + "_" + s for s in ["a", "b", "both"]
                ]
                if all(k in rows for k in keys):
                    a, b, c = [rows[k]["nll"] for k in keys]
                    pairs.append(
                        dict(
                            model=name,
                            scope=scope,
                            distance=dist,
                            similarity=kind,
                            interaction_nll=c - a - b + rows["B1"]["nll"],
                        )
                    )
        if scope != "projection":
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        pts = []
        for method in ("B3", "B4", "B5", "B6", "B7", "B8", "B9"):
            vals = sorted(
                (row["bits"], row["ppl"])
                for k, row in rows.items()
                if k.startswith(method + "_") and k.endswith("_2026")
            )
            if vals:
                pts.extend(vals)
                ax.plot(*zip(*vals), marker="o", label=method)
        if pts:
            front = []
            for pt in sorted(pts):
                if not front or pt[1] < front[-1][1]:
                    front.append(pt)
            ax.plot(*zip(*front), "k--", label="Pareto")
            ax.legend(ncol=2, fontsize=7)
        ax.set(
            xlabel="Payload bits per parameter", ylabel="Held-out perplexity", title=tag
        )
        save(fig, tag + "_frontier")
for items, label in [
    (primary, "primary"),
    (allrows, "scores"),
    (perf, "runtime"),
    (corr, "correlations"),
    (pairs, "interactions"),
    (task, "downstream"),
]:
    if items:
        tex(pd.DataFrame(items), label)
if allrows:
    df = pd.DataFrame(allrows)
    seed = df[df.method.str.match(r"^B[3-9]_\d+_\d+$")].copy()
    seed["arm"] = seed.method.str.rsplit("_", n=1).str[0]
    tex(
        seed.groupby(["model", "scope", "split", "arm"])
        .ppl.agg(["count", "mean", "std"])
        .reset_index(),
        "seeds",
    )
lines = [
    "# Matched-budget comparison",
    "",
    "At seed 2026, B9 adds dynamic cosine ranking to KL sensitivity (B6). The primary scope is projection. Full MLP and attention are extensions. The protected GPT-2 run is a post hoc control. Positive values indicate worse perplexity. Intervals are paired resamples of fixed token blocks or images.",
    "",
]
for row in primary:
    lines.append(
        "- {model} ({scope}, {split}, {tokens} targets) had PPL {B6:.3f} with B6 and {B9:.3f} with B9. Relative change was {delta_pct:+.2f}% (95% CI {low:+.2f}% to {high:+.2f}%).".format(
            **row
        )
    )
Path("paper/results.md").write_text("\n".join(lines) + "\n")

# Refresh the figure only when calibration coverage changes.
if primary:
    from diagnostics import main as diagnose
    from overview import render

    stats = list(Path("results").glob("*/full/projection/stats.npz"))
    report = Path("tables/diagnostics.csv")
    if stats and (
        not report.exists()
        or any(p.stat().st_mtime > report.stat().st_mtime for p in stats)
    ):
        diagnose()
    if report.exists():
        render()
