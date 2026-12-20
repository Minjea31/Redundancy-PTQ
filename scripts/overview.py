"""Render matched-budget and cross-sample evidence from published CSVs only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

names = {
    "gpt2": "GPT-2",
    "opt125m": "OPT-125M",
    "qwen2_5": "Qwen2.5-0.5B",
    "tinyllava": "TinyLLaVA",
    "smollm2": "SmolLM2",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#16293a",
        "axes.labelcolor": "#16293a",
        "ytick.color": "#233950",
        "xtick.color": "#233950",
        "svg.fonttype": "path",
    }
)


def render():
    d = pd.read_csv("tables/diagnostics.csv").pivot(
        index="model", columns="metric", values="rho"
    )
    d = d[["cosine", "cka", "svcca", "svd", "tail_overlap", "kl"]]
    f = pd.read_csv("tables/primary.csv").query('scope == "projection"')
    fig = plt.figure(figsize=(12.8, 7.6), facecolor="#f7f9fb")
    fig.text(
        0.045,
        0.89,
        "Does similarity predict safe INT3 assignments?",
        size=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.817,
        "Matched storage budget   /   50% of MLP output projections at 3 bits   /   remaining weights at 4 bits",
        color="#4a6073",
        size=12,
    )
    fig.text(0.045, 0.695, "A    Perplexity change vs. KL only", weight="bold", size=13)
    fig.text(
        0.52,
        0.695,
        "B    Layer score vs. sensitivity on separate inputs",
        weight="bold",
        size=13,
    )
    ax = fig.add_axes([0.14, 0.21, 0.32, 0.417], facecolor="none")
    bound = max(1, np.ceil(max(f.high.abs().max(), f.low.abs().max()) * 1.25))
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#8496a4", ls="--")
    for i, r in enumerate(f.itertuples()):
        color = "#087979" if r.delta_pct < 0 else "#b34d2c"
        ax.plot([r.low, r.high], [i, i], color=color, lw=3)
        ax.scatter(r.delta_pct, i, color=color, s=62)
        ax.text(
            r.delta_pct,
            i - 0.19,
            f"{r.delta_pct:+.2f}%",
            ha="center",
            va="bottom",
            weight="bold",
            color=color,
        )
    ax.set_ylim(len(f) - 0.5, -0.65)
    ax.set_yticks(range(len(f)), [names[m] for m in f.model])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xticks([-bound, 0, bound], [f"−{bound:g}%", "0", f"+{bound:g}%"])
    ax = fig.add_axes([0.635, 0.21, 0.334, 0.417])
    ax.imshow(
        d,
        aspect="auto",
        vmin=-1,
        vmax=1,
        cmap=LinearSegmentedColormap.from_list(
            "corr", ["#007272", "#eaf0f5", "#b2482a"]
        ),
    )
    ax.set_xticks(
        range(6), ["Cosine", "CKA", "SVCCA", "SVD", "Tail", "KL"], fontsize=10
    )
    ax.set_yticks(range(len(d)), [names[m] for m in d.index], fontsize=10)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:+.2f}",
            ha="center",
            va="center",
            fontsize=10,
            color="white" if abs(v) > 0.58 else "#132537",
        )
    fig.text(
        0.045, 0.09, "Lower is better. Bars show paired 95% intervals.", color="#4a6073"
    )
    fig.text(
        0.52,
        0.09,
        "Spearman ρ across layers. Tail measures shared high-KL inputs.",
        color="#4a6073",
        size=10,
    )
    for ext in ("svg", "pdf", "png"):
        fig.savefig("figures/overview." + ext, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    render()
