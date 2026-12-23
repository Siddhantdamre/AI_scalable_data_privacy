"""python paper/figures.py    Draws the paper's figures from docs/results (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R, OUT = ROOT / "docs" / "results", ROOT / "docs" / "media"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": .8, "axes.axisbelow": True,
                     "svg.fonttype": "path", "svg.hashsalt": "leakcheck"})
load = lambda f: json.loads((R / f).read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def bonus():
    push = {(e, v): p for e, v, p in load("push.json")}
    limit = {r["eps"]: r["limit"] for r in load("bonus.json") if r["steps"] == 255}
    fig, ax = plt.subplots(figsize=(5.4, 3))
    for eps, colour in zip((1, 2, 4, 8), ("#84b9f3", "#519ced", "#2370cd", "#0e3d7e")):
        v = sorted(m for e, m in push if e == eps)
        ax.plot(v, [m * push[eps, m] / push[eps, 1] for m in v], color=colour, lw=2, marker="o", ms=4)
        ax.plot([1, v[-1]], [limit[eps]] * 2, color=colour, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"ε = {eps}", (v[-1], limit[eps]), (8, 0), textcoords="offset points", va="center", color="#333")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 30, 100, 336], ["1", "2", "5", "10", "30", "100", "336"])
    ax.minorticks_off()
    ax.set_ylim(.9, 3.35)
    ax.set_xlabel("Blocks per patient (log scale)")
    ax.set_ylabel("Spreading bonus")
    save(fig, "bonus")


def accuracy():
    s = load("summary.json")
    look = dict(blocks=("Blocks (ours)", "#257de0", "o"), userwise=("Sample patients, use some rows", "#f47230", "s"),
                whole=("Sample patients, use all rows", "#00b894", "^"), cap=("Drop rows beyond k", "#f2a600", "D"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3))
    for ax, key, size, title in ((axes[0], "sepsis_auc", 2000, "Sepsis: 2,000 patients, 38 rows each"),
                                 (axes[1], "hospital_auc", 57214, "Hospital: 57,214 patients, 1.4 rows each")):
        rows = [r for r in s[key] if r["size"] == size]
        x = range(4)
        for m, (label, colour, mark) in look.items():
            y = [r["blocks"] if m == "blocks" else r[m]["auc"] for r in rows]
            ax.plot(x, y, color=colour, lw=2, marker=mark, ms=6, mec="white", mew=1, label=label, zorder=4 if m == "blocks" else 3)
        ax.axhline(rows[0]["plain"], color="#777", lw=1.2, ls=(0, (4, 3)), label="No privacy")
        ax.set_xticks(list(x), ["1", "2", "4", "8"])
        ax.set_xlabel("Promised ε for every patient")
        ax.set_title(title, fontsize=9.5, loc="left", color="#222")
    axes[0].set_ylabel("AUC on held-out patients, per row")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.17))
    fig.tight_layout()
    save(fig, "accuracy")


bonus()
accuracy()
