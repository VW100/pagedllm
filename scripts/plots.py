"""Draws the README figures from results/*.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names

FONTS = get_font_names()
INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in FONTS], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 1, "axes.axisbelow": True, "ytick.major.size": 0, "savefig.dpi": 200,
                     "figure.facecolor": "white", "legend.frameon": False})
LINE = dict(linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
results = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((results / f"{name}.json").read_text())


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=10)


def throughput():
    data = read("throughput")
    rows = sorted(data["rows"], key=lambda r: r["tokens_per_second"])
    names = {"engine": "This engine", "engine without graphs": "Without CUDA graphs",
             "engine without graphs or kernel": "Without CUDA graphs or kernel",
             "Hugging Face, static batches": "Hugging Face, fixed batches"}
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1))
    colors = [MUTED if r["name"].startswith("Hugging") else BLUE for r in rows]
    speeds = [r["tokens_per_second"] for r in rows]
    ax.barh(range(len(rows)), speeds, height=0.6, color=colors)
    ax.set_yticks(range(len(rows)), [f"{names[r['name']]}, {r['max_batch']} at once" for r in rows], color=INK)
    for i, v in enumerate(speeds):
        ax.text(v + max(speeds) * 0.01, i, f"{v:,.0f}", va="center")
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    model = data["model"].split("/")[-1]
    title(ax, "Output tokens per second", f"{data['requests']} requests, {model}, one {data['device']}")
    fig.savefig(results / "throughput.png", bbox_inches="tight")


def kernel():
    data = read("kernel")
    batches = sorted({r["batch"] for r in data["rows"]})
    fig, axes = plt.subplots(1, len(batches), figsize=(11, 3.3), gridspec_kw={"wspace": 0.25})
    for ax, batch in zip(axes, batches):
        rows = [r for r in data["rows"] if r["batch"] == batch]
        x = range(len(rows))
        ax.plot(x, [r["copy_ms"] for r in rows], color=ORANGE, label="Copy, then PyTorch", **LINE)
        ax.plot(x, [r["cuda_ms"] for r in rows], color=BLUE, label="CUDA kernel", **LINE)
        ax.set_xticks(x, [str(r["length"]) for r in rows])
        ax.set(xlabel="Cached tokens per sequence", ylim=(0, None))
        title(ax, f"{batch} sequence{'s' * (batch > 1)}", "Milliseconds per layer")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    fig.savefig(results / "kernel.png", bbox_inches="tight")


def speculative():
    data = read("speculative")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (heat, name) in zip(axes, ((0.0, "Greedy"), (1.0, "Sampling at temperature 1"))):
        for task, color in (("code", BLUE), ("maths", ORANGE), ("writing", AQUA)):
            rows = [r for r in data["rows"] if r["task"] == task and r["temperature"] == heat]
            ax.plot([r["guesses"] for r in rows], [r["speedup"] for r in rows], color=color,
                    label=task.capitalize(), **LINE)
        ax.axhline(1, color=MUTED, linewidth=1.5, dashes=(6, 4))
        ax.set(xlabel="Tokens guessed per round", ylim=(0, None))
        ax.set_xticks([1, 2, 3, 4, 6, 8])
        title(ax, name, "Speed compared with ordinary decoding (dashed)")
    axes[0].legend(loc="lower left", ncols=3)
    fig.savefig(results / "speculative.png", bbox_inches="tight")


if __name__ == "__main__":
    throughput()
    kernel()
    speculative()
