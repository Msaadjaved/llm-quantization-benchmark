"""
Regenerates the two figures in figures/ from quantization_results.csv.

    python make_figures.py
"""

import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
COLORS = {"Phi-3-mini": "#257de0", "Qwen2-7B": "#f47230"}
MARKERS = {"Phi-3-mini": "o", "Qwen2-7B": "s"}  # shape backs up color
ORDER = ["fp16", "int8", "int4"]
LABELS = {"fp16": "FP16", "int8": "INT8", "int4": "INT4"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
})


def load():
    df = pd.read_csv("quantization_results.csv")
    df["short"] = df["model"].map({
        "microsoft/Phi-3-mini-4k-instruct": "Phi-3-mini",
        "Qwen/Qwen2-7B-Instruct": "Qwen2-7B",
    })
    df["precision"] = pd.Categorical(df["precision"], ORDER, ordered=True)
    return df.sort_values(["short", "precision"])


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def accuracy_figure(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=200, facecolor=SURFACE)
    for ax, col, title in zip(
        axes, ["gsm8k_accuracy", "humaneval_accuracy"],
        ["GSM8K accuracy (math reasoning)", "HumanEval pass@1 (code generation)"],
    ):
        style(ax)
        for name, g in df.groupby("short"):
            x = range(len(g))
            ax.plot(x, g[col], color=COLORS[name], linewidth=2,
                    marker=MARKERS[name], markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2)
            last = g[col].iloc[-1]
            # nudge labels apart vertically so tied end points stay readable
            dy = 7 if name == "Phi-3-mini" else -7
            ax.annotate(name, (2, last), xytext=(9, dy), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.set_xticks(range(3))
        ax.set_xticklabels([LABELS[p] for p in ORDER])
        ax.set_xlim(-0.2, 2.9)
        ax.set_ylim(0.5, 1.0)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    axes[0].set_ylabel("Accuracy")
    fig.text(0.01, 0.01,
             "n = 20 problems per cell: one problem = 5 percentage points. "
             "Treat differences of 5 points or less as noise.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("figures/accuracy_vs_precision.png", facecolor=SURFACE)
    plt.close(fig)


def tradeoff_figure(df):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for name, g in df.groupby("short"):
        ax.plot(g["peak_vram_gb"], g["tokens_per_sec"], color=COLORS[name],
                linewidth=1.5, alpha=0.6, zorder=1)
        ax.scatter(g["peak_vram_gb"], g["tokens_per_sec"], s=70,
                   color=COLORS[name], marker=MARKERS[name],
                   edgecolor=SURFACE, linewidth=2, zorder=2, label=name)
        for _, r in g.iterrows():
            ax.annotate(LABELS[r["precision"]], (r["peak_vram_gb"], r["tokens_per_sec"]),
                        xytext=(7, 6), textcoords="offset points",
                        fontsize=8.5, color=TEXT)
    ax.set_xlabel("Peak VRAM (GB)  -  lower is better")
    ax.set_ylabel("Throughput (tokens/s)  -  higher is better")
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 31)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Memory vs speed (T4 GPU, mean of 3 timed runs)", fontsize=10,
                 loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig("figures/throughput_vs_vram.png", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    data = load()
    accuracy_figure(data)
    tradeoff_figure(data)
    print("Wrote figures/accuracy_vs_precision.png and figures/throughput_vs_vram.png")
