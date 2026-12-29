"""Render the published charts from CSV, without running any GPU code."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median, mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter

COLORS = ["#66778d", "#aa5a15", "#4b55ac", "#007354"]
LABELS = {
    "adamw": "AdamW",
    "adamuon": "AdaMuon",
    "reference": "Reference",
    "triton": "Fast",
}
PROFILES = {
    "qwen35-4b": "Qwen3.5-4B",
    "qwen35-9b": "Qwen3.5-9B",
    "llama3-8b": "Llama 3 8B",
    "gemma4-e4b": "Gemma 4 E4B",
}
INK = "#172b40"
MUTED = "#496075"


def rows(root, name):
    with (root / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def frame(root, title, subtitle, height=5.1):
    env = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    gpu = env["gpu"].removeprefix("NVIDIA GeForce ")
    torch_version = env["torch"].split("+")[0]
    runtime = (
        f"{gpu}    ·    PyTorch {torch_version}    ·    Triton {env.get('triton', 'unavailable')}"
    )
    fig = plt.figure(figsize=(10.4, height), facecolor="#f7fafc")
    fig.text(0.045, 0.89, title, size=20, weight="bold", color=INK)
    fig.text(0.045, 0.815, subtitle, size=11.5, color=MUTED)
    fig.text(0.045, 0.047, "RIEMANNION FAST     /     0.1.0", size=9, weight="bold", color=MUTED)
    fig.text(0.957, 0.047, runtime, ha="right", size=9, color=MUTED)
    return fig


def axes(fig, box):
    ax = fig.add_axes(box, facecolor="none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    return ax


def save(fig, path):
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def step_chart(root):
    data = rows(root, "steps.csv")
    workers = next(r["svd_workers"] for r in data if r["method"] == "triton" and r["rank"] == "64")
    fig = frame(
        root,
        "Riemannion optimizer step",
        f"BF16 factors   /   Fast with Triton   /   SVD worker limit {workers}   /   Median step in ms",
        height=5.8,
    )
    times = {(r["profile"], r["rank"], r["method"]): float(r["median_ms"]) for r in data}
    for i, rank in enumerate(("16", "64")):
        ax = axes(fig, [0.20 + i * 0.41, 0.17, 0.345, 0.52])
        for method, color, shift in [("reference", COLORS[2], 0.16), ("triton", COLORS[3], -0.16)]:
            values = [times[p, rank, method] for p in PROFILES]
            bars = ax.barh(
                [3 - k + shift for k in range(4)],
                values,
                height=0.25,
                label=LABELS[method],
                color=color,
            )
            ax.bar_label(bars, labels=[f"{v:,.1f}" for v in values], padding=4, size=10, color=INK)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
        ax.set_yticks(
            range(3, -1, -1),
            list(PROFILES.values()) if not i else [""] * 4,
            weight="bold",
            color=INK,
            size=11,
        )
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="x", color="#dbe4ec")
        ax.set_title(f"Rank {rank}", loc="left", color=INK, weight="bold", pad=10)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1,
        labelcolor=INK,
        fontsize=10,
        borderaxespad=0,
    )
    save(fig, root / "step.png")


def convergence_chart(root):
    data = rows(root, "convergence.csv")
    fig = frame(
        root,
        "Held-out error on rank-8 regression",
        "Mean validation MSE across three seeds   /   Log scale   /   Lower is better",
    )
    ax = axes(fig, [0.115, 0.19, 0.60, 0.54])
    for method, color, style in zip(LABELS, COLORS, ["-", "-", "-", ":"]):
        subset = [r for r in data if r["method"] == method and r["seed"] != "0"]
        steps = sorted({int(r["step"]) for r in subset})
        values = [
            mean(float(r["validation_mse"]) for r in subset if int(r["step"]) == step)
            for step in steps
        ]
        ax.semilogy(
            steps,
            values,
            label=LABELS[method],
            color=color,
            ls=style,
            linewidth=2.6 if style != ":" else 3.2,
        )
    ax.grid(color="#dbe4ec")
    ax.set_xlabel("Optimizer steps", color=MUTED)
    ax.set_xlim(0, 80)
    ax.xaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80]))
    ax.legend(
        loc="center left", bbox_to_anchor=(1.03, 0.52), frameon=False, labelcolor=INK, fontsize=11
    )
    save(fig, root / "convergence.png")


def training_chart(root):
    data = rows(root, "train.csv")
    fig = frame(
        root,
        "Qwen3.5-4B training throughput",
        "Input tokens per second   /   Median and range across three seeds   /   Higher is faster",
        height=5.8,
    )
    ax = axes(fig, [0.285, 0.17, 0.61, 0.59])
    samples = [[float(r["input_tokens_s"]) for r in data if r["method"] == m] for m in LABELS]
    values = [median(row) for row in samples]
    ax.barh(range(len(LABELS) - 1, -1, -1), values, height=0.59, color=COLORS)
    for y, row in zip(range(len(LABELS) - 1, -1, -1), samples):
        for width, color in [(3.5, "white"), (1.8, INK)]:
            ax.hlines(y, min(row), max(row), colors=color, linewidth=width)
            ax.vlines([min(row), max(row)], y - 0.11, y + 0.11, colors=color, linewidth=width)
        ax.annotate(
            f"{median(row):.1f}",
            (max(row), y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            size=14,
        )
    ax.set_yticks(
        range(len(LABELS) - 1, -1, -1), list(LABELS.values()), weight="bold", size=14, color=INK
    )
    ax.set_xlim(0, max(map(max, samples)) * 1.19)
    ax.grid(axis="x", color="#dbe4ec")
    save(fig, root / "training.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    step_chart(directory)
    convergence_chart(directory)
    training_chart(directory)
