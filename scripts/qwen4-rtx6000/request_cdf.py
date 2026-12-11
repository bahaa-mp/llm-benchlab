import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from sys import argv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.lines import Line2D

out = Path(argv[1])
with (out / "request-latencies.csv").open() as source:
    rows = [
        (
            int(r["window_id"]),
            int(r["max_num_batched_tokens"]),
            float(r["ttft_ms"]),
            float(r["tpot_ms_per_output_token"]),
        )
        for r in csv.DictReader(source)
    ]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "none",
        "svg.hashsalt": "qwen4-rtx6000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a6b6bf",
        "axes.labelcolor": "#2c4553",
        "axes.titlecolor": "#132d3b",
        "xtick.color": "#3e5562",
        "ytick.color": "#3e5562",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)
ink = "#132d3b"
muted = "#3e5562"
teal = "#046663"
orange = "#bf481f"
target = "#526778"
fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.45), layout=None)
fig.subplots_adjust(left=0.086, right=0.975, wspace=0.18, bottom=0.295, top=0.704)
fig.text(
    0.053,
    0.91,
    "Where the 32-stream requests crossed the latency targets",
    fontsize=21,
    weight="bold",
    color=ink,
)
fig.text(
    0.054,
    0.851,
    "Cumulative share of completed requests at or below each latency. Each line includes 512 requests.",
    fontsize=12,
    color=muted,
)
specs = [(4096, teal, "-"), (16384, orange, "--")]
legend_handles = [
    Line2D(
        [0], [0], color=color, linestyle=style, lw=2.6, label=f"{cap:,} batched tokens"
    )
    for cap, color, style in specs
]
fig.legend(
    handles=legend_handles,
    loc="center left",
    bbox_to_anchor=(0.046, 0.795),
    ncol=2,
    frameon=False,
    fontsize=11,
    labelcolor=ink,
    handlelength=2.1,
    columnspacing=2.2,
)

for index, (col, threshold, axis_title, axis_label, bounds, ticks) in enumerate(
    [
        (
            2,
            500,
            "Time to first token",
            "First-token latency (ms)",
            (0, 1200),
            [0, 250, 500, 750, 1000, 1200],
        ),
        (
            3,
            30,
            "Time per output token",
            "Mean time per subsequent token (ms/token)",
            (20, 31.5),
            [20, 22, 24, 26, 28, 30],
        ),
    ]
):
    ax = axes[index]
    ax.set_title(axis_title, loc="left", pad=11, fontsize=14, weight="bold")
    ax.set(xlim=bounds, ylim=(-4, 105), xlabel=axis_label)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    if index == 0:
        ax.set_ylabel("Completed requests (%)")
    ax.grid(axis="y", color="#e1e8ea", lw=0.8)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.axvline(
        threshold, color=target, linestyle=(0, (1.4, 2.2)), linewidth=1.5, zorder=1
    )
    for cap, color, style in specs:
        values = np.sort([row[col] for row in rows if row[1] == cap])
        ys = np.arange(1, len(values) + 1) * 100 / len(values)
        ax.step(
            np.r_[bounds[0], values, bounds[1]],
            np.r_[0, ys, 100],
            where="post",
            color=color,
            ls=style,
            lw=2,
            zorder=2,
        )
        attained = np.count_nonzero(values <= threshold)
        pct = attained * 100 / len(values)
        if index == 0:
            ax.scatter(
                threshold,
                pct,
                facecolor=color,
                s=43,
                edgecolor="white",
                lw=1.1,
                zorder=4,
            )
            ax.annotate(
                f"{attained:,} / {len(values):,}",
                (threshold, pct),
                xytext=(9, 6 if cap == 4096 else 8),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                color=color,
                zorder=5,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.95},
            )
    if index == 0:
        ax.text(
            threshold + 16,
            50,
            "500 ms target",
            va="center",
            rotation=90,
            color=target,
            fontsize=10,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
    else:
        ax.scatter(
            threshold, 100, facecolor=ink, edgecolor="white", lw=1.1, s=43, zorder=4
        )
        ax.annotate(
            "512 / 512 in each config",
            (threshold, 100),
            xytext=(-3, -12),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=ink,
        )
        ax.text(
            threshold - 0.16,
            48,
            "30 ms/token target",
            ha="right",
            color=target,
            fontsize=10,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )

fig.text(
    0.053,
    0.169,
    "1 × RTX PRO 6000 Blackwell Server Edition  ·  Qwen4-35B-A3B-FP8 @ 96ea0a8503  ·  NVFP4 KV cache",
    fontsize=10.2,
    color=muted,
)
fig.text(
    0.053,
    0.125,
    "vLLM 0.1.dev26393+gf247de72b  ·  NVIDIA AIPerf 0.14.0  ·  external load generator  ·  chunked prefill on  ·  MTP off",
    fontsize=10.2,
    color=muted,
)
fig.text(
    0.053,
    0.081,
    "1,024 input / 256 output tokens per request  ·  two 50 s repeats per setting  ·  source windows 8000–8003",
    fontsize=10.2,
    color=muted,
)
fig.savefig(out / "request-latency-cdf.svg", metadata={"Date": None})
fig.savefig(out / "request-latency-cdf.png", dpi=195)
