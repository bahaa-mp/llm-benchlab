"""Plot measured short-prompt capacity and latency-target attainment by configuration."""

from collections import defaultdict
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


def build_capacity_figure(rows, assets):
    configs = {
        "A": ("4,096 batched tokens", "MTP off", "#046663"),
        "B": ("16,384 batched tokens", "MTP off", "#b94820"),
        "C": ("4,096 batched tokens", "MTP on", "#4e559c"),
    }
    windows = defaultdict(list)
    for row in rows:
        if (
            row["valid"]
            and row["placement"] == "external"
            and row["config"] in configs
            and (row["isl"], row["osl"]) == (1024, 256)
            and row["kind"] in {"screen", "repeat"}
        ):
            windows[row["config"], row["concurrency"]].append(row)

    ink = "#172f3b"
    muted = "#495d66"
    grid = "#dce4e5"
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": muted,
        "axes.edgecolor": "#b2c0c2",
        "xtick.color": muted,
        "ytick.color": muted,
        "svg.fonttype": "none",
        "svg.hashsalt": "qwen4-capacity-tradeoffs",
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(11.2, 6.7), facecolor="white")
        axes = fig.subplots(2, 3, sharex=True, sharey="row")
        fig.subplots_adjust(left=0.085, right=0.984, bottom=0.21, top=0.74,
                            hspace=0.37, wspace=0.13)
        fig.text(0.05, 0.945, "Throughput and latency targets as concurrency increases",
                 fontsize=20, weight="bold")
        fig.text(0.05, 0.896,
                 "Qwen4-35B-A3B-FP8 on one RTX PRO 6000  ·  1,024 input and 256 output tokens per request",
                 fontsize=11.6, color=muted)

        for column, (config, (budget, mtp, color)) in enumerate(configs.items()):
            top, bottom = axes[:, column]
            top.text(0, 1.28, f"{config}   {budget}", transform=top.transAxes,
                     color=color, weight="bold", fontsize=13.3)
            top.text(0, 1.11, mtp, transform=top.transAxes, color=muted)
            bottom.axhline(95, color=muted, ls=(0, (2.5, 2)), lw=1.15)

            loads = sorted(load for label, load in windows if label == config)
            series = []
            for load in loads:
                group = windows[config, load]
                repeats = [row for row in group if row["kind"] == "repeat"]
                chosen = repeats or group
                series.append((
                    median(row["output_tps"] for row in chosen),
                    100 * median(row["attainment"] for row in chosen),
                    bool(repeats),
                ))
            for index, ax in enumerate((top, bottom)):
                values = [point[index] for point in series]
                ax.plot(loads, values, color=color, lw=1.55, zorder=2)
                for load, value, point in zip(loads, values, series):
                    ax.plot(load, value, marker="o", ms=6.4, mec=color, mew=1.4,
                            mfc=color if point[2] else "white", zorder=3)
                ax.set_xscale("log", base=2)
                ax.set_xlim(0.78, 665)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color=grid, lw=0.8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(length=0, pad=4, labelsize=9.5)
            top.set_ylim(-90, 3500)
            top.set_yticks([0, 1000, 2000, 3000])
            top.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            bottom.set_ylim(-6, 108)
            bottom.set_yticks([0, 25, 50, 75, 100])
            bottom.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ticks = [1, 4, 16, 32, 64, 128, 256, 512]
            bottom.set_xticks(ticks, labels=[str(tick) for tick in ticks])

        axes[0, 0].set_ylabel("Output tokens/s")
        axes[1, 0].set_ylabel("Meeting both targets")
        fig.text(0.535, 0.132, "Requested concurrent streams", ha="center",
                 fontsize=11, weight="bold")
        handles = [
            Line2D([], [], marker="o", ls="none", color=ink, markersize=6,
                   label="Median of two repeat windows"),
            Line2D([], [], marker="o", ls="none", mec=ink, mfc="white", markersize=6,
                   label="Single screen"),
            Line2D([], [], ls=(0, (2.5, 2)), color=muted, lw=1.15,
                   label="95% of requests meet both targets"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.044),
                   ncol=3, frameon=False, handlelength=1.6, columnspacing=2, fontsize=10)
        fig.text(0.535, 0.016,
                 "Each request must reach its first token within 500 ms and average at most 30 ms per subsequent token.",
                 fontsize=10, color=muted, ha="center")
        for suffix in (".svg", ".png"):
            kwargs = {"metadata": {"Date": None}} if suffix == ".svg" else {"dpi": 180}
            fig.savefig(assets / f"capacity-tradeoffs{suffix}", **kwargs)
