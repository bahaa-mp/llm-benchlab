"""Create the capacity report's social preview from the recorded baseline repeats."""

from statistics import median

from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def build_capacity_share_image(rows, assets):
    windows = [
        row for row in rows
        if row["valid"] and row["placement"] == "external" and row["kind"] == "repeat"
        and row["config"] == "A" and (row["isl"], row["osl"]) == (1024, 256)
    ]
    output_rates = []
    first_tokens = []
    for streams in (16, 32):
        repeats = [row for row in windows if row["concurrency"] == streams]
        output_rates.append(median(row["output_tps"] for row in repeats))
        first_tokens.append(median(row["ttft_p95"] for row in repeats) / 1000)
    gain = output_rates[1] / output_rates[0] - 1

    ink = "#162f38"
    muted = "#455f66"
    teal = "#006b64"
    rust = "#a54723"
    fig = Figure(figsize=(12, 6.27), dpi=100, facecolor="#f8faf8")

    def label(x, y, message, size, *, color=ink, weight="normal"):
        fig.text(x, y, message, fontfamily="DejaVu Sans", fontsize=size,
                 color=color, weight=weight, va="center")

    def rule(x1, y1, x2, y2):
        fig.add_artist(Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                              color="#becdc8", lw=1))

    label(0.049, 0.91, "LLM Benchmark Lab", 17, color=teal, weight="bold")
    label(0.049, 0.746, "16 → 32 concurrent streams", 41, weight="bold")
    label(0.051, 0.639, "Qwen4-35B-A3B-FP8 on one RTX PRO 6000 Blackwell Server Edition", 17)

    rule(0.051, 0.565, 0.947, 0.565)
    rule(0.479, 0.505, 0.479, 0.238)
    label(0.051, 0.471, "Aggregate output throughput", 16, color=muted)
    label(0.051, 0.354, f"{gain:+.0%}", 47, color=teal, weight="bold")
    label(0.052, 0.245, f"{output_rates[0]:,.0f} → {output_rates[1]:,.0f} tokens/s", 17)
    label(0.512, 0.471, "Time to first token (P95)", 16, color=muted)
    label(0.512, 0.354, f"{first_tokens[0]:.2f} → {first_tokens[1]:.2f} s",
          36, color=rust, weight="bold")
    label(0.513, 0.245, "Median of window P95s", 17)
    rule(0.051, 0.177, 0.947, 0.177)
    label(0.051, 0.103, "Scheduler A  ·  1,024 input / 256 output tokens  ·  Two repeats per load",
          15, color=muted)
    fig.savefig(assets / "capacity-share.png", dpi=100)
