"""Offline roofline from separately profiled hardware counters in consistent units."""

import csv
import html
import json
import math
import os
from pathlib import Path

from .core import write
from .report import document, table


def calculate(rows, tflops, gb_s):
    if any(not math.isfinite(a) or a <= 0 for a in (tflops, gb_s)):
        raise ValueError("Invalid hardware limits")
    results = []
    for r in rows:
        flops, dram, ns = (float(r[k]) for k in ("flops", "dram_bytes", "duration_ns"))
        if not all(math.isfinite(a) and a > 0 for a in (flops, dram, ns)):
            raise ValueError("Counters must be positive and finite")
        intensity = flops / dram
        rate = flops / ns / 1000
        roof = min(tflops, intensity * gb_s / 1000)
        results.append(
            {
                "stage": r["stage"],
                "kernel": r["kernel"],
                "intensity": intensity,
                "tflops": rate,
                "roof": roof,
                "efficiency_pct": rate / roof * 100,
                "limit": "DRAM" if roof < tflops else "compute",
            }
        )
    if not results:
        raise ValueError("Counters file is empty")
    return results


def roofline(folder, args):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    c = json.loads((folder / "manifest.json").read_text())
    if c.get("simulated"):
        raise ValueError("Hardware counter imports require a hardware run")
    with Path(args.counters).open() as f:
        results = calculate(csv.DictReader(f), args.peak_tflops, args.peak_gbs)
    out = folder / "roofline"
    out.mkdir(exist_ok=True)
    name = (
        f"{c['hardware']['gpu']} · {c['model']['id']} @ {c['model']['revision'][:10]}"
    )
    caption = f"{args.precision} · {args.peak_tflops:g} TFLOP/s · {args.peak_gbs:g} GB/s · {c['rid']} · {args.conditions}"
    fig, ax = plt.subplots(figsize=(12, 7))
    p = go.Figure()
    cross = args.peak_tflops * 1000 / args.peak_gbs
    left = min([cross] + [r["intensity"] for r in results]) * 0.4
    xs = [left, cross, max([cross] + [r["intensity"] for r in results]) * 2]
    ys = [min(x * args.peak_gbs / 1000, args.peak_tflops) for x in xs]
    ax.loglog(xs, ys, color="#112c3a")
    p.add_scatter(x=xs, y=ys, mode="lines", name="Theoretical ceiling")
    for stage in sorted({r["stage"] for r in results}):
        rows = [r for r in results if r["stage"] == stage]
        x = [r["intensity"] for r in rows]
        y = [r["tflops"] for r in rows]
        ax.scatter(x, y, label=stage)
        p.add_scatter(
            x=x, y=y, text=[r["kernel"] for r in rows], mode="markers", name=stage
        )
    ax.set(
        xlabel="Arithmetic intensity (FLOP / DRAM byte)",
        ylabel="Measured TFLOP/s",
        title=name + "\n" + caption,
    )
    ax.legend()
    p.update_xaxes(type="log", title="FLOP / DRAM byte")
    p.update_yaxes(type="log", title="TFLOP/s")
    for ext in ("svg", "png"):
        fig.savefig(out / ("roofline." + ext), bbox_inches="tight", dpi=180)
    plt.close(fig)
    write(out / "points.json", {"peaks": caption, "results": results})
    return document(
        out,
        "Hardware roofline",
        "<h1>Hardware roofline</h1>"
        + html.escape(name + " · " + caption)
        + p.to_html(include_plotlyjs=False, full_html=False)
        + table(results[0].keys(), [r.values() for r in results]),
    )
