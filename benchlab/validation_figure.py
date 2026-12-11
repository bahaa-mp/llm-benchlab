"""Matched-repeat publication figure built from the raw measured windows."""

import html
import statistics as st


def matched_figure(out, rows, profile, footer, demo):
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    groups = {}
    for r in rows:
        if (
            r["valid"]
            and r["kind"] == "repeat"
            and r["placement"] == "external"
            and r["config"] in ("A", "B")
            and (r["isl"], r["osl"]) == tuple(profile)
        ):
            groups.setdefault((r["config"], r["concurrency"]), []).append(r)
    loads = sorted(n for l, n in groups if l == "A" and ("B", n) in groups)
    if len(loads) < 2:
        return ""
    title = "Throughput and latency-target attainment"
    color = {"A": "#046663", "B": "#da5529"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.1))
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.235, top=0.76, wspace=0.28)
    interactive = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Aggregate output rate", "Requests meeting both targets"),
    )
    counts = []
    for label in ("A", "B"):
        for n in loads:
            counts.append(len(groups[label, n]))
        for idx, (key, scale, unit) in enumerate(
            [
                ("output_tps", 1, "Output tokens / s"),
                ("attainment", 100, "Requests meeting both targets (%)"),
            ]
        ):
            ax = axes[idx]
            vals = [[r[key] * scale for r in groups[label, n]] for n in loads]
            med = [st.median(v) for v in vals]
            lower = [m - min(v) for m, v in zip(med, vals, strict=True)]
            upper = [max(v) - m for m, v in zip(med, vals, strict=True)]
            ax.errorbar(
                loads,
                med,
                yerr=[lower, upper],
                color=color[label],
                marker="o" if label == "A" else "s",
                linestyle="-" if label == "A" else "--",
                linewidth=2.2,
                capsize=3,
                label=label,
            )
            interactive.add_trace(
                go.Scatter(
                    x=loads,
                    y=med,
                    name=label,
                    legendgroup=label,
                    showlegend=idx == 0,
                    mode="lines+markers",
                    marker_symbol="circle" if label == "A" else "square",
                    line={
                        "color": color[label],
                        "dash": "solid" if label == "A" else "dash",
                    },
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": upper,
                        "arrayminus": lower,
                    },
                ),
                row=1,
                col=idx + 1,
            )
            ax.set_xscale("log", base=2)
            ax.set_xticks(loads, [str(n) for n in loads])
            ax.minorticks_off()
            ax.set_xlabel("Requested concurrent streams")
            ax.set_ylabel(unit)
            ax.grid(axis="y", color="#dde6e8")
            ax.spines[["top", "right"]].set_visible(False)
            interactive.update_xaxes(
                type="log",
                tickvals=loads,
                title_text="Requested concurrent streams",
                row=1,
                col=idx + 1,
            )
            interactive.update_yaxes(title_text=unit, row=1, col=idx + 1)
    axes[1].set_ylim(-4, 105)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(title="Scheduler", frameon=False)
    fig.text(
        0.055,
        0.94,
        "SIMULATED" if demo else "LLM BENCHMARK LAB   /   MATCHED VALIDATION",
        color=color["A"],
        weight="bold",
    )
    fig.text(0.055, 0.855, title, fontsize=21, weight="bold", color="#112c3a")
    repeats = (
        str(min(counts))
        if min(counts) == max(counts)
        else f"{min(counts)}–{max(counts)}"
    )
    method = f"{profile[0]:,} in / {profile[1]:,} out · external client · {repeats} repeat windows per point · bars show observed range"
    fig.text(
        0.055,
        0.035,
        footer + "\n" + method,
        fontsize=8.6,
        color="#405c68",
        linespacing=1.45,
    )
    stem = "12-matched-validation"
    for ext in ("svg", "png"):
        fig.savefig(out / (stem + "." + ext), dpi=180)
    plt.close(fig)
    interactive.update_layout(
        template="plotly_white", height=410, margin={"l": 55, "r": 35, "t": 58, "b": 60}
    )
    return (
        f'<article><header><h3>{title}</h3><div><a href="{stem}.svg">SVG</a> · <a href="{stem}.png">PNG</a></div></header>'
        + interactive.to_html(
            full_html=False,
            include_plotlyjs=False,
            config={"displaylogo": False, "responsive": True},
        )
        + "<small>"
        + html.escape(footer + "\n" + method).replace("\n", "<br>")
        + "</small></article>"
    )
