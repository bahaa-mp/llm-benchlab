"""Offline reporting. Measured and simulated runs must never be mixed."""

import csv
import html
import json
import math
import os
import shutil
import statistics as st
from collections import defaultdict
from pathlib import Path

from .core import knee, write
from .metrics import audit_aiperf
from .telemetry import join_gpu
from .validation_figure import matched_figure

COLORS = [
    "#046663",
    "#da5529",
    "#4555aa",
    "#a12b66",
    "#74830d",
    "#40749d",
    "#8266a4",
    "#98681d",
    "#26512c",
]
INK = "#112c3a"


def valid(rows):
    return [r for r in rows if r["valid"] and r["n"] and r["placement"] == "external"]


def median_rows(rows):
    groups = defaultdict(list)
    for r in valid(rows):
        groups[
            (r["config"], r["isl"], r["osl"], r.get("category"), r["concurrency"])
        ].append(r)
    result = []
    for g in groups.values():
        v = dict(g[0])
        for k, val in v.items():
            if type(val) in (int, float) and all(r.get(k) is not None for r in g):
                v[k] = st.median(r[k] for r in g)
        v["repeats"] = len(g)
        v["n_total"] = sum(r["n"] for r in g)
        result.append(v)
    return result


def recommendations(rows):
    a = median_rows(rows)
    out = []
    for i, o in sorted(
        {(r["isl"], r["osl"]) for r in a if r["isl"] and r["kind"] != "probe"}
    ):
        group = [r for r in a if (r["isl"], r["osl"]) == (i, o)]
        for name, key in [
            ("Lowest P95 TTFT", lambda r: r["ttft_p95"]),
            ("Highest throughput", lambda r: -r["output_tps"]),
            ("Lowest cost", lambda r: r["usd_m_output"]),
            ("Highest goodput", lambda r: -r["goodput"]),
        ]:
            best = min(group, key=key)
            if name == "Highest goodput" and best["goodput"] == 0:
                continue
            out.append({"profile": f"{i} / {o}", "objective": name, **best})
        slo_points = [
            v
            for v in group
            if v.get("attainment", 0) >= 0.95
            and v["n_total"] >= 20
            and v.get("observed_concurrency", 0) >= 0.9 * v["concurrency"]
        ]
        if slo_points:
            out.append(
                {
                    "profile": f"{i} / {o}",
                    "objective": "Highest load with ≥95% measured joint SLO attainment",
                    **max(slo_points, key=lambda r: (r["concurrency"], r["goodput"])),
                }
            )
        knees = []
        for cfg in {r["config"] for r in group}:
            g = [r for r in group if r["config"] == cfg]
            k = knee([(r["concurrency"], r["output_tps"]) for r in g])
            if k:
                knees.append(next(r for r in g if r["concurrency"] == k))
        if knees:
            out.append(
                {
                    "profile": f"{i} / {o}",
                    "objective": "Balanced at knee",
                    **max(knees, key=lambda r: r["goodput"]),
                }
            )
    return out


def load_run(folder):
    c = json.loads((folder / "manifest.json").read_text())
    sources = list(folder.glob("artifacts/*/points/*/summary.json"))
    rows = {
        r["seq"]: r
        for r in (
            json.loads((folder / "points.json").read_text())
            if (folder / "points.json").exists()
            else []
        )
    }
    for src in sources:
        r = json.loads(src.read_text())
        rows[r["seq"]] = r
    samples = [
        x
        for f in sorted(folder.glob("artifacts/server/telemetry/*.json"))
        for x in json.loads(f.read_text())
    ]
    env = folder / "artifacts/server/environment.json"
    if env.exists():
        c["version"] = json.loads(env.read_text())["vllm"]
    for r in rows.values():
        if not c.get("simulated"):
            if c.get("engine") == "aiperf":
                role = "server" if r["placement"] == "local" else "client"
                log = (
                    folder
                    / "artifacts"
                    / role
                    / "points"
                    / f"{r['seq']:04d}"
                    / "client.log"
                )
                if log.exists() and not r.get("phase_audited"):
                    audit_aiperf(r, log.read_text(errors="replace"))
            observed = r.get("observed_concurrency")
            if observed is not None and observed < 0.9 * r.get("concurrency", 0):
                r["flags"].append(
                    "mean in-flight requests below 90% of requested concurrency"
                )
            join_gpu(r, samples)
    return c, sorted(rows.values(), key=lambda r: r["seq"])


def mtp_pairs(rows, best):
    by = {
        (r["category"], r["concurrency"], r["config"]): r
        for r in median_rows(rows)
        if r["category"]
    }
    result = []
    for (cat, n, label), on in sorted(by.items()):
        off = by.get((cat, n, best))
        if label != "C" or not off:
            continue

        def pair(key, a=off, b=on):
            if a.get(key) is None or b.get(key) is None:
                return "—"
            return f"{a[key]:,.2f} / {b[key]:,.2f}"

        rate = on.get("acceptance")
        result.append(
            [
                cat,
                n,
                best,
                f"{off['n_total']} / {on['n_total']}",
                pair("inp_mean"),
                pair("out_mean"),
                on["out_mean"] - off["out_mean"],
                pair("ttft_p50"),
                pair("tpot_p50"),
                pair("output_tps"),
                on["output_tps"] / off["output_tps"],
                100 * rate if rate is not None else None,
                on.get("accepted_per_step"),
            ]
        )
    return result


def datasets(rows, standard):
    r = median_rows(rows)
    std = sorted(
        [v for v in r if (v["isl"], v["osl"]) == tuple(standard)],
        key=lambda a: a["concurrency"],
    )

    def lines(data, keys, x="concurrency", group=lambda v: v["config"]):
        groups = defaultdict(list)
        for v in data:
            for k, tag in keys:
                if v.get(x) is not None and v.get(k) is not None:
                    groups[(group(v) + " " + tag).strip()].append((v[x], v[k]))
        return dict(groups)

    yield (
        "01-capacity",
        "Output throughput and saturation",
        "Requested concurrent streams",
        "Output tokens / s",
        lines(std, [("output_tps", "")]),
    )
    yield (
        "01b-goodput",
        "Requests meeting both latency targets",
        "Requested concurrent streams",
        "Good requests / s",
        lines(std, [("goodput", "")]),
    )
    yield (
        "02-interactivity",
        "Per-stream speed and total throughput",
        "Median decode tokens / s per stream",
        "Output tokens / s",
        lines(std, [("output_tps", "")], "user_tps_p50"),
    )
    for key, title in [
        ("ttft", "Time to first token"),
        ("tpot", "Decode time per output token"),
        ("e2el", "End-to-end latency"),
        ("gap", "Streaming gaps · individual chunk intervals"),
    ]:
        yield (
            ("04-" if key == "gap" else "03-") + key,
            title,
            "Requested concurrent streams",
            "Milliseconds",
            lines(std, [(key + "_p" + str(p), "P" + str(p)) for p in [50, 95, 99]]),
        )
    yield (
        "05-context",
        "Throughput by prompt length · A",
        "Requested concurrent streams",
        "Input tokens",
        {
            "heat": [
                (v["concurrency"], v["isl"], v["output_tps"])
                for v in r
                if v["config"] == "A" and v["isl"] and v["osl"] == standard[1]
            ]
        },
    )
    for metric in ["ttft", "tpot"]:
        yield (
            "06-scheduler-" + metric,
            "Batched-token trade-off · P95 " + metric.upper(),
            "Requested concurrent streams",
            "Milliseconds",
            lines(
                [
                    v
                    for v in r
                    if v["config"] in ["A", "B"]
                    and v["isl"]
                    and v["osl"] == standard[1]
                ],
                [(metric + "_p95", "")],
                group=lambda x: f"{x['config']} · {x['isl']:,}",
            ),
        )
    natural = sorted([v for v in r if v["category"]], key=lambda a: a["concurrency"])
    yield (
        "07-mtp",
        "Draft tokens accepted · MTP",
        "Requested concurrent streams",
        "Accepted / proposed",
        lines(
            [v for v in natural if v["config"] == "C"],
            [("acceptance", "")],
            group=lambda x: x["category"],
        ),
    )
    for v in natural:
        if v["config"] != "C":
            continue
        base = next(
            (
                a
                for a in natural
                if a["config"] == v.get("winner", "A")
                and a["category"] == v["category"]
                and a["concurrency"] == v["concurrency"]
            ),
            None,
        )
        if base:
            v["speedup"] = v["output_tps"] / base["output_tps"]
    yield (
        "07b-speedup",
        "Natural text · matched MTP throughput",
        "Requested concurrent streams",
        "MTP on / off",
        lines(natural, [("speedup", "")], group=lambda x: x["category"]),
    )
    yield (
        "08-gpu",
        "GPU activity and KV cache occupancy",
        "Requested concurrent streams",
        "Percent",
        lines(std, [("gpu_pct", "GPU"), ("kv_pct_peak", "Peak KV")]),
    )
    yield (
        "08b-queue",
        "Queue pressure",
        "Requested concurrent streams",
        "Peak waiting requests",
        lines(std, [("waiting_peak", "")]),
    )
    for k, label, unit in [
        ("usd_m_output", "Serving cost", "USD / million output tokens"),
        ("tokens_joule", "GPU energy efficiency", "Output tokens / joule"),
    ]:
        yield (
            "09-" + k,
            label,
            "Requested concurrent streams",
            unit,
            lines(std, [(k, "")]),
        )
    local = [v for v in rows if v["placement"] == "local" and v["valid"]]
    yield (
        "10-placement",
        "Load generator placement · A",
        "Requested concurrent streams",
        "Output tokens / s",
        lines(
            [
                v
                for v in rows
                if v["valid"]
                and v["kind"] == "screen"
                and v["config"] == "A"
                and v["placement"] == "external"
                and (v["isl"], v["osl"], v["concurrency"], v["seconds"])
                in {(d["isl"], d["osl"], d["concurrency"], d["seconds"]) for d in local}
            ]
            + local,
            [("output_tps", "")],
            group=lambda x: x["placement"],
        ),
    )

    probes = [
        v
        for v in r
        if v["config"] == "L" and v["kind"] == "probe" and v["concurrency"] == 1
    ]
    if probes:
        data = [
            v
            for v in r
            if v["config"] == "A"
            and v["concurrency"] == 1
            and v["isl"] > 0
            and v["osl"] == probes[0]["osl"]
        ] + probes
        yield (
            "11-long-context",
            "First-token latency as input grows",
            "Input tokens",
            "Median TTFT (ms)",
            lines(
                data,
                [("ttft_p50", "")],
                "isl",
                group=lambda x: (
                    "L · long-context probe"
                    if x["config"] == "L"
                    else "A · standard context cap"
                ),
            ),
        )


def table(head, rows):
    def val(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:,.3f}"
        return html.escape(str(v))

    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{val(h)}</th>" for h in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{val(v)}</td>" for v in r) + "</tr>" for r in rows
        )
        + "</tbody></table></div>"
    )


def draw(out, group, footer, demo):
    import matplotlib.pyplot as plt
    import numpy as np
    import plotly.graph_objects as go

    ident, title, xlabel, ylabel, data = group
    heat = "heat" in data
    if not data or (heat and not data["heat"]):
        return None
    fig, ax = plt.subplots(figsize=(11, 6.7))
    fig.subplots_adjust(left=0.115, right=0.94, top=0.76, bottom=0.225)
    p = go.Figure()
    if heat:
        xs = sorted({x for x, y, z in data["heat"]})
        ys = sorted({y for x, y, z in data["heat"]})
        arr = np.full((len(ys), len(xs)), np.nan)
        for x, y, z in data["heat"]:
            arr[ys.index(y), xs.index(x)] = z
        ax.imshow(arr, aspect="auto", cmap="viridis")
        for (a, b), v in np.ndenumerate(arr):
            if np.isfinite(v):
                ax.text(
                    b,
                    a,
                    f"{v:,.0f}",
                    ha="center",
                    va="center",
                    color=INK if v > np.nanmax(arr) * 0.68 else "white",
                    fontsize=9,
                )
        ax.set_xticks(range(len(xs)), [str(int(x)) for x in xs])
        ax.set_yticks(range(len(ys)), [str(int(y)) for y in ys])
        p.add_trace(
            go.Heatmap(
                z=arr.tolist(),
                x=[str(int(x)) for x in xs],
                y=[str(int(y)) for y in ys],
                colorscale="Viridis",
                colorbar_title="tok/s",
            )
        )
        p.update_xaxes(type="category")
        p.update_yaxes(type="category")
    else:
        for i, (label, pts) in enumerate(sorted(data.items())):
            color = COLORS[i % len(COLORS)]
            xs, ys = zip(*(pts if ident.startswith("02") else sorted(pts)))
            marker = knee(pts) if ident == "01-capacity" else None
            display = f"{label} · knee {marker:g}" if marker else label
            ax.plot(xs, ys, label=display, color=color, lw=2.2, marker="o", ms=5)
            p.add_scatter(
                x=list(xs),
                y=list(ys),
                name=display,
                mode="lines+markers",
                line_color=color,
            )
            if ident == "01-capacity":
                k = knee(pts)
                if k:
                    ax.axvline(k, color=color, ls=":", lw=1.4)
                    p.add_vline(x=k, line_dash="dot", line_color=color)
        if xlabel == "Requested concurrent streams":
            ticks = sorted({x for pts in data.values() for x, y in pts})
            if len(ticks) > 1:
                ax.set_xscale("log", base=2)
                p.update_xaxes(type="log")
            if len(ticks) > 11:
                ticks = [n for n in ticks if math.log2(n).is_integer()]
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            p.update_xaxes(tickmode="array", tickvals=ticks)
        ax.grid(axis="y", color="#dde6e8")
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1), fontsize=8.5
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(labelsize=9)
    fig.text(
        0.056,
        0.94,
        "SIMULATED  /  NO GPU MEASUREMENTS"
        if demo
        else "LLM BENCHMARK LAB    /    SERVING PERFORMANCE",
        color="#b33912" if demo else COLORS[0],
        fontsize=10,
        weight="bold",
    )
    fig.text(0.056, 0.88, title, fontsize=20, weight="bold", color=INK)
    fig.text(0.056, 0.027, footer, fontsize=8.6, linespacing=1.45, color="#405c68")
    for ext in ["svg", "png"]:
        fig.savefig(out / (ident + "." + ext), dpi=180)
    plt.close(fig)
    p.update_layout(
        template="plotly_white",
        margin={"l": 65, "r": 40, "t": 25, "b": 62},
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        height=395,
        hovermode="closest" if heat else "x unified",
        font_family="Arial",
    )
    return f"""<article><header><h3>{html.escape(title)}</h3><div><a href="{ident}.svg">SVG</a> · <a href="{ident}.png">PNG</a></div></header>{p.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})}<small>{html.escape(footer).replace(chr(10), "<br>")}</small></article>"""


STYLE = """body{background:#f3f6f7;color:#112c3a;font:15px/1.55 system-ui;margin:auto;max-width:1150px;padding:36px 4%}h1{font-size:clamp(30px,4vw,52px);line-height:1.1;letter-spacing:-.04em;margin:15px 0}h2{margin-top:35px}h3{font-size:21px;margin:0}a{color:#07655f}b{color:#a63c17}small{color:#47616c}article,.scroll{background:white;border:1px solid #dbe3e5;border-radius:12px;margin:20px 0;padding:22px;overflow:auto}header{display:flex;justify-content:space-between;align-items:center}table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #dee6e6;padding:7px 10px}td:first-child,th:first-child{text-align:left}th{color:#086860}summary{cursor:pointer;font-weight:bold}details{margin:12px 0}"""


def document(out, title, body):
    from plotly.offline import get_plotlyjs

    (out / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    notice = Path(__file__).with_name("notices") / "plotly-js-LICENSE.txt"
    shutil.copyfile(notice, out / notice.name)
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'
        + html.escape(title)
        + "</title><style>"
        + STYLE
        + '</style><script src="plotly.min.js"></script>'
        + body
        + '<footer><a href="plotly-js-LICENSE.txt">Plotly.js license</a></footer>',
        encoding="utf-8",
    )
    return (out / "index.html").resolve()


def report(folder):
    return render_report(folder, *load_run(folder))


def render_report(folder, c, rows):
    """Render from measured windows that already include the telemetry join."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    if not rows:
        raise ValueError("No measured points to report")
    out = folder / "report"
    out.mkdir(exist_ok=True)
    model = c["model"]
    h = c["hardware"]
    demo = c.get("simulated", False)
    source = c["dataset"]["source"]
    standard = c["workloads"]["primary"][0]
    best = c.get("schedule", {}).get("selected", c.get("mtp_base", "A"))
    if (folder / "artifacts/mtp-base.json").exists():
        best = json.loads((folder / "artifacts/mtp-base.json").read_text())["config"]
    for r in rows:
        r["winner"] = best
    cols = sorted(set().union(*(r.keys() for r in rows)))
    with (out / "points.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    pq.write_table(
        pa.Table.from_pylist([{k: r.get(k) for k in cols} for r in rows]),
        out / "points.parquet",
    )
    rec = recommendations(rows)
    write(out / "recommendations.json", rec)
    title = (
        "SIMULATED · no GPU measurements" if demo else "Serving benchmark · " + c["rid"]
    )
    if not demo and not c.get("ended"):
        import datetime as dt

        asof = dt.datetime.fromtimestamp(max(r["end"] for r in rows), dt.UTC).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        title = f"IN PROGRESS · measured through {asof} · {c['rid']}"
    meta = f"{model['id']} @ {model['revision'][:10]}   /   {h['gpu_count']} × {h['gpu']}   /   {model['precision']} · {model['kv']} KV"
    location = f" · {h['region']}" if h.get("region") else ""
    common = f"vLLM {c.get('version', 'unverified')}   /   {c['engine']} {c.get('engine_version', '')}   /   streaming{location}   /   {c['timing']['screen']} s screens · {c['timing']['validate']} s repeats"
    body = f"""<b>{html.escape(title)}</b><h1>Serving capacity under load</h1><p>{html.escape(meta)}<br>{html.escape(common)}</p>
    <p>{len(valid(rows))} eligible external points from {len(rows)} total runs. Latency in ms. Goodput requires TTFT ≤ {c["slo"]["ttft_ms"]} ms and TPOT ≤ {c["slo"]["tpot_ms"]} ms on the same request. Each stream allows one request in flight. Rates include ramp-up and drain. Check observed concurrency before interpreting brief high-load windows.</p>
    <a href="points.csv">Download CSV</a> · <a href="points.parquet">Parquet</a> · <a href="recommendations.json">Recommendations</a>
    <h2>Operating points</h2><p>A uses {c["batches"]["A"]:,} batched tokens and B uses {c["batches"]["B"]:,}. Paired MTP windows use their recorded scheduler. Medians combine repeat windows at matched loads. The joint SLO row requires at least 20 responses and mean concurrency within 10% of the requested load. It describes these samples. Missing knees remain unresolved. Rates include request drain. Cost uses the serving host alone.</p>"""
    body += table(
        [
            "Input / output",
            "Selection",
            "Config",
            "Streams",
            "Output tok/s",
            "P95 TTFT",
            "P95 TPOT",
            "Good req/s",
            "$/M out",
            "N",
            "Windows",
        ],
        [
            [
                r[k]
                for k in [
                    "profile",
                    "objective",
                    "config",
                    "concurrency",
                    "output_tps",
                    "ttft_p95",
                    "tpot_p95",
                    "goodput",
                    "usd_m_output",
                    "n_total",
                    "repeats",
                ]
            ]
            for r in rec
        ],
    )
    body += (
        "<h2>Measurement limits</h2><p>Natural prompts · "
        + html.escape(source)
        + ". Per-stream speed excludes the first token. Streaming gaps measure content arrivals, which may bundle several tokens. Treat P99 below 100 responses and P95 below 20 as provisional. Missing telemetry is unavailable. SLO attainment includes failed requests.</p>"
    )
    warning = [r for r in rows if r["flags"] or not r["valid"]]
    body += (
        f"<details><summary>{len(warning)} points with flags or missing evidence</summary>"
        + table(
            ["Point", "Config", "Load", "Eligible", "N", "Notes"],
            [
                [
                    r["seq"],
                    r["config"],
                    r["concurrency"],
                    r["valid"],
                    r["n"],
                    "; ".join(r["flags"]),
                ]
                for r in warning
            ],
        )
        + "</details>"
    )
    if c.get("schedule", {}).get("skipped"):
        body += f"<p>{len(c['schedule']['skipped'])} optional steps skipped for budget. See manifest for details.</p>"
    if c.get("failure"):
        body += "<b>Partial run · inspect manifest before interpreting these data.</b>"
    body += "<h2>Measurements by load</h2><p>Each row is a measured window. The curves show the median across eligible windows. Gaps are observed streaming events. Per-user decode rate is computed for each request before taking percentiles.</p>"
    body += table(
        [
            "ID",
            "Config",
            "Input / output",
            "Load",
            "Observed",
            "N",
            "RPS",
            "Input tok/s",
            "Output tok/s",
            "P95 TTFT",
            "P95 TPOT",
            "P99 gap",
            "SLO %",
            "Errors",
            "Power W",
            "RTT ms",
        ],
        [
            [
                r["seq"],
                r["config"],
                r.get("category") or f"{r['isl']} / {r['osl']}",
                r["concurrency"],
                r["observed_concurrency"],
                r["n"],
                r["rps"],
                r["input_tps"],
                r["output_tps"],
                r["ttft_p95"],
                r["tpot_p95"],
                r["gap_p99"],
                100 * r["attainment"],
                r["errors"],
                r.get("watts"),
                r.get("rtt_ms"),
            ]
            for r in rows
        ],
    ).replace('class="scroll"', 'class="scroll" style="max-height:420px"')
    repeats = [
        x
        for x in rows
        if x["kind"] == "repeat" and x["valid"] and x["placement"] == "external"
    ]
    if repeats:
        grouped = defaultdict(list)
        for x in repeats:
            grouped[(x["isl"], x["osl"], x["concurrency"], x["config"])].append(x)

        def spread(points, metric, mult=1):
            vals = [x[metric] * mult for x in points if x.get(metric) is not None]
            if not vals:
                return "—"
            if len(vals) == 1:
                return f"{vals[0]:,.2f}"
            return f"{st.median(vals):,.2f} ({min(vals):,.2f}–{max(vals):,.2f})"

        body += "<h2>Matched validation windows</h2><p>Longer repeat windows only. Each cell gives the median window statistic followed by its observed range when two or more repeats exist. The range shows repeatability on this host. It is not a confidence interval.</p>"
        body += table(
            [
                "Input / output",
                "Load",
                "Config",
                "Windows",
                "Requests",
                "Output tok/s",
                "P95 TTFT ms",
                "P95 TPOT ms",
                "Joint SLO %",
                "Good req/s",
            ],
            [
                [
                    f"{i} / {o}",
                    n,
                    label,
                    len(g),
                    sum(x["n"] for x in g),
                    spread(g, "output_tps"),
                    spread(g, "ttft_p95"),
                    spread(g, "tpot_p95"),
                    spread(g, "attainment", 100),
                    spread(g, "goodput"),
                ]
                for (i, o, n, label), g in sorted(grouped.items())
            ],
        )
    if (folder / "findings.md").is_file():
        shutil.copyfile(folder / "findings.md", out / "findings.md")
        body += '<p><a href="findings.md">Download engineering findings and limitations</a>.</p>'
    if (folder / "conditions.json").is_file():
        write(
            out / "conditions.json",
            json.loads((folder / "conditions.json").read_text()),
        )
        body += '<p><a href="conditions.json">Download model, engine and measurement conditions</a>.</p>'
    if (folder / "campaign-cost.json").is_file():
        econ = json.loads((folder / "campaign-cost.json").read_text())
        write(out / "campaign-cost.json", econ)
        body += f'<h2>Experiment cost</h2><p>Estimated EC2 compute across all attempts was <b>${econ["estimated_ec2_usd"]:.2f}</b> using observed instance times and On-Demand rates. EBS, public IPv4, S3, data transfer and taxes are excluded. AWS billing can differ. <a href="campaign-cost.json">Download the estimate</a>.</p>'
    paired = mtp_pairs(rows, best)
    if paired:
        body += "<h2>Natural text with and without MTP</h2><p>Each pair uses the same prompts, concurrency and scheduler. Lengths are means per response. Speedup is aggregate output tokens per second with MTP divided by the matched baseline. The last column counts accepted draft tokens per drafting step.</p>"
        body += table(
            [
                "Category",
                "Streams",
                "Off",
                "N off / on",
                "Input off / on",
                "Output off / on",
                "Δ output",
                "P50 TTFT off / on",
                "P50 TPOT off / on",
                "Output tok/s off / on",
                "Speedup ×",
                "Acceptance %",
                "Accepted / step",
            ],
            paired,
        )
    body += "<h2>Performance curves</h2>"
    for item in datasets(rows, standard):
        ident = item[0]
        condition = f"{standard[0]:,} in / {standard[1]:,} out · external"
        if ident.startswith(("05", "06")):
            condition = f"Variable input / {standard[1]} out · external"
        if ident.startswith("07"):
            condition = (
                f"Natural length / ≤{c['workloads']['real_cap']} out · " + source
            )
        if ident.startswith("10"):
            condition = condition.replace("external", "external vs local")
        if ident.startswith("11"):
            condition = f"Variable input / {c['workloads']['probe'][1]} out · 1 stream · external · L uses a larger context cap"
        if ident.startswith("01b"):
            condition += (
                f" · TTFT ≤ {c['slo']['ttft_ms']} ms · TPOT ≤ {c['slo']['tpot_ms']} ms"
            )
        figure = draw(out, item, meta + "\n" + common + "\n" + condition, demo)
        body += figure or "<p>" + html.escape(item[1]) + " · insufficient data</p>"
    body += matched_figure(
        out,
        rows,
        standard,
        meta
        + "\n"
        + common
        + f"\nA {c['batches']['A']:,} / B {c['batches']['B']:,} batched tokens · TTFT ≤ {c['slo']['ttft_ms']} ms and TPOT ≤ {c['slo']['tpot_ms']} ms",
        demo,
    )
    if any(r["config"] == "C" and r["category"] for r in rows) and best in ("A", "B"):
        from .core import choose

        retrospective = choose(rows)
        if retrospective != best:
            body += f"<p>The MTP controls used scheduler {best}, selected from the matched screens available at selection time. With the supplemental screens included, the same vote selects {retrospective}. Use the matched latency and throughput results for your workload when choosing a scheduler.</p>"
    if model["id"] == "Qwen/Qwen4-35B-A3B-FP8":
        body += '<h2>Published B300 context</h2><p><a href="https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b">vLLM · 4 December 2026</a> reported the values below using SPEED-Bench and MTP-3. Different GPU, checkpoint date, sampling, and prompt subsets prevent a direct speedup claim. RTX rows use median per-stream decode speed.</p>'
        body += table(
            ["Source", "Streams", "Tokens/s/stream", "P50 TPOT", "P50 TTFT"],
            [["B300 reference", 1, 514, 1.91, 46], ["B300 reference", 4, 336, 2.81, 62]]
            + [
                [
                    ("Demo" if demo else "C") + " · " + r["category"],
                    r["concurrency"],
                    r["user_tps_p50"],
                    r["tpot_p50"],
                    r["ttft_p50"],
                ]
                for r in valid(rows)
                if r["config"] == "C" and r["category"] and r["concurrency"] in [1, 4]
            ],
        )
    return document(out, title, body)


def compare(folders, out):
    import plotly.graph_objects as go

    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(f) for f in folders]
    if len({c.get("simulated", False) for c, rows in runs}) > 1:
        raise ValueError("Cannot compare simulations and measurements")
    title = (
        "SIMULATED · comparison" if runs[0][0].get("simulated") else "Run comparison"
    )
    body = "<h1>" + title + "</h1>"
    p = go.Figure()
    data = []
    by = []
    for c, rows in runs:
        by.append(
            {
                (r["isl"], r["osl"], r["config"], r["concurrency"]): r
                for r in median_rows(rows)
                if r["isl"]
            }
        )
        body += (
            "<p>"
            + html.escape(
                f"{c['rid']} · {c['hardware']['server']} · {c['model']['id']} · {c['engine']}"
            )
            + "</p>"
        )
    for key in sorted(set.intersection(*(set(x) for x in by))):
        for ix, points in enumerate(by):
            r = points[key]
            data.append(
                [
                    runs[ix][0]["rid"],
                    *key,
                    r["output_tps"],
                    r["ttft_p95"],
                    r["tpot_p95"],
                    r["usd_m_output"],
                ]
            )
    if not data:
        raise ValueError("No matched workloads")
    for c, _ in runs:
        d = [v for v in data if v[0] == c["rid"]]
        p.add_scatter(
            name=c["rid"],
            x=[v[-3] for v in d],
            y=[v[-4] for v in d],
            text=[str(v[1:5]) for v in d],
            mode="markers",
        )
    p.update_layout(
        xaxis_title="P95 TTFT (ms)",
        yaxis_title="Output tokens / s",
        template="plotly_white",
    )
    body += p.to_html(full_html=False, include_plotlyjs=False) + table(
        [
            "Run",
            "Input",
            "Output",
            "Config",
            "Streams",
            "Output tok/s",
            "P95 TTFT",
            "P95 TPOT",
            "$/M out",
        ],
        data,
    )
    return document(out, title, body)
