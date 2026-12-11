"""Run definitions and experiment policy. Portable to the EC2 worker."""

import json
import math
import re
import statistics as st
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def load(name="qwen4-rtx6000", budget_usd=None, pack=None):
    # Wheels bundle presets inside the package. Checkouts use the editable source tree.
    configs = Path(__file__).resolve().with_name("configs")
    if not configs.is_dir():
        configs = ROOT / "configs"

    def read(group, key):
        if not re.fullmatch(r"[a-z0-9_-]+", key):
            raise ValueError("Invalid config name")
        return json.loads(
            (configs / group / (key + ".json")).read_text(encoding="utf-8")
        )

    c = read("experiments", name)
    for key, folder in [
        ("hardware", "hardware"),
        ("model", "models"),
        ("workloads", "workloads"),
    ]:
        c[key] = read(folder, c[key])
    if pack:
        for k, v in read("packs", pack).items():
            if isinstance(v, dict):
                c[k].update(v)
            else:
                c[k] = v
        c["pack"] = pack
    if budget_usd is not None:
        c["limits"]["budget"] = budget_usd
    m = c["model"]
    if not re.fullmatch("[0-9a-f]{40}", m["revision"]) or not re.fullmatch(
        r"[a-z0-9._/-]+@sha256:[0-9a-f]{64}", m["image"]
    ):
        raise ValueError("Pin the exact model revision and Docker digest")
    if (
        max(sum(p) for p in c["workloads"]["primary"] + c["workloads"]["secondary"])
        > c["max_model_len"]
        or c["max_model_len"] > m["context"]
    ):
        raise ValueError("Invalid context budget")
    if c["long_probe"] and sum(c["workloads"]["probe"]) > m["context"]:
        raise ValueError("Probe needs room for completion")
    if c["engine"] not in ("aiperf", "guidellm"):
        raise ValueError("Unknown engine")
    if c["engine"] == "guidellm" and c["mtp"]:
        raise ValueError("GuideLLM is for synthetic sweeps. Disable MTP to use it.")
    qwen4 = m["id"] == "Qwen/Qwen4-35B-A3B-FP8"
    if set(c["batches"]) != {"A", "B"} or min(c["batches"].values()) < c["max_seqs"]:
        raise ValueError("Each scheduler needs at least one batched token per sequence")
    if c["mtp"] and not (m.get("speculative", {}).get("num_speculative_tokens", 0) > 0):
        raise ValueError("Missing speculative decoding configuration")
    if qwen4 and m["kv"] != "nvfp4":
        c["numerics_change"] = True
    if c.get("numerics_change"):
        import os

        source = os.getenv("BENCH_QUALITY_EVIDENCE") or c.get("quality_evidence")
        if not source:
            raise ValueError(
                "Precision changes require a passing paired quality evaluation. See README."
            )
        result = json.loads(Path(source).read_text())
        verify_quality(c, result)
        c["quality_evidence"] = result
    if not all(
        type(x) == int and x > 0
        for x in [
            *c["concurrency"],
            *c["long_concurrency"],
            *c["batches"].values(),
            *c["timing"].values(),
            c["max_seqs"],
        ]
    ):
        raise ValueError("Expected positive integer limits")
    if not 0 < c["gpu_memory_utilization"] < 1 or not (
        0
        < c["limits"]["cleanup_minutes"]
        < c["limits"]["target_minutes"]
        <= c["limits"]["watchdog_minutes"]
        <= 120
    ):
        raise ValueError("Invalid memory or time configuration")
    if any(
        max(a) < 1 or min(a) < 1
        for a in c["workloads"]["primary"] + c["workloads"]["secondary"]
    ):
        raise ValueError("Invalid token dimensions")
    budget(c)
    return c


def verify_quality(c, result):
    """Accept a linked, paired, higher-is-better evaluation for numerical experiments."""
    m = c["model"]
    if not (
        result.get("model_revision") == m["revision"]
        and result.get("image") == m["image"]
        and result.get("candidate_kv") == m["kv"]
        and result.get("baseline_kv") == "nvfp4"
        and result.get("dataset_revision")
        and result.get("runtime_supported") is True
    ):
        raise ValueError(
            "Quality evidence does not match pinned model, engine and cache settings"
        )
    a, b = result["baseline_scores"], result["candidate_scores"]
    if (
        len(a) != len(b)
        or not a
        or not all(math.isfinite(x) for x in a + b)
        or st.mean(b) < st.mean(a) - c.get("allowed_score_drop", 0)
    ):
        raise ValueError("Candidate failed paired numerical quality gate")


def budget(c):
    lim = c["limits"]
    pair = sum(c["hardware"]["prices"].values())
    available = lim["budget"] - lim["reserve"]
    if not (
        math.isfinite(available)
        and available > 0
        and math.isfinite(pair)
        and pair > 0
        and lim["reserve"] >= 0
    ):
        raise ValueError("Insufficient or invalid budget")
    cap = 10800 if c.get("extension", {}).get("authorized_hours") == 3 else 7200
    hard = min(cap, lim["watchdog_minutes"] * 60, int(3600 * available / pair))
    run = min(lim["target_minutes"] * 60, hard) - lim["cleanup_minutes"] * 60
    if run < 900:
        raise ValueError(
            "Budget cannot cover this schedule. Use --pack smoke or raise the budget."
        )
    return {
        "pair_per_hour": round(pair, 6),
        "stop_work_seconds": run,
        "terminate_seconds": hard,
        "max_compute_usd": round(hard * pair / 3600, 4),
        "reserve_usd": lim["reserve"],
    }


def server_args(c, label, winner="A"):
    m = c["model"]
    args = [
        "/model",
        "--served-model-name",
        m["id"],
        "--tensor-parallel-size",
        str(c["hardware"]["gpu_count"]),
        "--max-num-seqs",
        str(4 if label == "L" else c["max_seqs"]),
        "--max-model-len",
        str(sum(c["workloads"]["probe"]) + 256 if label == "L" else c["max_model_len"]),
        "--max-num-batched-tokens",
        str(c["batches"][label if label in c["batches"] else winner]),
        "--gpu-memory-utilization",
        str(c["gpu_memory_utilization"]),
        "--kv-cache-dtype",
        m["kv"],
        "--enable-chunked-prefill",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching"
        if c["prefix_cache"]
        else "--no-enable-prefix-caching",
        *m["args"],
    ]
    if label == "C":
        args += ["--speculative-config", json.dumps(m["speculative"])]
    if label == "L":
        args[args.index("--max-model-len") + 1] = str(
            min(m["context"], int(args[args.index("--max-model-len") + 1]))
        )
    return args


def knee(points):
    """GuideLLM-style two-line fit. Return a measured load or None."""
    d = {}
    for x, y in points:
        if y is not None:
            d.setdefault(x, []).append(y)
    xy = sorted((x, st.mean(ys)) for x, ys in d.items())
    if len(xy) < 5:
        return None

    def fit(rows):
        a, b = st.linear_regression(*zip(*rows))
        return a, sum((y - a * x - b) ** 2 for x, y in rows)

    base = fit(xy)[1]
    peak = max(y for _, y in xy)
    candidates = []
    for i in range(2, len(xy) - 1):
        a, left = fit(xy[: i + 1])
        b, right = fit(xy[i:])
        if (
            a > 0
            and b <= 0.25 * a
            and left + right <= base * 0.5
            and xy[i][1] >= 0.85 * peak
        ):
            candidates.append((left + right, xy[i][0]))
    return min(candidates)[1] if candidates else None


def choose(rows):
    paired = {}
    for r in rows:
        if (
            r["config"] in ("A", "B")
            and r["placement"] == "external"
            and r["kind"] == "screen"
            and r["valid"]
        ):
            paired.setdefault((r["isl"], r["osl"], r["concurrency"]), {})[
                r["config"]
            ] = r
    votes = []
    for p in paired.values():
        if set(p) == {"A", "B"}:

            def score(x):
                return (x["goodput"], x["output_tps"], -x["ttft_p95"])

            a, b = score(p["A"]), score(p["B"])
            votes.append((b > a) - (a > b))
    return "B" if sum(votes) > 0 else "A"


def schedule(c, runner, deadline, now=time.time):
    """runner.start, runner.point and runner.save are shared by simulation and AWS."""
    t = c["timing"]
    w = c["workloads"]
    rows = []
    starts = []
    skips = []

    def remaining():
        return deadline - now()

    def start(label, best, reserve):
        expected = max([t["restart"], *starts])
        if remaining() < expected + reserve:
            skips.append("startup " + label)
            return False
        ts = now()
        runner.start(label, best)
        starts.append(now() - ts)
        return True

    def run(label, p, n, kind="screen", reserve=0, cat=None, place="external"):
        sec = t["validate"] if kind == "repeat" else t["screen"]
        if remaining() < reserve + sec + t["overhead"]:
            skips.append([label, p, n, kind, cat, place])
            return None
        job = {
            "config": label,
            "isl": p[0],
            "osl": p[1],
            "concurrency": n,
            "kind": kind,
            "category": cat,
            "placement": place,
            "seconds": sec,
            "seq": len(rows),
        }
        row = {**job, **runner.point(job)}
        rows.append(row)
        runner.save(rows)
        return row

    def curve(label, p, reserve):
        ns = c["long_concurrency"] if p[0] >= 32768 else c["concurrency"]
        points = []
        for n in ns:
            r = run(label, p, n, reserve=reserve)
            if not r or not r["valid"]:
                break
            points.append((n, r["output_tps"]))
            if (
                knee(points)
                and len(points) > 5
                and points[-1][1] <= 1.04 * points[-2][1]
            ):
                break
        k = knee(points)
        if k:
            i = [x for x, y in points].index(k)
            for a, b in [(points[i - 1][0], k), (k, points[i + 1][0])]:
                if b - a > 1:
                    run(label, p, (a + b) // 2, reserve=reserve)
        elif (
            len(points) >= 2
            and points[-1][0] == 256
            and points[-1][1] > points[-2][1] * 1.05
        ):
            run(label, p, 512, reserve=reserve)
        return k or (max(points, key=lambda x: x[1])[0] if points else 1)

    def real(label, reserve):
        for n in w["real_concurrency"]:
            for cat in w["real"]:
                run(label, (0, w["real_cap"]), n, "natural", reserve, cat)

    standard = w["primary"][0]
    anchor = None
    for label in ["A", "B"]:
        reserve = (
            0
            if c.get("smoke")
            else (1850 if label == "A" else 0) + (850 if c["mtp"] else 0)
        )
        # Under a tighter budget protect the baseline first, then spend the remaining
        # allowance on another launch only if there is time to measure it.
        if label == "A":
            reserve = min(reserve, max(0, remaining() - t["restart"] - 1050))
        if not start(label, "A", reserve + 100):
            if not rows:
                raise RuntimeError("No time for first launch")
            break
        selected = 1
        for i, p in enumerate(w["primary"]):
            k = curve(label, p, reserve + 350)
            if i == 0:
                selected = k
        if c.get("smoke"):
            break
        if c["mtp"]:
            real(label, reserve)
        if label == "A" and c["placement_test"]:
            peak = max(
                [
                    r["concurrency"]
                    for r in rows
                    if r["valid"] and r["isl"] == standard[0] and r["kind"] == "screen"
                ]
                or [1]
            )
            for n in sorted({1, selected, peak}):
                run(label, standard, n, "placement", reserve, place="local")
        if anchor is None:
            anchor = selected
        for _ in range(2):
            run(label, standard, anchor, "repeat", reserve)
        if selected != anchor:
            run(label, standard, selected, "repeat", reserve)
        if label == "A":
            for p in w["secondary"]:
                curve(label, p, reserve)
    best = choose(rows)
    paired_text = any(
        r["valid"] and r["config"] == best and r["kind"] == "natural" for r in rows
    )
    if c["mtp"] and not paired_text:
        skips.append("C deferred because no matching MTP-off measurement completed")
    if c["mtp"] and paired_text and start("C", best, 230):
        real("C", 0)
        curve("C", standard, 0)
    primary_complete = all(
        sum(
            1
            for r in rows
            if r["valid"]
            and r["config"] == label
            and r["kind"] == "screen"
            and r["isl"] == p[0]
            and r["osl"] == p[1]
        )
        >= 3
        for label in ("A", "B")
        for p in w["primary"]
    )
    if not primary_complete and c["long_probe"]:
        skips.append("L deferred because primary sweeps were incomplete")
    if c["long_probe"] and primary_complete and start("L", best, 150):
        run("L", w["probe"], 1, "probe")
    return {
        "selected": best,
        "startup_seconds": starts,
        "skipped": skips,
        "points": len(rows),
    }
