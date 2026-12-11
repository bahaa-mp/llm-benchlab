"""Streaming exports -> measured request metrics. No interpolation of token gaps."""

import collections
import itertools
import json
import math
import statistics as st


def pct(a, q):
    if not a:
        return None
    a = sorted(a)
    i = q * (len(a) - 1)
    k = int(i)
    return a[k] + (i - k) * (a[min(k + 1, len(a) - 1)] - a[k])


def describe(name, vals):
    a = [v for v in vals if v is not None and math.isfinite(v)]
    return {
        name + "_n": len(a),
        name + "_mean": st.mean(a) if a else None,
        **{name + f"_p{q}": pct(a, q / 100) for q in (50, 95, 99)},
    }


def aip_request(record):
    meta = record["metadata"]
    if meta.get("benchmark_phase", "profiling") != "profiling":
        return None
    base = record["start_perf_ns"]
    t = meta["request_start_ns"] / 1e9
    stamps = []
    usage = {}
    reason = False
    complete = False
    for message in record.get("responses", []):
        for field in message.get("packets", []):
            raw = field.get("value")
            if field.get("name") != "data" or not raw or raw == "[DONE]":
                continue
            item = json.loads(raw)
            if item.get("usage"):
                usage = item["usage"]
            for choice in item.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("reasoning") or delta.get("reasoning_content"):
                    reason = True
                if delta.get("content"):
                    stamps.append((message["perf_ns"] - base) / 1e6)
                if choice.get("finish_reason") in ("length", "stop"):
                    complete = True
    err = (
        record.get("error")
        or meta.get("was_cancelled")
        or record.get("status", 200) != 200
    )
    err = (
        str(err)[:160] if err else ("incomplete" if not complete or not stamps else "")
    )
    return {
        "start": t,
        "end": meta["request_end_ns"] / 1e9,
        "ttft": stamps[0] if stamps else None,
        "e2el": stamps[-1] if stamps else None,
        "gaps": [b - a for a, b in itertools.pairwise(stamps)],
        "reason": bool(
            reason
            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        ),
        "cache": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "inp": usage.get("prompt_tokens"),
        "out": usage.get("completion_tokens"),
        "error": err,
        "dispatch_ms": (meta["request_start_ns"] - meta["credit_issued_ns"]) / 1e6
        if meta.get("credit_issued_ns")
        else None,
    }


def guide_requests(data):
    for b in data["benchmarks"]:
        for status, rr in b["requests"].items():
            if status not in ("successful", "errored", "incomplete"):
                continue
            for r in rr:
                t = r["info"]["timings"]
                s = t.get("request_start") or t.get("resolve_start")
                end = t.get("request_end") or t.get("resolve_end") or s
                if not s:
                    raise ValueError("Unknown GuideLLM timing format")

                def ms(k, t=t, s=s):
                    return (t[k] - s) * 1000 if t.get(k) else None

                yield {
                    "start": s,
                    "end": end,
                    "ttft": ms("first_token_iteration"),
                    "e2el": ms("last_token_iteration"),
                    "gaps": [],
                    "reason": bool(r.get("reasoning_output")),
                    "cache": r.get("cached_tokens"),
                    "inp": r.get(
                        "prompt_tokens", r["input_metrics"].get("text_tokens")
                    ),
                    "out": r.get(
                        "output_tokens", r["output_metrics"].get("text_tokens")
                    ),
                    "error": "" if status == "successful" else status,
                }


def summarize(requests, j, c):
    if not requests:
        raise ValueError("No profiling records")
    start = min(r["start"] for r in requests)
    end = max(r["end"] for r in requests)
    duration = end - start
    if duration <= 0:
        raise ValueError("Nonpositive measurement interval")
    flags = []
    errors = collections.Counter()
    gaps = []
    ok = []
    good = 0
    for r in requests:
        if r.get("error"):
            errors[
                "timeout" if "timeout" in str(r["error"]).lower() else "failure"
            ] += 1
            continue
        i, o = r.get("inp"), r.get("out")
        if (
            not i
            or not o
            or (j["isl"] and (i != j["isl"] or o != j["osl"]))
            or o > j["osl"]
        ):
            errors["length"] += 1
            continue
        if r["reason"] or (r.get("cache") and not c["prefix_cache"]):
            errors["reasoning_or_cache"] += 1
            continue
        if r["ttft"] is None or r["e2el"] is None or not 0 <= r["ttft"] <= r["e2el"]:
            errors["timing"] += 1
            continue
        r["tpot"] = (r["e2el"] - r["ttft"]) / (o - 1) if o > 1 else None
        r["user_tps"] = 1000 / r["tpot"] if r["tpot"] else None
        r["pass"] = bool(
            r["tpot"]
            and r["ttft"] <= c["slo"]["ttft_ms"]
            and r["tpot"] <= c["slo"]["tpot_ms"]
        )
        good += int(r["pass"])
        ok.append(r)
        gaps.extend(r["gaps"])
    n = len(ok)
    ni = sum(r["inp"] for r in ok)
    no = sum(r["out"] for r in ok)
    cost = c["hardware"]["prices"]["server"] * duration / 3600
    if n < 100:
        flags.append("p99 provisional (<100 requests)")
    if n < 20:
        flags.append("p95 provisional (<20 requests)")
    if not gaps:
        flags.append("chunk timings unavailable")
    if any(r.get("cache") is None for r in ok):
        flags.append("check server cache counters")
    if errors:
        flags.append(str(dict(errors)))
    row = {
        "start": start,
        "end": end,
        "seconds_measured": duration,
        "n": n,
        "attempts": len(requests),
        "errors": sum(errors.values()),
        "timeouts": errors["timeout"],
        "error_rate": sum(errors.values()) / len(requests),
        "observed_concurrency": sum(r["end"] - r["start"] for r in requests) / duration,
        "rps": n / duration,
        "input_tps": ni / duration,
        "output_tps": no / duration,
        "total_tps": (ni + no) / duration,
        "tps_gpu": no / duration / c["hardware"]["gpu_count"],
        "goodput": good / duration,
        "attainment": good / len(requests),
        "usd_m_output": 1e6 * cost / no if no else None,
        "usd_m_total": 1e6 * cost / (ni + no) if no else None,
        "usd_k_requests": 1e3 * cost / n if n else None,
        "valid": bool(n and not errors),
        "flags": flags,
    }
    for key in ("ttft", "tpot", "e2el", "user_tps", "inp", "out", "dispatch_ms"):
        row.update(describe(key, [r.get(key) for r in ok]))
    row.update(describe("gap", gaps))
    if row["dispatch_ms_p95"] and row["dispatch_ms_p95"] > 200:
        flags.append("high client dispatch lag")
    return row


def audit_aiperf(row, log):
    """Reconcile raw records with the entire profiling phase, including drain cancellations."""
    import re

    if row.get("phase_audited"):
        return
    phase = [
        line
        for line in log.splitlines()
        if "PhaseRecordsStats(phase=CreditPhase.PROFILING" in line
    ]
    if not phase:
        row["flags"].append("AIPerf phase counts unavailable")
        row["valid"] = False
        return

    def value(key):
        m = re.search(r"\b" + key + r"=(\d+)", phase[-1])
        return int(m[1]) if m else None

    cancelled = value("final_requests_cancelled")
    complete = value("final_requests_completed")
    if cancelled is None or complete is None:
        row["valid"] = False
        row["flags"].append("AIPerf final counters missing")
        return
    row.update(
        phase_audited=True,
        phase_completed=complete,
        cancellations=cancelled,
        grace_expired="grace_period_timeout_triggered=True" in phase[-1],
    )
    if not cancelled and not row["grace_expired"]:
        return
    row["valid"] = False
    row["flags"].append(f"AIPerf phase ended with {cancelled} cancellations")
    # Keep exported failures in the denominator and count missing terminal records once.
    attempts = max(row["attempts"], complete + cancelled)
    old = row["attempts"]
    row["attainment"] *= old / attempts
    row["errors"] += attempts - old
    row["attempts"] = attempts
    row["error_rate"] = row["errors"] / attempts
    row["observed_concurrency_records_only"] = row["observed_concurrency"]
    row["observed_concurrency"] = None
    end_ns = value("requests_end_ns")
    if end_ns and end_ns / 1e9 > row["end"]:
        duration = end_ns / 1e9 - row["start"]
        scale = row["seconds_measured"] / duration
        for key in (
            "rps",
            "input_tps",
            "output_tps",
            "total_tps",
            "tps_gpu",
            "goodput",
        ):
            if row.get(key) is not None:
                row[key] *= scale
        for key in ("usd_m_output", "usd_m_total", "usd_k_requests"):
            if row.get(key) is not None:
                row[key] /= scale
        row.update(end=end_ns / 1e9, seconds_measured=duration)


def cancelled_phase(log):
    """AIPerf emits no raw export if every in-flight request expires at drain."""
    import re

    lines = [
        v
        for v in log.splitlines()
        if "PhaseRecordsStats(phase=CreditPhase.PROFILING" in v
    ]
    if not lines:
        return None
    fields = dict(re.findall(r"\b([a-z_]+)=(\d+|True|False)\b", lines[-1]))
    n = int(fields.get("final_requests_cancelled", 0))
    if (
        fields.get("final_requests_completed") != "0"
        or n <= 0
        or fields.get("grace_period_timeout_triggered") != "True"
    ):
        return None
    a = int(fields["start_ns"]) / 1e9
    b = int(fields["requests_end_ns"]) / 1e9
    if b <= a:
        return None
    # n counts usable raw samples. The phase's authoritative completed count is separately available.
    r = {
        "start": a,
        "end": b,
        "seconds_measured": b - a,
        "n": None,
        "phase_completed": 0,
        "attempts": n,
        "errors": n,
        "error_rate": 1.0,
        "timeouts": 0,
        "cancellations": n,
        "phase_audited": True,
        "grace_expired": True,
        "valid": False,
        "flags": ["Entire phase cancelled at drain deadline; no raw export"],
        "observed_concurrency": None,
        "rps": 0.0,
        "input_tps": 0.0,
        "output_tps": 0.0,
        "total_tps": 0.0,
        "goodput": 0.0,
        "tps_gpu": 0.0,
        "attainment": 0.0,
        "usd_k_requests": None,
        "usd_m_output": None,
        "usd_m_total": None,
    }
    for k in ("ttft", "e2el", "tpot", "gap", "user_tps", "inp", "out", "dispatch_ms"):
        r.update(describe(k, []))
    return r
