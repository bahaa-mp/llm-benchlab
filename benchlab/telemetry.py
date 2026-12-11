"""Windowed server gauges and cumulative vLLM Prometheus counters."""

import itertools
import math
import statistics as st


def prom(text):
    from prometheus_client.parser import text_string_to_metric_families

    counters = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = sample.name.removeprefix("vllm:")
            if (
                not math.isfinite(sample.value)
                or not sample.name.startswith("vllm:")
                or key.endswith("_created")
            ):
                continue
            if "le" in sample.labels:
                key += "_le_" + sample.labels["le"]
            counters[key] = counters.get(key, 0) + sample.value
    return counters


def server_metrics(row, before, after):
    def delta(k):
        if k in before and k in after and after[k] >= before[k]:
            return after[k] - before[k]

    for name in ["queue", "prefill", "decode"]:
        base = "request_" + name + "_time_seconds"
        count = delta(base + "_count")
        total = delta(base + "_sum")
        row[name + "_ms"] = (
            1000 * total / count if count and total is not None else None
        )
        row[name + "_n"] = count
        buckets = sorted(
            (float(k.split("_le_")[-1]), delta(k))
            for k in before
            if k.startswith(base + "_bucket_le_")
        )
        for p in [50, 95, 99]:
            if not count:
                continue
            last = prev = 0
            for bound, n in buckets:
                if n is None:
                    continue
                if n >= count * p / 100 and n > prev:
                    if bound != float("inf"):
                        row[f"{name}_p{p}_approx"] = 1000 * (
                            last
                            + (bound - last) * (count * p / 100 - prev) / (n - prev)
                        )
                    break
                last, prev = bound, n
    for k in (
        "num_preemptions",
        "prefix_cache_hits",
        "spec_decode_num_drafts",
        "spec_decode_num_draft_tokens",
        "spec_decode_num_accepted_tokens",
    ):
        row[k] = delta(k + "_total")
    acc = row["spec_decode_num_accepted_tokens"]
    for k, key in [
        ("acceptance", "spec_decode_num_draft_tokens"),
        ("accepted_per_step", "spec_decode_num_drafts"),
    ]:
        row[k] = acc / row[key] if row[key] and acc is not None else None


def join_gpu(row, samples):
    seq = sorted(
        [x for x in samples if row["start"] <= x["time"] <= row["end"]],
        key=lambda a: a["time"],
    )
    for key in (
        "gpu_pct",
        "vram_mib",
        "watts",
        "cpu_pct",
        "ram_gib",
        "kv_pct",
        "running",
        "waiting",
        "temperature_c",
        "clock_mhz",
        "recurrent_slots",
        "dram_active_pct",
    ):
        vals = [x[key] for x in seq if x.get(key) is not None]
        if vals:
            row.update({key: st.mean(vals), key + "_peak": max(vals)})
    row["gpu_samples"] = len(seq)
    if len(seq) < 2 or seq[-1]["time"] - seq[0]["time"] < 0.8 * row["seconds_measured"]:
        row["flags"].append("incomplete power sampling")
        return
    if all(x.get("watts") is not None for x in seq):
        joules = sum(
            (a["watts"] + b["watts"]) * 0.5 * (b["time"] - a["time"])
            for a, b in itertools.pairwise(seq)
        )
        joules += seq[0]["watts"] * (seq[0]["time"] - row["start"]) + seq[-1][
            "watts"
        ] * (row["end"] - seq[-1]["time"])
        if joules > 0 and row["output_tps"]:
            row["joules"] = joules
            row["tokens_joule"] = row["output_tps"] * row["seconds_measured"] / joules
            row["kwh_m_output"] = 1 / (3.6 * row["tokens_joule"])
