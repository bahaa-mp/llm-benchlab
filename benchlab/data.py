"""Seeded fixed-size and natural prompts. Source text stays out of public reports."""

import hashlib
import json
import os
import random
from pathlib import Path

CATEGORIES = {
    "coding": "coding",
    "dialogue": "dialogue",
    "roleplay": "dialogue",
    "summarization": "summarization",
}


def natural(c):
    seed = c["seed"]
    n = c["workloads"]["real_count"]
    pools = {k: [] for k in c["workloads"]["real"]}
    filename = Path(os.getenv("SPEED_BENCH_FILE", "datasets/speed-bench.jsonl"))
    if filename.is_file():
        for line in filename.read_text().splitlines():
            r = json.loads(line)
            cat = CATEGORIES.get(r["category"].lower())
            if cat not in pools:
                continue
            msg = next(
                (m["content"] for m in r["messages"] if m["role"] == "user"), None
            )
            if (
                isinstance(msg, str)
                and msg.strip()
                and "FULL BENCHMARK DATA SHOULD" not in msg
            ):
                pools[cat].append(msg)
    if all(len(set(v)) >= n for v in pools.values()):
        source = (
            "SPEED-Bench qualitative, first user turn"
            if filename == Path("datasets/speed-bench.jsonl")
            and filename.with_suffix(".sources.json").is_file()
            else "User-supplied text, first user turn"
        )
        pools = {
            k: random.Random(seed).sample(sorted(set(v)), n) for k, v in pools.items()
        }
    else:
        source = "Original CC0 fixtures (SPEED-Bench unavailable or incomplete)"
        from .fixtures import fixtures

        pools = fixtures(n, seed)
    return {
        "source": source,
        "sha256": hashlib.sha256(
            json.dumps(pools, sort_keys=True).encode()
        ).hexdigest(),
        "prompts": pools,
    }


def prompts(c, j, count, token_count):
    if j["category"]:
        return c["dataset"]["prompts"][j["category"]]
    rng = random.Random(c["seed"] + j["isl"] + j["concurrency"])

    # Space-delimited single letters avoid accidental BPE merges. Calibrate against vLLM's chat template.
    def text(k):
        return "".join(rng.choices(letters, k=k))

    letters = [" " + chr(i) for i in range(97, 123)]
    size = j["isl"]
    for _ in range(4):
        delta = j["isl"] - token_count(text(size))
        if not delta:
            break
        size += delta
    else:
        raise ValueError("Could not calibrate prompt length")
    if size < 16:
        raise ValueError("Prompt too short for template")
    shared = c.get("shared_tokens", 0)
    prefix = text(shared)
    if shared >= size - 8:
        raise ValueError("No room for unique suffix")
    return (prefix + text(size - shared) for _ in range(count))
