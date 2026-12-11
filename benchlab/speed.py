"""Reconstruct only the three public, first-turn subsets used by the pilot.

Use the source revisions recorded by NVIDIA SPEED-Bench v1.1. Never follow
a URL from a dataset row. Leave all source material in ignored local files.
"""

import hashlib
import json
import re
import shutil
import ssl
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from .core import write
from .data import natural

BASE = "https://huggingface.co/datasets/"
SB = "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
CNN = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"
ROLE = "a57ed54f9613921e4a5f1b63601a558cd5acf971"
PREFIX = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\n"
SOURCES = {
    "speed.parquet": f"nvidia/SPEED-Bench/resolve/{SB}/qualitative/test-00000-of-00001.parquet",
    "articles.parquet": f"abisee/cnn_dailymail/resolve/{CNN}/3.0.0/test-00000-of-00001.parquet",
    "profiles.json": f"ZenMoore/RoleBench/resolve/{ROLE}/profiles-eng/desc.json",
    **{
        key
        + ".jsonl": f"ZenMoore/RoleBench/resolve/{ROLE}/rolebench-eng/{key}/role_specific/test.jsonl"
        for key in ("role-generalization", "instruction-generalization")
    },
}


def prepare(c):
    cache = Path(".cache") / SB
    cache.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(
        cafile="/etc/ssl/cert.pem" if sys.platform == "darwin" else None
    )

    def download(name):
        dest = cache / name
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            with (
                urllib.request.urlopen(
                    BASE + SOURCES[name], timeout=45, context=context
                ) as response,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            tmp.replace(dest)
        return name, hashlib.sha256(dest.read_bytes()).hexdigest()

    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(download, SOURCES))
    if (
        hashes["speed.parquet"]
        != "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb"
    ):
        raise ValueError("Unexpected SPEED-Bench dataset digest")
    articles = {
        r["id"]: r["article"]
        for r in pq.read_table(
            cache / "articles.parquet", columns=["id", "article"]
        ).to_pylist()
    }
    profiles = json.loads((cache / "profiles.json").read_text())
    if isinstance(profiles, list):
        profiles = profiles[0]
    roles = {
        p.stem: [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        for p in cache.glob("*.jsonl")
    }
    rows = []
    for r in pq.read_table(cache / "speed.parquet").to_pylist():
        cat = r["category"]
        if cat not in ("coding", "roleplay", "summarization"):
            continue
        text = r["turns"][0]
        key = r["src_id"]
        if text.startswith(PREFIX):
            template = text.removeprefix(PREFIX)
            if cat == "summarization" and CNN in r["source"]:
                text = template.format(article=articles[key])
            elif cat == "roleplay" and ROLE in r["source"]:
                first = roles[key.split("_")[1]][int(re.search(r"_(\d+)", key)[1])]
                who = first["role"]
                description = profiles[who]
                if isinstance(description, list):
                    description = description[0]
                text = (
                    template.format(
                        role_name=who, role_description_and_catchphrases=description
                    )
                    + "\n"
                    + first["question"]
                )
            else:
                continue
        if not text.strip() or text.startswith("FULL BENCHMARK DATA"):
            continue
        rows.append(
            {
                "question_id": r["question_id"],
                "category": cat,
                "messages": [{"role": "user", "content": text}],
            }
        )
    dest = Path("datasets/speed-bench.jsonl")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and not dest.with_suffix(".sources.json").exists():
        raise FileExistsError("Refusing to replace a user-supplied dataset")
    tmp = dest.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(dest)
    write(
        dest.with_suffix(".sources.json"),
        {"files": SOURCES, "sha256": hashes, "records": len(rows)},
    )
    d = natural(c)
    print(d["source"], d["sha256"], {k: len(v) for k, v in d["prompts"].items()})
