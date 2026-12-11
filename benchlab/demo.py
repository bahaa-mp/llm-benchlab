"""Deterministic fabricated requests for testing reports. No performance claims."""

import random

from .core import budget, schedule, write
from .metrics import summarize


class Demo:
    def __init__(self, c, folder):
        self.c = c
        self.folder = folder
        self.t = 0
        self.rng = random.Random(c["seed"])

    def start(self, label, winner):
        self.t += 180
        self.winner = winner

    def save(self, rows):
        write(self.folder / "points.json", rows)

    def point(self, j):
        self.t += j["seconds"] + 8
        n = j["concurrency"]
        b = j["config"] == "B" or (j["config"] == "C" and self.winner == "B")
        mtp = j["config"] == "C"
        factor = (
            (1.32 if mtp else 1)
            * (1.08 if b else 1)
            * (0.93 if j["placement"] == "local" else 1)
        )
        k = 36 if j["isl"] < 8000 else 12 if j["isl"] < 30000 else 5
        inp = j["isl"] or 300
        tp = 7 * max(1, n / k) / factor
        tt = (25 + inp * 0.05) * (1 + n / k * 0.9) * (0.8 if b else 1)
        records = []
        lanes = [0.0] * n
        for i in range(max(n * 2, 110 if not j["category"] else 32)):
            out = j["osl"] if j["isl"] else self.rng.randint(25, j["osl"])
            start = lanes[i % n]
            first = tt * self.rng.uniform(0.84, 1.2)
            gaps = [tp * self.rng.uniform(0.6, 1.4) for _ in range(20)]
            end = first + (out - 1) * sum(gaps) / len(gaps)
            lanes[i % n] = start + end / 1000
            records.append(
                {
                    "start": start,
                    "end": lanes[i % n],
                    "inp": inp,
                    "out": out,
                    "ttft": first,
                    "e2el": end,
                    "gaps": gaps,
                    "reason": False,
                    "cache": 0,
                    "error": "",
                }
            )
        v = summarize(records, j, self.c)
        v.update(
            gpu_pct=min(97, 25 + 68 * n / k),
            kv_pct_peak=min(99, 2 + n * inp / 14000),
            waiting_peak=max(0, n - k),
            tokens_joule=v["output_tps"] / 350,
            acceptance=(0.71 if j["category"] == "coding" else 0.52) if mtp else None,
        )
        return v


def simulate(c, folder):
    c.update(simulated=True, version="demo", dataset={"source": "simulated test data"})
    d = Demo(c, folder)
    c["schedule"] = schedule(c, d, budget(c)["stop_work_seconds"], lambda: d.t)
    write(folder / "manifest.json", c)
