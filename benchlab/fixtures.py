"""Original CC0-1.0 smoke fixtures. Never represent these as SPEED-Bench samples."""

import random


def fixtures(n, seed):
    rng = random.Random(seed)
    out = {"coding": [], "dialogue": [], "summarization": []}
    for i in range(n):
        a, b = sorted(rng.sample(range(10, 900), 2))
        lang = ["JavaScript", "Rust", "Python", "Go"][i % 4]
        city = ["Osaka", "Bristol", "Sydney", "Dublin", "Seattle", "Berlin"][i % 6]
        unit = ["delivery time", "response time", "job duration", "queue length"][i % 4]
        out["coding"].append(
            f"Write a {lang} function that reads a list of timestamped events and returns a rolling count for the last {a} seconds. Bound the buffer to {b} elements. Include tests for duplicate timestamps."
        )
        out["dialogue"].append(
            f"I run a shop in {city}. We fill {b} orders a week, but {a} currently need manual handling. Act as a practical operations adviser. Ask one clarifying question and give two possible next steps."
        )
        out["summarization"].append(
            f"Summarize this incident for a customer in three short sentences. The {city} team saw median {unit} rise from {a} to {b} after a configuration change. No records were lost. Two engineers reverted the change and confirmed recovery at noon. Monitoring continues through Friday."
        )
    return out
