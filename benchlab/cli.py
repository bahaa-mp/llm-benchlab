"""Run from the repository root using uv run bench."""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

from .core import ROOT, budget, load, server_args, write
from .data import natural
from .report import compare, report


def safe(s):
    if not re.fullmatch("[A-Za-z0-9_-]+", s):
        raise ValueError("Invalid run ID")
    return Path("runs") / s


def snapshot(c, folder):
    data = {**c, "dataset": {k: v for k, v in c["dataset"].items() if k != "prompts"}}
    data.pop("expected_account", None)
    write(folder / "manifest.json", data)


def plan(c):
    return {
        "budget": budget(c),
        "hardware": c["hardware"],
        "model": c["model"]["id"],
        "revision": c["model"]["revision"],
        "engine": c["engine"],
        "dataset": natural(c)["source"],
        "profiles": c["workloads"],
        "concurrency": c["concurrency"],
        "launches": {
            k: server_args(c, k)
            for k in (
                ["A"]
                if c.get("smoke")
                else ["A", "B"]
                + (["C"] if c["mtp"] else [])
                + (["L"] if c["long_probe"] else [])
            )
        },
        "policy": "C and L inherit the matched-load winner. Plan shows A as a placeholder. Prices are estimates until live preflight.",
    }


def run(args):
    if args.cmd == "extend":
        from .extension import request_extension

        print(request_extension(safe(args.run_id), args.hours, args.budget_usd))
        return
    if args.cmd == "roofline":
        from .roofline import roofline

        print(roofline(safe(args.run_id), args))
        return
    if args.cmd == "recover":
        from .aws import Remote, session

        folder = safe(args.run_id)
        c = json.loads((folder / "manifest.json").read_text())
        if c["rid"] != args.run_id or c.get("simulated"):
            raise ValueError("Expected an AWS run manifest")
        Remote(c, session(c, args.profile), folder).collect(include_raw=args.raw)
        print(report(folder))
        return
    if args.cmd == "report":
        print(report(safe(args.run_id)))
        return
    if args.cmd == "compare":
        if len(set(args.runs)) < 2:
            raise ValueError("Select at least two distinct run IDs")
        print(
            compare(
                [safe(s) for s in args.runs], safe("compare-" + "-".join(args.runs))
            )
        )
        return
    c = load(args.experiment, args.budget_usd, args.pack)
    if args.az:
        c["az"] = args.az
    if getattr(args, "budget_from", None):
        earlier = json.loads((safe(args.budget_from) / "manifest.json").read_text())
        if (
            earlier.get("simulated")
            or not earlier.get("failure")
            or earlier.get("cleanup") != "stack deletion verified"
            or earlier.get("rid") != args.budget_from
            or earlier["hardware"]["server"] != c["hardware"]["server"]
            or earlier["hardware"]["region"] != c["hardware"]["region"]
            or earlier["hardware"]["client"] != c["hardware"]["client"]
            or earlier["limits"] != c["limits"]
        ):
            raise ValueError(
                "Budget continuation requires a failed, cleaned-up matching deployment"
            )
        c["budget_started"] = earlier.get("budget_started", earlier["started"])
        c["retry_of"] = earlier["rid"]
    if args.expected_account:
        if not re.fullmatch(r"[0-9]{12}", args.expected_account):
            raise ValueError("Expected a 12-digit AWS account ID")
        c["expected_account"] = args.expected_account
    if args.engine:
        c["engine"] = args.engine
    if c["engine"] == "guidellm":
        c["mtp"] = False
    if args.cmd == "prepare-data":
        from .speed import prepare

        prepare(c)
        return
    if args.cmd == "plan":
        print(json.dumps(plan(c), indent=2))
        return
    if args.cmd == "synth":
        from .infra import offline

        write("cdk.out/bench.template.json", offline(c))
        print("cdk.out/bench.template.json")
        return
    from .aws import Remote, preflight

    if args.cmd == "doctor":
        preflight(c, args.profile)
        print("PASS", budget(c))
        return
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    c["rid"] = (
        ("demo-" if args.cmd == "demo" else "bench-")
        + stamp
        + "-"
        + uuid.uuid4().hex[:6]
    )
    c["source_sha256"] = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted((ROOT / "benchlab").glob("*.py")))
    ).hexdigest()
    c["engine_version"] = {"aiperf": "0.14.0", "guidellm": "0.8.1"}[c["engine"]]
    folder = safe(c["rid"])
    if args.cmd == "demo":
        from .demo import simulate

        print("SIMULATION ONLY", folder, flush=True)
        simulate(c, folder)
        print(report(folder))
        return
    s = preflight(c, args.profile)
    c.pop("expected_account", None)
    print("Launching", c["rid"], budget(c), flush=True)
    snapshot(c, folder)
    runner = Remote(c, s, folder)
    try:
        runner.execute()
    except BaseException as ex:
        c["failure"] = str(ex)[:1200]
        raise
    finally:
        if c.get("started"):
            c["elapsed_upper_estimate_usd"] = (
                (time.time() - c["started"]) * budget(c)["pair_per_hour"] / 3600
            )
        snapshot(c, folder)
        if c.get("bucket"):
            try:
                runner.s3.upload_file(
                    str(folder / "manifest.json"),
                    c["bucket"],
                    c["rid"] + "/manifest.json",
                )
            except Exception as error:  # noqa: BLE001 - offline report remains usable
                print(
                    "Manifest kept locally, S3 upload failed:", error, file=sys.stderr
                )
        if (folder / "points.json").exists() or list(
            folder.glob("artifacts/*/points/*/summary.json")
        ):
            print(report(folder))


def main():
    p = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["doctor", "plan", "synth", "run", "demo", "prepare-data"]:
        q = sub.add_parser(name)
        q.add_argument("--experiment", default="qwen4-rtx6000")
        q.add_argument("--pack")
        q.add_argument(
            "--az", help="Choose a shared Availability Zone in the configured region"
        )
        if name == "run":
            q.add_argument(
                "--budget-from",
                help="Use the original clock from a failed, cleaned-up deployment",
            )
        q.add_argument(
            "--expected-account",
            default=os.environ.get("BENCH_AWS_ACCOUNT"),
            help="Reject any other AWS account before provisioning",
        )
        q.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
        q.add_argument("--budget-usd", type=float)
        q.add_argument("--engine", choices=["aiperf", "guidellm"])
    roof = sub.add_parser("roofline")
    for flag in ["run-id", "counters", "precision", "conditions"]:
        roof.add_argument("--" + flag, required=True)
    for flag in ["peak-tflops", "peak-gbs"]:
        roof.add_argument("--" + flag, type=float, required=True)
    ext = sub.add_parser(
        "extend",
        help="Increase an active pilot budget on the same instances at a B measurement boundary",
    )
    ext.add_argument("--run-id", required=True)
    ext.add_argument("--hours", type=int, choices=[3], required=True)
    ext.add_argument("--budget-usd", type=float, required=True)
    recover = sub.add_parser("recover")
    recover.add_argument("--run-id", required=True)
    recover.add_argument("--raw", action="store_true")
    recover.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
    sub.add_parser("report").add_argument("--run-id", required=True)
    sub.add_parser("compare").add_argument("--runs", nargs="+", required=True)
    args = p.parse_args()
    try:
        run(args)
    except Exception as e:  # noqa: BLE001 - CLI boundary, return a failing exit code
        print(f"bench {args.cmd} stopped: {e}", file=sys.stderr)
        return 1
    return 0
