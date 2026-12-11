"""Bounded continuation of an existing A/B experiment on the same two instances."""

import datetime as dt
import json
import time

from .core import budget, choose, knee, write


def extend_budget(c, hours, dollars, now=time.time):
    if hours != 3 or not 0 < dollars <= 20:
        raise ValueError(
            "The supported extended pilot is three hours and at most USD 20"
        )
    origin = c.get("budget_started", c["started"])
    c["extension"] = {
        "authorized_hours": hours,
        "authorized_usd": dollars,
        "original_deadline": c["deadline"],
        "set_at": now(),
    }
    c["limits"].update(
        budget=dollars, target_minutes=170, watchdog_minutes=180, cleanup_minutes=10
    )
    lim = budget(c)
    c["deadline"] = origin + lim["stop_work_seconds"]
    hard = origin + lim["terminate_seconds"]
    if now() + 900 > c["deadline"] or hard > origin + 3 * 3600:
        raise ValueError("Insufficient time or inconsistent extended clock")
    return hard


def watchdog_request(current, ids, hard):
    target = current["Target"]
    if (
        current["State"] != "ENABLED"
        or not current["ScheduleExpression"].startswith("at(")
        or target["Arn"] != "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances"
        or set(json.loads(target["Input"])["InstanceIds"]) != set(ids)
        or len(set(ids)) != 2
    ):
        raise ValueError("Existing watchdog does not target the two active instances")
    args = {
        k: v
        for k, v in current.items()
        if k
        in {
            "Name",
            "GroupName",
            "Description",
            "FlexibleTimeWindow",
            "ScheduleExpressionTimezone",
            "Target",
            "State",
            "KmsKeyArn",
            "ActionAfterCompletion",
            "StartDate",
            "EndDate",
        }
    }
    at = dt.datetime.fromtimestamp(hard - 75, dt.UTC).strftime("%Y-%m-%dT%H:%M:%S")
    args.update(ScheduleExpression=f"at({at})", ScheduleExpressionTimezone="UTC")
    return args


def anchors(rows, profile):
    """Select identical loads for repeat windows on both schedulers."""
    by = {
        k: {
            r["concurrency"]: r
            for r in rows
            if r["valid"]
            and r["config"] == k
            and r["kind"] == "screen"
            and r["placement"] == "external"
            and (r["isl"], r["osl"]) == tuple(profile)
        }
        for k in ("A", "B")
    }
    shared = sorted(set(by["A"]) & set(by["B"]))
    if not shared:
        return [1]

    def both(n, metric):
        return min(by[k][n][metric] for k in by)

    qualified = [
        n
        for n in shared
        if both(n, "attainment") >= 0.95 and both(n, "observed_concurrency") >= 0.90 * n
    ]
    responsive = max(qualified, default=shared[0])
    good = max(shared, key=lambda n: (both(n, "goodput"), -n))
    full = [n for n in shared if both(n, "observed_concurrency") >= 0.90 * n] or shared
    speed = max(full, key=lambda n: both(n, "output_tps"))
    individual = [max(shared, key=lambda n: by[k][n]["goodput"]) for k in ("A", "B")]
    return list(dict.fromkeys((responsive, good, speed, *individual)))


def continue_b(c, runner, rows, now=time.time):
    """Continue warm B, validate B/A at matched loads, then test MTP and the optional probe."""
    w = c["workloads"]
    timing = c["timing"]
    skipped = []
    starts = []
    seq = max(r["seq"] for r in rows) + 1

    def left():
        return c["deadline"] - now()

    def launch(label, winner, reserve):
        if left() < max(timing["restart"], max(starts, default=0)) + reserve:
            skipped.append(["start", label])
            return False
        t = now()
        runner.start(label, winner)
        starts.append(now() - t)
        return True

    def measure(
        label, p, n, kind="screen", cat=None, place="external", reserve=0, needed=1
    ):
        nonlocal seq
        prior = [
            r
            for r in rows
            if (
                r["config"],
                r["isl"],
                r["osl"],
                r["concurrency"],
                r["category"],
                r["placement"],
                r["kind"],
            )
            == (label, *p, n, cat, place, kind)
        ]
        if len(prior) >= needed:
            return prior[-1]
        seconds = timing["validate"] if kind == "repeat" else timing["screen"]
        if left() < reserve + seconds + timing["overhead"]:
            skipped.append([label, *p, n, kind, cat, place])
            return None
        j = {
            "config": label,
            "isl": p[0],
            "osl": p[1],
            "concurrency": n,
            "kind": kind,
            "category": cat,
            "placement": place,
            "seconds": seconds,
            "seq": seq,
        }
        row = {**j, **runner.point(j)}
        rows.append(row)
        seq += 1
        runner.save(rows)
        return row

    def sweep(label, p, reserve):
        loads = c["long_concurrency"] if p[0] >= 32768 else c["concurrency"]
        points = []
        for n in loads:
            r = measure(label, p, n, reserve=reserve)
            if not r or not r["valid"]:
                break
            points.append((n, r["output_tps"]))
            if (
                len(points) >= 6
                and knee(points)
                and points[-1][1] <= 1.04 * points[-2][1]
            ):
                break
        k = knee(points)
        if k:
            i = next(i for i, x in enumerate(points) if x[0] == k)
            for a, b in ((points[i - 1][0], k), (k, points[i + 1][0])):
                if b - a > 1:
                    measure(label, p, (a + b) // 2, reserve=reserve)
        elif points and points[-1][0] == 256 and points[-1][1] > 1.05 * points[-2][1]:
            measure(label, p, 512, reserve=reserve)

    def real(label, reserve):
        for n in w["real_concurrency"]:
            for cat in w["real"]:
                measure(label, (0, w["real_cap"]), n, "natural", cat, reserve=reserve)

    for p in w["primary"]:
        sweep("B", p, 1650)
    real("B", 1500)
    best = choose(rows)
    selected = [anchors(rows, p) for p in w["primary"]]

    def repeats(label, reserve):
        for i, p in enumerate(w["primary"]):
            ns = (
                selected[i]
                if i == 0
                else list(dict.fromkeys((selected[i][0], selected[i][-1])))
            )
            for rep in (1, 2) if i == 0 else (1,):
                for n in ns:
                    measure(label, p, n, "repeat", reserve=reserve, needed=rep)

    repeats("B", 1400)
    if launch("A", "A", 1100):
        for primary in w["primary"]:
            sweep("A", primary, 1250)
        repeats("A", 950)
        p = w["primary"][0]
        valid = [
            r
            for r in rows
            if r["valid"]
            and (r["isl"], r["osl"]) == tuple(p)
            and r["config"] == "A"
            and r["kind"] == "screen"
        ]
        if valid:
            loads = {1, max(r["concurrency"] for r in valid)}
            k = knee([(r["concurrency"], r["output_tps"]) for r in valid])
            if k:
                loads.add(k)
            for n in sorted(loads):
                measure("A", p, n, "placement", place="local", reserve=850)
        for p in w["secondary"]:
            sweep("A", p, 1050)
    paired = any(r["config"] == best and r["category"] and r["valid"] for r in rows)
    if c["mtp"] and paired and launch("C", best, 400):
        real("C", 0)
        sweep("C", w["primary"][0], 0)
    if c["long_probe"] and launch("L", best, 120):
        measure("L", w["probe"], 1, "probe")
    result = {
        "selected": best,
        "startup_seconds_after_handoff": starts,
        "skipped": skipped,
        "points": len(rows),
        "validation_loads": selected,
    }
    write(runner.folder / "extension-summary.json", result)
    return result


def extend_watchdogs(runner, hard):
    """Install the additional host timers before changing the cloud watchdog.

    Both earlier host timers remain active until Scheduler confirms the same
    instance targets and new cutoff. CloudFormation still owns the schedule.
    """
    from concurrent.futures import ThreadPoolExecutor

    c = runner.c
    rid = c["rid"]
    ids = [runner.outputs["ServerId"], runner.outputs["ClientId"]]
    detail = runner.cf.describe_stack_resource(
        StackName=rid, LogicalResourceId="Watchdog"
    )["StackResourceDetail"]
    name = detail["PhysicalResourceId"].split("/")[-1]
    api = runner.s.client("scheduler")
    current = api.get_schedule(Name=name, GroupName="default")
    change = watchdog_request(current, ids, hard)
    roles = ("server", "client")

    def every(cmd):
        with ThreadPoolExecutor(2) as pool:
            fs = [pool.submit(runner.ssm_run, role, cmd) for role in roles]
            return [f.result().strip() for f in fs]

    timers = every(f"""set -eu
systemctl is-active bench-off.timer
left=$(({int(hard) - 90} - $(date +%s)))
test "$left" -gt 120
systemd-run --unit=bench-off-extended --on-active="${{left}}s" --timer-property=AccuracySec=1s /usr/sbin/poweroff
systemctl is-active bench-off-extended.timer
systemctl show bench-off-extended.timer --property=NextElapseUSecMonotonic
""")
    api.update_schedule(**change)
    verified = api.get_schedule(Name=name, GroupName="default")
    if (
        verified["ScheduleExpression"] != change["ScheduleExpression"]
        or verified["Target"] != current["Target"]
        or verified["State"] != "ENABLED"
    ):
        raise RuntimeError("Updated AWS watchdog failed verification")
    config_patch = json.dumps(
        {"deadline": c["deadline"], "limits": c["limits"], "extension": c["extension"]},
        allow_nan=False,
    )
    result = every(f"""set -eu
cd /opt/bench
env/bin/python - <<'PATCH_CONFIG'
import json,os
from pathlib import Path
p=Path("config.json"); c=json.loads(p.read_text())
assert c["rid"]=={rid!r}
c.update(json.loads({config_patch!r}))
tmp=Path("config.extend.tmp");tmp.write_text(json.dumps(c));os.replace(tmp,p)
PATCH_CONFIG
systemctl is-active --quiet bench-off-extended.timer
systemctl stop bench-off.timer
systemctl is-active bench-off-extended.timer
""")
    return {
        "old_schedule": current["ScheduleExpression"],
        "new_schedule": verified["ScheduleExpression"],
        "same_instance_targets": True,
        "host_timers": timers,
        "host_timer_checks": result,
        "expires": hard,
    }


def checkpoint_rows(runner):
    """Recover the last in-flight window and audit every prior phase from S3."""
    import re
    from concurrent.futures import ThreadPoolExecutor

    from .metrics import audit_aiperf

    c = runner.c
    prefix = c["rid"] + "/"
    folder = runner.folder
    pattern = re.compile(
        r"(server|client)/points/([0-9]{4,})/(summary\.json|client\.log)"
    )
    keys = [
        obj["Key"]
        for page in runner.s3.get_paginator("list_objects_v2").paginate(
            Bucket=c["bucket"], Prefix=prefix
        )
        for obj in page.get("Contents", [])
        if pattern.fullmatch(obj["Key"].removeprefix(prefix))
    ]

    def get(key):
        p = folder / "artifacts" / key.removeprefix(prefix)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            runner.s3.download_file(c["bucket"], key, str(p))

    with ThreadPoolExecutor(10) as pool:
        list(pool.map(get, keys))
    rows = {r["seq"]: r for r in json.loads((folder / "points.json").read_text())}
    for p in folder.glob("artifacts/*/points/*/summary.json"):
        r = json.loads(p.read_text())
        log = p.with_name("client.log")
        if c["engine"] == "aiperf" and not r.get("phase_audited"):
            if not log.is_file():
                raise ValueError("Missing phase log at handoff")
            audit_aiperf(r, log.read_text(errors="replace"))
        rows[r["seq"]] = r
    out = sorted(rows.values(), key=lambda r: r["seq"])
    if [r["seq"] for r in out] != list(range(len(out))) or out[-1]["config"] != "B":
        raise ValueError(
            "Continuation requires a contiguous checkpoint in configuration B"
        )
    runner.save(out)
    return out


def request_extension(folder, hours, usd):
    """Queue a local change which only the active controller for this run can adopt."""
    c = json.loads((folder / "manifest.json").read_text())
    if (
        c.get("simulated")
        or c.get("ended")
        or c.get("cleanup")
        or c.get("rid") != folder.name
    ):
        raise ValueError("An active hardware run is required")
    if c.get("extension", {}).get("proof"):
        return "Already extended on the same instances."
    points = folder / "points.json"
    if points.exists() and any(
        r["config"] in ("C", "L") for r in json.loads(points.read_text())
    ):
        raise ValueError(
            "The base scheduler has completed. This continuation must be requested during A or B."
        )
    if not c.get("started") or not c.get("bucket"):
        raise ValueError(
            "Await stack creation and the running manifest before requesting continuation."
        )
    extend_budget(c, hours, usd)
    write(
        folder / "extension-request.json",
        {
            "rid": folder.name,
            "hours": hours,
            "budget_usd": usd,
            "requested_at": time.time(),
        },
    )
    return "Queued. The active controller applies this after a completed B window. Check extension-proof.json for confirmation."
