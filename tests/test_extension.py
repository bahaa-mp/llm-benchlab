import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from benchlab.core import budget, load
from benchlab.extension import (
    anchors,
    extend_budget,
    extend_watchdogs,
    watchdog_request,
)


def test_shared_budget_origin_and_default_watchdog():
    c = load()
    c.update(started=120, budget_started=100, deadline=6100)
    assert budget(c)["terminate_seconds"] == 7200
    assert extend_budget(c, 3, 15, lambda: 4000) == 10900
    assert c["deadline"] == 9700 and budget(c)["max_compute_usd"] + 1.25 <= 15
    with pytest.raises(ValueError):
        extend_budget(c, 3, 21, lambda: 4000)


def test_watchdog_extension_keeps_both_instance_targets():
    target = {
        "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
        "Input": json.dumps({"InstanceIds": ["i-a", "i-b"]}),
        "RoleArn": "role",
    }
    old = {
        "Name": "watch",
        "GroupName": "default",
        "State": "ENABLED",
        "FlexibleTimeWindow": {"Mode": "OFF"},
        "Target": target,
        "ScheduleExpression": "at(2026-01-01T00:00:00)",
    }
    change = watchdog_request(old, ["i-b", "i-a"], 1796833564)
    assert (
        change["Target"] == target
        and change["ScheduleExpression"] != old["ScheduleExpression"]
    )
    with pytest.raises(ValueError):
        watchdog_request(old, ["i-a", "i-c"], 1796833564)
    c = load()
    c.update(rid="test", started=120, deadline=6000)
    hard = extend_budget(c, 3, 15, lambda: 500)
    r = SimpleNamespace(
        c=c,
        cf=MagicMock(),
        ssm_run=MagicMock(return_value="active\n"),
        s=MagicMock(),
        outputs={"ServerId": "i-a", "ClientId": "i-b"},
    )
    api = r.s.client.return_value
    api.get_schedule.side_effect = [old, watchdog_request(old, ["i-a", "i-b"], hard)]
    r.cf.describe_stack_resource.return_value = {
        "StackResourceDetail": {"PhysicalResourceId": "watch"}
    }
    event = extend_watchdogs(r, hard)
    assert event["same_instance_targets"] and api.update_schedule.call_count == 1
    scripts = [x.args[1] for x in r.ssm_run.call_args_list]
    assert len(scripts) == 4 and all(
        "systemctl stop bench-off.timer" not in x for x in scripts[:2]
    )
    assert all(
        "systemctl is-active --quiet bench-off-extended.timer" in x for x in scripts[2:]
    )


def test_anchor_pairs_ignore_unattained_load_and_cancellation():
    rr = []
    for label in ("A", "B"):
        for n in (1, 4, 16, 64, 256):
            rr.append(
                {
                    "config": label,
                    "isl": 1024,
                    "osl": 256,
                    "kind": "screen",
                    "placement": "external",
                    "valid": n != 256,
                    "concurrency": n,
                    "attainment": 1 if n < 16 else 0.4,
                    "goodput": 10 if n == 16 else 1,
                    "output_tps": n * 10,
                    "observed_concurrency": n if n < 64 else 8,
                }
            )
    assert anchors(rr, [1024, 256]) == [4, 16]


def test_saved_window_requests_cooperative_handoff(tmp_path):
    from benchlab.aws import ExtendAtCheckpoint, Remote
    from benchlab.core import write

    c = load()
    c.update(rid="test", bucket="test")
    r = Remote(c, MagicMock(), tmp_path)
    write(tmp_path / "extension-request.json", {"rid": "test"})
    r.label = "A"
    r.save([{"seq": 0}])
    r.label = "B"
    with pytest.raises(ExtendAtCheckpoint):
        r.save([{"seq": 0}, {"seq": 1}])
    c["extension"] = {"authorized_hours": 3}
    r.save([{"seq": 0}, {"seq": 1}])
    assert len(json.loads((tmp_path / "points.json").read_text())) == 2


def test_queued_validation_is_serial_scoped_and_idempotent(tmp_path, monkeypatch):
    from benchlab import worker
    from benchlab.core import write

    monkeypatch.chdir(tmp_path)
    c = load()
    c.update(rid="test", deadline=9999999999)
    monkeypatch.setattr(worker, "cfg", c, raising=False)
    monkeypatch.setattr(worker, "role", "client", raising=False)
    seen = []

    def measure(job, url):
        assert url == "private"
        seen.append(job["seq"])
        print('{"valid":true}')

    monkeypatch.setattr(worker, "point", measure)
    monkeypatch.setattr(worker, "upload", lambda *a: None)
    j = {
        "config": "A",
        "isl": 1024,
        "osl": 256,
        "kind": "repeat",
        "concurrency": 4,
        "category": None,
        "placement": "external",
        "seconds": 50,
    }
    plan = {
        "rid": "test",
        "blocks": [
            {
                "id": 1,
                "when": {"config": "A", "kind": "repeat"},
                "jobs": [{"seq": 8000, "concurrency": 32}],
            }
        ],
    }
    write("validation-queue.json", plan)
    worker.local_validation_queue({**j, "config": "B"}, "private")
    worker.local_validation_queue(j, "private")
    worker.local_validation_queue(j, "private")
    assert seen == [8000]


def test_continuation_preserves_points_and_repeats_matched_loads(tmp_path):
    from benchlab.demo import Demo
    from benchlab.extension import continue_b

    cfg = load()
    cfg["workloads"].update(
        primary=[[1024, 256]], secondary=[], real_concurrency=[1], real=["coding"]
    )
    cfg.update(
        concurrency=[1, 4, 16],
        mtp=False,
        long_probe=False,
        placement_test=False,
        deadline=15000,
    )
    d = Demo(cfg, tmp_path)
    old = []
    d.start("A", "A")
    for n in cfg["concurrency"]:
        j = {
            "config": "A",
            "isl": 1024,
            "osl": 256,
            "concurrency": n,
            "kind": "screen",
            "category": None,
            "placement": "external",
            "seconds": 20,
            "seq": len(old),
        }
        old.append({**j, **d.point(j)})
    d.start("B", "A")
    j = {**j, "config": "B", "concurrency": 1, "seq": len(old)}
    old.append({**j, **d.point(j)})
    saved = list(old)
    result = continue_b(cfg, d, old, lambda: d.t)
    assert old[: len(saved)] == saved and [r["seq"] for r in old] == list(
        range(len(old))
    )
    assert result["points"] == len(old)
    a = [r["concurrency"] for r in old if r["kind"] == "repeat" and r["config"] == "A"]
    b = [r["concurrency"] for r in old if r["kind"] == "repeat" and r["config"] == "B"]
    assert a and sorted(a) == sorted(b)
