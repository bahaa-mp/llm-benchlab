import json
from unittest.mock import MagicMock

import pytest

from benchlab.aws import Remote, aws_checks, price
from benchlab.core import budget, load, schedule, write
from benchlab.data import natural
from benchlab.demo import Demo
from benchlab.engines import command
from benchlab.roofline import calculate


def product(p):
    return json.dumps(
        {
            "terms": {
                "OnDemand": {
                    "offer": {
                        "priceDimensions": {
                            "hour": {"unit": "Hrs", "pricePerUnit": {"USD": str(p)}}
                        }
                    }
                }
            }
        }
    )


def test_live_pricing_ambiguity():
    api = MagicMock()
    api.get_products.return_value = {"PriceList": [product(4)]}
    assert price(api, "us-east-1", "g7e.4xlarge") == 4
    api.get_products.return_value = {"PriceList": [product(4), product(5)]}
    with pytest.raises(RuntimeError):
        price(api, "us-east-1", "g7e.4xlarge")


def test_quota_before_provisioning():
    s = MagicMock()
    api = s.client.return_value
    api.describe_instance_types.return_value = {
        "InstanceTypes": [
            {
                "InstanceType": "g7e.4xlarge",
                "VCpuInfo": {"DefaultVCpus": 16},
                "InstanceStorageSupported": True,
                "GpuInfo": {"Gpus": [{"Count": 1}], "TotalGpuMemoryInMiB": 96000},
            }
        ]
    }
    api.get_service_quota.return_value = {"Quota": {"Value": 8}}
    with pytest.raises(ValueError, match="vCPUs"):
        aws_checks(load(), s)
    api.create_stack.assert_not_called()


def test_partial_stack_recovery(tmp_path):
    c = load()
    c.update(rid="bench-test", dataset=natural(c), aws={}, bucket="fake")
    s = MagicMock()
    runner = Remote(c, s, tmp_path)
    runner.ready = MagicMock(side_effect=RuntimeError("SSM unavailable"))
    runner.collect = MagicMock()
    runner.cleanup = MagicMock()
    from unittest import mock

    with (
        mock.patch("benchlab.aws.synth", return_value={}),
        pytest.raises(RuntimeError, match="SSM"),
    ):
        runner.execute()
    runner.collect.assert_called_once()
    runner.cleanup.assert_called_once()
    assert c["deadline"] == c["started"] + budget(c)["stop_work_seconds"]


def test_stamp_block(tmp_path):
    cfg = load()
    cfg.update(rid="bench-test", bucket="fake")
    s = MagicMock()
    r = Remote(cfg, s, tmp_path)
    r.s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "bench-test/../../overwrite.json"}]}
    ]
    with pytest.raises(ValueError):
        r.collect()


def test_quality_gate(monkeypatch, tmp_path):
    c = load()
    m = c["model"]
    proof = {
        "model_revision": m["revision"],
        "image": m["image"],
        "baseline_kv": "nvfp4",
        "candidate_kv": "fp8",
        "dataset_revision": "x",
        "runtime_supported": True,
        "baseline_scores": [1.0, 0.8],
        "candidate_scores": [1.0, 0.9],
    }
    path = tmp_path / "quality.json"
    write(path, proof)
    monkeypatch.setenv("BENCH_QUALITY_EVIDENCE", str(path))
    assert load(pack="fp8-kv")["model"]["kv"] == "fp8"
    proof["candidate_scores"] = [0.9, 0.7]
    write(path, proof)
    with pytest.raises(ValueError):
        load(pack="fp8-kv")


def test_roofline():
    p = calculate(
        [
            {
                "stage": "decode",
                "kernel": "test",
                "flops": 1e9,
                "dram_bytes": 1e9,
                "duration_ns": 2e6,
            }
        ],
        10,
        1000,
    )[0]
    assert p["limit"] == "DRAM" and p["efficiency_pct"] == 50
    with pytest.raises(ValueError):
        calculate([], 10, 0)


def test_packs(tmp_path):
    c = load(pack="smoke")
    d = Demo(c, tmp_path)
    assert (
        len(
            schedule(c, d, budget(c)["stop_work_seconds"], lambda: d.t)[
                "startup_seconds"
            ]
        )
        == 1
    )
    cfg = load(pack="shared")
    assert cfg["prefix_cache"] and not cfg["mtp"]
    for engine in ("aiperf", "guidellm"):
        cfg["engine"] = engine
        cmd = command(
            cfg,
            {"isl": 400, "osl": 42, "seconds": 10, "concurrency": 4},
            "http://127.0.0.1:8000",
            tmp_path,
            24,
        )
        assert cmd[0] == engine and "ignore_eos" in " ".join(cmd)


def test_wrong_account_rejected_before_discovery():
    s = MagicMock()
    s.client.return_value.get_caller_identity.return_value = {"Account": "111111111111"}
    c = load()
    c["expected_account"] = "222222222222"
    with pytest.raises(ValueError, match="does not match"):
        aws_checks(c, s)
    s.client.assert_called_once_with("sts")


def test_nonfinite_prometheus_gauges_are_missing():
    from benchlab.telemetry import prom

    assert prom("vllm:bad NaN\nvllm:busy +Inf\nvllm:used 0\n") == {"used": 0}


def test_mtp_pairing_uses_selected_scheduler(tmp_path):
    from benchlab.report import mtp_pairs

    cfg = load()
    d = Demo(cfg, tmp_path)
    j = {
        "category": "coding",
        "kind": "natural",
        "isl": 0,
        "osl": 256,
        "placement": "external",
        "seconds": 20,
        "concurrency": 1,
    }
    rows = []
    for label in ["A", "B", "C"]:
        d.start(label, "B")
        point = {**j, "config": label}
        rows.append({**point, **d.point(point)})
    assert not mtp_pairs([rows[0], rows[2]], "B")
    p = mtp_pairs(rows, "B")[0]
    assert p[2] == "B" and p[-3] == pytest.approx(
        rows[2]["output_tps"] / rows[1]["output_tps"]
    )
    assert p[6] == pytest.approx(rows[2]["out_mean"] - rows[1]["out_mean"])


def test_independent_termination_scope_and_clock():
    import datetime as dt

    from benchlab.infra import synth

    expires = 2000000000
    location = {
        "az": "us-east-1a",
        "server": "ami-0123456789abcdef0",
        "client": "ami-0123456789abcdef1",
    }
    res = synth(load(), "bench-clock", location, expires)["Resources"]
    props = res["Watchdog"]["Properties"]
    clock = dt.datetime.fromisoformat(props["ScheduleExpression"][3:-1]).replace(
        tzinfo=dt.UTC
    )
    assert clock.timestamp() == expires - 75
    assert props["ScheduleExpressionTimezone"] == "UTC"
    target = props["Target"]["Input"]["Fn::Join"][1]
    assert [x["Ref"] for x in target if isinstance(x, dict)] == ["Server", "Client"]
    for machine in ["Server", "Client"]:
        script = res[machine]["Properties"]["UserData"]["Fn::Base64"]
        assert str(expires - 90) in script and "|| poweroff" in script
    policy = res["WatchdogRole"]["Properties"]["Policies"][0]["PolicyDocument"][
        "Statement"
    ][0]
    assert (
        policy["Condition"]["StringEquals"]["ec2:ResourceTag/BenchmarkRun"]
        == "bench-clock"
    )


def test_controller_terminates_matching_pair_and_waits(tmp_path):
    s = MagicMock()
    api = s.client.return_value
    api.describe_instances.return_value = {
        "Reservations": [
            {"Instances": [{"InstanceId": "i-server"}, {"InstanceId": "i-client"}]}
        ]
    }
    runner = Remote({"rid": "bench-scope"}, s, tmp_path)
    runner.stack = "bench-scope"
    runner.cleanup()
    assert {
        "Name": "tag:BenchmarkRun",
        "Values": ["bench-scope"],
    } in api.describe_instances.call_args.kwargs["Filters"]
    api.terminate_instances.assert_called_once_with(
        InstanceIds=["i-server", "i-client"]
    )
    api.get_waiter.return_value.wait.assert_called_once()


def test_negative_reserve_fails_closed():
    cfg = load()
    cfg["limits"]["reserve"] = -5
    with pytest.raises(ValueError):
        budget(cfg)


def test_retry_cannot_extend_deadline(tmp_path):
    import time
    from unittest.mock import patch

    c = load()
    c.update(
        rid="bench-test", dataset=natural(c), aws={}, budget_started=time.time() - 600
    )
    s = MagicMock()
    r = Remote(c, s, tmp_path)
    r.ready = MagicMock(side_effect=RuntimeError("SSM failure"))
    r.cleanup = r.collect = MagicMock()
    with (
        patch("benchlab.aws.synth", return_value={}) as synth,
        pytest.raises(RuntimeError, match="SSM"),
    ):
        r.execute()
    assert c["deadline"] == c["budget_started"] + budget(c)["stop_work_seconds"]
    assert (
        synth.call_args.args[-1] == c["budget_started"] + budget(c)["terminate_seconds"]
    )
    c["budget_started"] -= 6000
    with pytest.raises(ValueError, match="15 minutes"):
        r.execute()


def test_grace_cancellations_are_not_successes():
    from benchlab.metrics import audit_aiperf

    r = {
        "attempts": 81,
        "attainment": 0.5,
        "errors": 0,
        "valid": True,
        "flags": [],
        "end": 58,
        "start": 0,
        "seconds_measured": 58,
        "output_tps": 1200,
        "observed_concurrency": 64,
    }
    line = "PhaseRecordsStats(phase=CreditPhase.PROFILING, final_requests_completed=81, final_requests_cancelled=175, grace_period_timeout_triggered=True, requests_end_ns=60000000000)"
    audit_aiperf(r, line)
    assert (
        r["attempts"] == 256
        and r["errors"] == 175
        and r["attainment"] == pytest.approx(40.5 / 256)
    )
    assert (
        r["observed_concurrency"] is None and not r["valid"] and r["output_tps"] == 1160
    )
    audit_aiperf(r, line)
    assert r["errors"] == 175


def test_entire_phase_cancelled_without_raw_export():
    from benchlab.metrics import cancelled_phase

    log = "PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns=1000000000, requests_end_ns=61000000000, final_requests_completed=0, final_requests_cancelled=256, grace_period_timeout_triggered=True)"
    row = cancelled_phase(log)
    assert row["phase_completed"] == 0 and row["n"] is None and not row["valid"]
    assert (
        row["attempts"] == 256 and row["cancellations"] == 256 and row["errors"] == 256
    )
    assert (
        row["seconds_measured"] == 60
        and row["goodput"] == 0
        and row["tpot_p95"] is None
    )
    assert cancelled_phase(log.replace("completed=0", "completed=81")) is None
