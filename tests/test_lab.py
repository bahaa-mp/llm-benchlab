import json
import subprocess
from unittest.mock import MagicMock

import pytest

from benchlab.aws import Remote, bootstrap, bundle
from benchlab.core import budget, choose, knee, load, schedule, server_args, write
from benchlab.data import natural, prompts
from benchlab.demo import Demo, simulate
from benchlab.infra import offline
from benchlab.metrics import aip_request, guide_requests, summarize
from benchlab.report import compare, load_run, recommendations
from benchlab.telemetry import join_gpu, prom, server_metrics


def job(**kw):
    return {
        "config": "A",
        "isl": 1024,
        "osl": 3,
        "kind": "screen",
        "placement": "external",
        "category": None,
        "concurrency": 1,
        **kw,
    }


def request(**kwargs):
    return {
        "start": 0.0,
        "end": 1.0,
        "e2el": 145.0,
        "ttft": 105.0,
        "gaps": [10.0, 30.0],
        "inp": 1024,
        "out": 3,
        "error": "",
        "cache": 0,
        "reason": False,
        **kwargs,
    }


def test_calculations():
    r = summarize([request(), request(ttft=550, e2el=630)], job(), load())
    assert r["tpot_p50"] == 30 and r["gap_p95"] == 30 and r["user_tps_p50"] == 37.5
    assert r["goodput"] == 1 and r["attainment"] == 0.5 and r["rps"] == 2
    assert (
        r["observed_concurrency"] == 2
        and r["total_tps"] == 2054
        and r["output_tps"] == 6
    )
    assert r["usd_m_output"] == pytest.approx(3.9982e6 / 21600)
    assert "p99 provisional" in r["flags"][0]


@pytest.mark.parametrize(
    "change",
    [
        {"reason": True},
        {"cache": 8},
        {"inp": 999},
        {"out": 2},
        {"error": "timeout"},
        {"e2el": 1},
    ],
)
def test_outlier_rejected(change):
    r = summarize([request() for _ in range(103)] + [request(**change)], job(), load())
    assert (
        not r["valid"]
        and r["attempts"] == 104
        and r["n"] == 103
        and r["attainment"] < 1
    )


def test_sse():
    def event(ms, **d):
        return {
            "perf_ns": int(ms * 1e6),
            "packets": [{"name": "data", "value": json.dumps(d)}],
        }

    m = {
        "benchmark_phase": "profiling",
        "request_start_ns": 1000000000,
        "request_end_ns": 1200000000,
    }
    d = [
        event(i, choices=[{"delta": delta, "finish_reason": reason}])
        for i, delta, reason in [
            (10, {"role": "assistant"}, None),
            (50, {"content": "foo"}, None),
            (125, {"content": "bar"}, "length"),
        ]
    ]
    d.append(event(180, usage={"prompt_tokens": 1024, "completion_tokens": 3}))
    raw = {"metadata": m, "start_perf_ns": 0, "responses": d}
    r = aip_request(raw)
    assert r["ttft"] == 50 and r["gaps"] == [75] and r["e2el"] == 125
    assert summarize([r], job(), load())["tpot_p50"] == 37.5
    m["benchmark_phase"] = "warmup"
    assert aip_request(raw) is None


def test_guide_has_no_fake_gaps():
    req = {
        "info": {
            "timings": {
                "request_start": 1,
                "first_token_iteration": 1.1,
                "last_token_iteration": 1.15,
                "request_end": 1.21,
            }
        },
        "input_metrics": {"text_tokens": 1024},
        "output_metrics": {"text_tokens": 3},
    }
    g = {"benchmarks": [{"requests": {"successful": [req]}}]}
    r = summarize(list(guide_requests(g)), job(), load())
    assert r["tpot_mean"] == pytest.approx(25) and not r["gap_n"]


def test_curves_and_ranking():
    assert knee([(1, 100), (2, 200), (4, 400), (8, 401), (16, 400)]) == 4
    assert knee([(i, i * 4) for i in range(1, 10)]) is None
    assert knee([(i, 4) for i in range(10)]) is None
    assert knee([(1, 20), (2, 30)]) is None
    a = job(valid=True, goodput=3, output_tps=10, ttft_p95=300)
    b = {**a, "config": "B", "goodput": 4}
    assert choose([a, b]) == "B"
    assert choose([a, {**b, "valid": False}]) == "A"


def test_energy_and_prom():
    r = {"start": 0, "end": 2, "seconds_measured": 2, "output_tps": 600, "flags": []}
    join_gpu(r, [{"time": t, "watts": w} for t, w in [(0, 100), (1, 200), (2, 100)]])
    assert r["joules"] == 300 and r["tokens_joule"] == 4
    p = prom(
        'vllm:spec_decode_num_accepted_tokens_total{model_name="a"} 8\nvllm:spec_decode_num_draft_tokens_total 12\nvllm:spec_decode_num_drafts_total 4\nvllm:request_queue_time_seconds_sum 0.21\nvllm:request_queue_time_seconds_count 3\n'
    )
    server_metrics(r, {k: 0 for k in p}, p)
    assert (
        r["accepted_per_step"] == 2
        and r["acceptance"] == pytest.approx(2 / 3)
        and r["queue_ms"] == 70
    )


def test_timer():
    c = load()
    b = budget(c)
    assert b["terminate_seconds"] == 7200 and b["stop_work_seconds"] == 6000
    assert b["max_compute_usd"] + b["reserve_usd"] <= 10
    c["hardware"]["prices"]["server"] = 9.5
    assert budget(c)["terminate_seconds"] < 3500
    for x in [float("inf"), float("nan"), 1, -1]:
        with pytest.raises(ValueError):
            budget(load(budget_usd=x))


def test_simulated_schedule(tmp_path):
    c = load()
    simulate(c, tmp_path)
    c, rows = load_run(tmp_path)
    assert c["simulated"] and len(c["schedule"]["startup_seconds"]) == 4
    assert {r["config"] for r in rows} == {"A", "B", "C", "L"}
    assert len([r for r in rows if r["kind"] == "natural"]) == 27
    assert all("--no-enable-prefix-caching" in server_args(c, k) for k in "ABCL")
    assert "--speculative-config" in server_args(
        c, "C", "B"
    ) and "16384" in server_args(c, "C", "B")
    assert any(r["objective"] == "Balanced at knee" for r in recommendations(rows))
    assert all(r["config"] != "L" for r in recommendations(rows))


def test_slow_starts_prune_and_fail_closed(tmp_path):
    c = load()
    d = Demo(c, tmp_path)
    with pytest.raises(RuntimeError):
        schedule(c, d, 100, lambda: d.t)
    result = schedule(c, d, 3340, lambda: d.t)
    assert result["skipped"] and d.t < 3340 and len(result["startup_seconds"]) <= 3


def test_inputs(tmp_path, monkeypatch):
    c = load()
    dest = tmp_path / "speed.jsonl"
    monkeypatch.setenv("SPEED_BENCH_FILE", str(dest))
    assert "CC0" in natural(c)["source"]
    dest.write_text(
        "".join(
            json.dumps(
                {"category": cat, "messages": [{"role": "user", "content": str(i)}]}
            )
            + "\n"
            for cat in ["roleplay", "coding", "summarization"]
            for i in range(50)
        )
    )
    assert natural(c) == natural(c) and "CC0" not in natural(c)["source"]
    q = list(prompts(c, job(), 8, lambda x: len(x.split()) + 7))
    assert len(set(q)) == 8 and all(len(x.split()) == 1017 for x in q)
    with pytest.raises(ValueError):
        load(pack="fp8-kv")
    assert "1000512" in server_args(load(pack="1m"), "L")


@pytest.fixture(scope="module")
def template():
    return offline(load())


def test_cdk(template):
    rs = template["Resources"]
    ty = [r["Type"] for r in rs.values()]
    assert ty.count("AWS::EC2::Instance") == 2 and "AWS::EC2::NatGateway" not in ty
    assert (
        rs["Server"]["Properties"]["SubnetId"] == rs["Client"]["Properties"]["SubnetId"]
    )
    assert "Server" in rs["Client"]["DependsOn"]
    assert rs["ServerSG"]["Properties"]["SecurityGroupIngress"][0][
        "SourceSecurityGroupId"
    ] == {"Ref": "ClientSG"}
    for k in ["Server", "Client"]:
        p = rs[k]["Properties"]
        assert p["InstanceInitiatedShutdownBehavior"] == "terminate"
        assert (
            "systemd-run" in str(p["UserData"])
            and p["MetadataOptions"]["HttpTokens"] == "required"
        )
        assert p["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"]
    assert rs["Watchdog"]["Properties"]["Target"]["Arn"].endswith(":terminateInstances")
    assert "ec2:ResourceTag/BenchmarkRun" in json.dumps(rs["WatchdogRole"])
    assert rs["Artifacts"]["DeletionPolicy"] == "Retain"
    assert "ExpirationInDays" in json.dumps(rs["Artifacts"])
    assert len(json.dumps(template)) < 51200


def test_cleanup_if_instance_termination_fails(tmp_path):
    s = MagicMock()
    r = Remote({"rid": "bench-test"}, s, tmp_path)
    r.stack = "bench-test"
    api = s.client.return_value
    api.describe_instances.side_effect = RuntimeError("test")
    with pytest.raises(RuntimeError):
        r.cleanup()
    api.delete_stack.assert_called_once_with(StackName="bench-test")
    api.get_waiter.assert_called_once_with("stack_delete_complete")


def test_bundle_and_bootstrap():
    c = load()
    c.update(bucket="x", rid="demo-test")
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(bundle(c))) as z:
        assert "config.json" in z.namelist() and "benchlab/worker.py" in z.namelist()
        assert not any("aws/" in x or ".cache" in x for x in z.namelist())
    for role in ["server", "client"]:
        subprocess.run(["sh", "-n"], input=bootstrap(c, role), text=True, check=True)


def test_recover_and_reject_mixed_comparison(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    write(a / "manifest.json", {"simulated": True, "rid": "a"})
    write(b / "manifest.json", {"rid": "b"})
    write(a / "artifacts/client/points/0001/summary.json", {"seq": 1})
    assert len(load_run(a)[1]) == 1
    with pytest.raises(ValueError):
        compare([a, b], tmp_path / "cmp")
