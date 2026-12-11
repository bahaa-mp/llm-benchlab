"""Commands run by SSM on disposable Linux workers only."""

import concurrent.futures
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .core import write
from .data import prompts
from .engines import command
from .metrics import (
    aip_request,
    audit_aiperf,
    cancelled_phase,
    guide_requests,
    pct,
    summarize,
)
from .telemetry import prom, server_metrics


def fetch(url, data=None, timeout=12):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return f.read().decode()


def upload(file, key):
    s3.upload_file(str(file), cfg["bucket"], cfg["rid"] + "/" + role + "/" + key)


def stream_metrics():
    import psutil
    import pynvml as nv

    nv.nvmlInit()
    devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]

    def sample(fn):
        try:
            return fn()
        except nv.NVMLError:
            return None

    def power():
        return sum(nv.nvmlDeviceGetPowerUsage(d) for d in devices) / 1000

    def avg(fn):
        return sum(fn(d) for d in devices) / len(devices)

    def dram():
        if not cfg.get("roofline"):
            return None
        return dcgm_dram()

    psutil.cpu_percent()
    chunk = []
    while True:
        t = time.time()
        rec = {
            "time": t,
            "cpu_pct": psutil.cpu_percent(),
            "ram_gib": psutil.virtual_memory().used / 2**30,
            "gpu_pct": sample(
                lambda: avg(lambda d: nv.nvmlDeviceGetUtilizationRates(d).gpu)
            ),
            "vram_mib": sample(
                lambda: sum(nv.nvmlDeviceGetMemoryInfo(d).used for d in devices) / 2**20
            ),
            "watts": sample(power),
            "clock_mhz": sample(
                lambda: avg(lambda d: nv.nvmlDeviceGetClockInfo(d, nv.NVML_CLOCK_SM))
            ),
            "temperature_c": sample(
                lambda: avg(
                    lambda d: nv.nvmlDeviceGetTemperature(d, nv.NVML_TEMPERATURE_GPU)
                )
            ),
            "dram_active_pct": dram(),
        }
        try:
            m = prom(fetch("http://127.0.0.1:8000/metrics", timeout=0.5))
            for dest, k in [
                ("kv_pct", "kv_cache_usage_perc"),
                ("running", "num_requests_running"),
                ("waiting", "num_requests_waiting"),
                ("recurrent_slots", "num_recurrent_state_slots"),
            ]:
                if k in m:
                    rec[dest] = m[k] * (100 if dest == "kv_pct" else 1)
        except (OSError, ValueError):
            pass
        chunk.append(rec)
        if len(chunk) >= 10:
            key = "telemetry/" + str(int(t * 1000)) + ".json"
            s3.put_object(
                Bucket=cfg["bucket"],
                Key=cfg["rid"] + "/server/" + key,
                Body=json.dumps(chunk).encode(),
            )
            chunk = []
        time.sleep(max(0.05, 1 - (time.time() - t)))


def dcgm_dram():
    try:
        lines = fetch("http://127.0.0.1:9400/metrics", timeout=0.3).splitlines()
        vals = [
            float(x.split()[-1]) * 100
            for x in lines
            if x.startswith("DCGM_FI_PROF_DRAM_ACTIVE{")
        ]
        return sum(vals) / len(vals) if vals else None
    except (ValueError, OSError):
        return None


def prepare():
    import importlib.metadata

    info = {
        p: importlib.metadata.version(p) for p in [cfg["engine"], "boto3", "psutil"]
    }
    info["pip"] = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    ).splitlines()
    if role == "server":
        from huggingface_hub import snapshot_download

        m = cfg["model"]
        info["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-q"], text=True)
        if (
            m["id"].startswith("Qwen/Qwen4")
            and cfg["hardware"]["gpu"].lower() not in info["nvidia_smi"].lower()
        ):
            raise ValueError("Unexpected GPU SKU")
        info["topology"] = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"], text=True
        )
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            f = pool.submit(subprocess.run, ["docker", "pull", m["image"]], check=True)
            snapshot_download(
                m["id"],
                revision=m["revision"],
                local_dir="/bench-nvme/model",
                max_workers=6,
            )
            f.result()
        info["vllm"] = subprocess.check_output(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "python3",
                m["image"],
                "-c",
                "import importlib.metadata as d; print(d.version('vllm'))",
            ],
            text=True,
        ).strip()
    write("environment.json", info)
    upload("environment.json", "environment.json")


def capture(label):
    with open("server.log", "wb") as out:
        subprocess.run(
            ["docker", "logs", "bench-vllm"],
            check=False,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    upload("server.log", label + "/server.log")


def start(label, args):
    subprocess.run(
        ["docker", "rm", "-f", "bench-vllm"], check=False, capture_output=True
    )
    m = cfg["model"]
    cmd = [
        "docker",
        "run",
        "--name",
        "bench-vllm",
        "--gpus",
        "all",
        "--ipc=host",
        "-d",
        "-p",
        "8000:8000",
        "-v",
        "/bench-nvme/model:/model:ro",
        "-v",
        "/bench-nvme/cache:/root/.cache",
        "-e",
        "HF_HUB_OFFLINE=1",
    ]
    for k, v in m["env"].items():
        cmd += ["-e", k + "=" + v]
    cmd += [m["image"], *args]
    write("command.json", cmd)
    upload("command.json", label + "/command.json")
    subprocess.run(cmd, check=True)
    url = "http://127.0.0.1:8000"
    while time.time() < cfg["deadline"]:
        try:
            fetch(url + "/health", timeout=3)
            break
        except OSError:
            if (
                subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.State.Running}}", "bench-vllm"],
                    text=True,
                ).strip()
                != "true"
            ):
                capture(label)
                raise RuntimeError("vLLM startup failed. Check the archived server log")
            time.sleep(3)
    else:
        raise TimeoutError("Startup exhausted the run budget")
    data = {
        "model": m["id"],
        "messages": [
            {"role": "user", "content": "Reply with the numbers one to four."}
        ],
        **m["sampling"],
        "max_tokens": 8,
    }
    reply = json.loads(fetch(url + "/v1/chat/completions", data, 90))
    if not reply.get("usage") or reply["choices"][0]["message"].get("reasoning"):
        raise RuntimeError("Warmup failed")
    details = {"models": json.loads(fetch(url + "/v1/models"))}
    for endpoint in ("/server_info", "/version"):
        try:
            details[endpoint] = json.loads(fetch(url + endpoint))
        except (OSError, ValueError):
            pass
    write("resolved.json", details)
    upload("resolved.json", label + "/resolved.json")
    capture(label)


def point(j, url):
    import psutil

    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp).resolve()
        key = f"points/{j['seq']:04d}/"

        def recover_cancelled(text):
            row = cancelled_phase(text)
            if row is None:
                return False
            write(path / "summary.json", {**j, **row})
            upload(path / "summary.json", key + "summary.json")
            print(json.dumps(row, allow_nan=False))
            return True

        saved = Path(f"cancelled-phase-{j['seq']:04d}.log")
        if saved.exists() and recover_cancelled(saved.read_text()):
            return

        def count(s):
            return json.loads(
                fetch(
                    url + "/tokenize",
                    {
                        "model": cfg["model"]["id"],
                        "messages": [{"role": "user", "content": s}],
                        "chat_template_kwargs": cfg["model"]["sampling"].get(
                            "chat_template_kwargs", {}
                        ),
                        "add_generation_prompt": True,
                    },
                )
            )["count"]

        n = (
            cfg["workloads"]["real_count"]
            if j["category"]
            else max(j["concurrency"] * 2, min(8192, 16000000 // j["isl"]))
        )
        if j["kind"] == "probe":
            n = 2
        with (path / "data.jsonl").open("w") as f:
            for text in prompts(cfg, j, n, count):
                item = {"text": text}
                if cfg["engine"] == "guidellm":
                    item.update(
                        prompt_tokens_count=j["isl"], output_tokens_count=j["osl"]
                    )
                f.write(json.dumps(item) + "\n")
        timings = []
        for _ in range(5):
            t = time.perf_counter()
            fetch(url + "/health")
            timings.append((time.perf_counter() - t) * 1000)
        before = prom(fetch(url + "/metrics"))
        cmd = command(cfg, j, url, path, n)
        cpus = []
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                cpus.append((time.time(), psutil.cpu_percent(interval=0.5)))

        th = threading.Thread(target=monitor, daemon=True)
        th.start()
        try:
            with (path / "client.log").open("wb") as out:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=min(
                        max(1, cfg["deadline"] - time.time()), j["seconds"] + 140
                    ),
                )
        finally:
            stop.set()
            upload(path / "client.log", key + "client.log")
        if (
            proc.returncode
            and cfg["engine"] == "aiperf"
            and recover_cancelled((path / "client.log").read_text(errors="replace"))
        ):
            return
        proc.check_returncode()
        after = prom(fetch(url + "/metrics"))
        write(
            path / "prom.json",
            {
                "before": before,
                "after": after,
                "client_cpu": cpus,
                "health_rtt_ms": timings,
                "command": cmd,
            },
        )
        upload(path / "prom.json", key + "prom.json")
        if cfg["engine"] == "aiperf":
            raw = path / "out/profile_export_raw.jsonl"
            upload(path / "out/profile_export_aiperf.json", key + "aiperf.json")
            with raw.open() as f:
                records = [r for line in f if (r := aip_request(json.loads(line)))]
        else:
            raw = path / "guide.json"
            records = list(guide_requests(json.loads(raw.read_text())))
        row = summarize(records, j, cfg)
        if cfg["engine"] == "aiperf":
            audit_aiperf(row, (path / "client.log").read_text(errors="replace"))
        if cfg["engine"] == "guidellm":
            for bench in json.loads(raw.read_text())["benchmarks"]:
                for warning in bench.get("warnings", []):
                    row["flags"].append(
                        "GuideLLM: " + str(warning.get("code", warning))[:150]
                        if isinstance(warning, dict)
                        else str(warning)[:150]
                    )
        if j["category"] and row["attempts"] != n:
            row["valid"] = False
            row["flags"].append("incomplete dataset")
        with gzip.open(path / "requests.gz", "wt", compresslevel=2) as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        upload(path / "requests.gz", key + "requests.jsonl.gz")
        with (
            raw.open("rb") as src,
            gzip.open(path / "raw.gz", "wb", compresslevel=1) as dest,
        ):
            shutil.copyfileobj(src, dest)
        upload(path / "raw.gz", key + "raw.jsonl.gz")
        server_metrics(row, before, after)
        row["rtt_ms"] = pct(timings, 0.5)
        row["client_cpu_pct"] = pct(
            [x for t, x in cpus if row["start"] <= t <= row["end"]], 0.95
        )
        if not cfg["prefix_cache"] and row["prefix_cache_hits"]:
            row["valid"] = False
            row["flags"].append("prefix reuse")
        if (row["client_cpu_pct"] or 0) > cfg["limits"]["client_cpu_pct"]:
            row["flags"].append(
                "high host CPU" if role == "server" else "client saturated"
            )
            if role == "client":
                row["valid"] = False
        write(path / "summary.json", dict(**j, **row))
        upload(path / "summary.json", key + "summary.json")
        print(json.dumps(row, allow_nan=False))


def local_validation_queue(j, url):
    """Run optional same-host validation windows serially before a matching client point."""
    import contextlib
    import io
    import os

    manifest = Path("validation-queue.json")
    if role != "client" or j["placement"] != "external" or not manifest.is_file():
        return
    plan = json.loads(manifest.read_text())
    if plan["rid"] != cfg["rid"]:
        raise ValueError("Wrong validation run")
    for block in plan["blocks"]:
        if not all(j.get(k) == v for k, v in block["when"].items()):
            continue
        stamp = Path(f"validation-{int(block['id'])}.started")
        try:
            with stamp.open("x") as f:
                f.write(str(os.getpid()))
        except FileExistsError:
            continue
        outcomes = []
        for item in block["jobs"]:
            extra = {**j, **item, "placement": "external", "category": None}
            if (
                extra["seq"] < 8000
                or extra["config"] != j["config"]
                or (extra["isl"], extra["osl"])
                not in [tuple(p) for p in cfg["workloads"]["primary"]]
                or extra["kind"] not in ("screen", "repeat")
                or extra["concurrency"]
                not in set(cfg["concurrency"] + cfg["long_concurrency"])
                or not 0 < extra["seconds"] <= cfg["timing"]["validate"]
            ):
                raise ValueError("Unrecognized validation window")
            if time.time() + extra["seconds"] + 90 > cfg["deadline"]:
                break
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    point(extra, url)
                row = json.loads(buf.getvalue().strip().splitlines()[-1])
                outcomes.append([extra["seq"], row["valid"]])
                if not row["valid"] and extra["kind"] == "screen":
                    break
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                outcomes.append([extra["seq"], False, type(exc).__name__])
                break
        result = stamp.with_suffix(".json")
        write(result, {"block": block, "outcomes": outcomes})
        upload(result, "validation/" + result.name)


if __name__ == "__main__":
    import boto3

    cfg = json.loads(Path("config.json").read_text())
    role = Path("role").read_text().strip()
    s3 = boto3.client("s3", region_name=cfg["hardware"]["region"])
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "start":
        start(sys.argv[2], json.loads(sys.argv[3]))
    elif cmd == "capture":
        capture(sys.argv[2])
    elif cmd == "telemetry":
        stream_metrics()
    elif cmd == "point":
        j = json.loads(sys.argv[2])
        local_validation_queue(j, sys.argv[3])
        point(j, sys.argv[3])
