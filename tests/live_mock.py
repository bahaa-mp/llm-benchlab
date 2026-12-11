"""Run from repo root with aiperf 0.14.0 on PATH. No GPU or network service required."""

import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from mock_server import Mock, ThreadingHTTPServer

sys.path.insert(0, str(Path.cwd()))
from benchlab.core import load
from benchlab.engines import command
from benchlab.metrics import aip_request, summarize

server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
threading.Thread(target=server.serve_forever, daemon=True).start()
c = load()
c["model"]["id"] = "mock"
j = {"isl": 32, "osl": 4, "seconds": 15, "concurrency": 2}
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "data.jsonl").write_text(
        "".join(json.dumps({"text": "say hello " + str(i)}) + "\n" for i in range(6))
    )
    cmd = command(c, j, f"http://127.0.0.1:{server.server_port}", path, 6)
    proc = subprocess.run(cmd, check=False, timeout=120)
    if proc.returncode:
        for f in path.rglob("*.jsonl"):
            print(f.name, f.read_text()[:700])
        raise RuntimeError("AIPerf failed")
    files = list(path.rglob("profile_export_raw.jsonl"))
    assert len(files) == 1, list(path.rglob("*.jsonl"))
    records = [aip_request(json.loads(x)) for x in files[0].read_text().splitlines()]
    stats = summarize(records, j, c)
    assert (
        stats["n"] == 6 and stats["gap_n"] == 18 and stats["gap_p95"] > stats["gap_p50"]
    ), stats
    for payload in server.requests_seen:
        assert (
            payload.get("max_tokens", payload.get("max_completion_tokens")) == 4
            and payload["min_tokens"] == 4
            and payload["ignore_eos"] is True
        ), payload
        assert (
            payload["chat_template_kwargs"] == {"enable_thinking": False}
            and payload["stream_options"]["include_usage"]
        ), payload
    assert len({json.dumps(d["messages"]) for d in server.requests_seen}) == 6
    print("PASS real AIPerf client, 6 requests, 18 chunk intervals", stats["gap_p95"])
server.shutdown()
