"""Versioned benchmark interfaces."""

import json


def body(c, j):
    opts = dict(
        c["model"]["sampling"],
        seed=c["seed"],
        max_tokens=j["osl"],
        stream_options={"include_usage": True},
    )
    if j["isl"]:
        opts.update(ignore_eos=True, min_tokens=j["osl"])
    return opts


def command(c, j, url, path, count):
    m = c["model"]["id"]
    opts = body(c, j)
    if c["engine"] == "guidellm":
        return [
            "guidellm",
            "run",
            "--backend",
            json.dumps(
                {
                    "kind": "openai_http",
                    "target": url,
                    "model": m,
                    "stream": True,
                    "request_format": "/v1/chat/completions",
                    "extras": {"body": opts},
                }
            ),
            "--profile",
            json.dumps({"kind": "concurrent", "streams": [j["concurrency"]]}),
            "--data",
            f"kind=json_file,path={path}/data.jsonl",
            "--tokenizer",
            json.dumps(
                {
                    "kind": "hf_auto",
                    "model": c.get("tokenizer", m),
                    "load_kwargs": {
                        "revision": c["model"]["revision"],
                        "trust_remote_code": True,
                    },
                }
            ),
            "--constraint",
            f"kind=max_duration,seconds={j['seconds']}",
            "--constraint",
            f"kind=max_requests,count={count}",
            "--output",
            f"kind=json,path={path}/guide.json",
            "--seed",
            f"kind=static,value={c['seed']}",
        ]
    cmd = [
        "aiperf",
        "profile",
        "--model",
        m,
        "--url",
        url,
        "--endpoint-type",
        "chat",
        "--streaming",
        "--use-server-token-count",
        "--tokenizer",
        "builtin",
        "--input-file",
        str(path / "data.jsonl"),
        "--custom-dataset-type",
        "single_turn",
        "--dataset-sampling-strategy",
        "sequential",
        "--random-seed",
        str(c["seed"]),
        "--concurrency",
        str(j["concurrency"]),
        "--request-count",
        str(count),
        "--extra-inputs",
        json.dumps(opts),
        "--export-level",
        "raw",
        "--no-export-outputs-json",
        "--artifact-dir",
        str(path / "out"),
        "--ui-type",
        "simple",
    ]
    if j["isl"]:
        cmd += [
            "--benchmark-duration",
            str(j["seconds"]),
            "--benchmark-grace-period",
            "40",
        ]
    return cmd
