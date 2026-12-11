"""Optional offline GuideLLM integration test with a tiny local tokenizer."""

import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from mock_server import Mock, ThreadingHTTPServer
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path.cwd()))
from benchlab.core import load
from benchlab.engines import command
from benchlab.metrics import guide_requests, summarize

server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    tk = Tokenizer(
        models.WordLevel({"[UNK]": 0, "hi": 1, "say": 2, "hello": 3}, unk_token="[UNK]")
    )
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]").save_pretrained(tmp)
    c = load()
    c["engine"] = "guidellm"
    c["model"]["id"] = "mock"
    c["tokenizer"] = tmp
    j = {"isl": 32, "osl": 4, "concurrency": 2, "seconds": 10}
    (p / "data.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "text": "say hello " + str(i),
                    "prompt_tokens_count": 32,
                    "output_tokens_count": 4,
                }
            )
            + "\n"
            for i in range(6)
        )
    )
    cmd = command(c, j, f"http://127.0.0.1:{server.server_port}", p, 6)
    subprocess.run(cmd, check=True, timeout=100)
    data = json.loads((p / "guide.json").read_text())
    rs = list(guide_requests(data))
    stats = summarize(rs, j, c)
    assert stats["n"] == 6 and stats["gap_n"] == 0, (rs[:1], stats)
    print("PASS GuideLLM · 6 requests, gaps left unavailable")
server.shutdown()
