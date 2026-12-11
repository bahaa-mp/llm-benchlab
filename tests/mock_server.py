"""Tiny local OpenAI stream used by the real AIPerf integration check."""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Mock(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"mock"}]}')

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        if self.path == "/tokenize":
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {"count": len(d["messages"][0]["content"].split()) + 8}
                ).encode()
            )
            return
        self.server.requests_seen = getattr(self.server, "requests_seen", []) + [d]
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(x):
            x.update(
                id="chatcmpl-test",
                model="mock",
                created=int(time.time()),
                object="chat.completion.chunk",
            )
            self.wfile.write(("data: " + json.dumps(x) + "\n\n").encode())
            self.wfile.flush()

        for i in range(4):
            time.sleep(0.012 if i != 2 else 0.04)
            send(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": " hi"},
                            "finish_reason": "length" if i == 3 else None,
                        }
                    ]
                }
            )
        send(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 4,
                    "total_tokens": 36,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18976), Mock).serve_forever()
