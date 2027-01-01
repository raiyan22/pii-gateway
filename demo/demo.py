"""Send one support-desk conversation through the gateway and show both sides.

    python demo/demo.py                          # echo fixture as the "model"
    python demo/demo.py --upstream http://127.0.0.1:8081/v1 --model local
    python demo/demo.py --ner                    # also load GLiNER for names/addresses

Without --upstream, the upstream is a fixture: a tiny local server that answers by
repeating the user's message. It is not a model; it only shows what reaches the
upstream and that the placeholders come back restored. With --upstream the same
conversation goes to a real OpenAI-compatible server.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pii_gateway.config import Settings  # noqa: E402
from pii_gateway.proxy import make_server  # noqa: E402

TICKET = (
    "Hi, this is Maria Garcia. My card 4111 1111 1111 1111 was charged twice on "
    "order 88213. You can reach me at maria.garcia@example.com or +1 415 555 2671. "
    "My account IBAN is GB82 WEST 1234 5698 7654 32. Please write me a short reply "
    "confirming the refund and repeat my email and card so I know it's the right account."
)


class _Echo(BaseHTTPRequestHandler):
    """FIXTURE, not a model: replies with the last user message."""
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Echo.seen.append(req)
        text = "[echo fixture] " + req["messages"][-1]["content"]
        body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": text}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body.encode())))
        self.end_headers()
        self.wfile.write(body.encode())


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream")
    ap.add_argument("--model", default="local")
    ap.add_argument("--ner", action="store_true", help="load GLiNER (slow first time)")
    a = ap.parse_args()

    fixture = None
    if a.upstream:
        upstream = a.upstream
    else:
        fixture = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
        threading.Thread(target=fixture.serve_forever, daemon=True).start()
        upstream = f"http://127.0.0.1:{fixture.server_address[1]}/v1"

    ner = None
    if a.ner:
        from pii_gateway.ner import Gliner
        ner = Gliner()
        ner.load()
    s = Settings(upstream=upstream, master_key=secrets.token_bytes(32), port=0,
                 ner="gliner" if a.ner else "off")
    gw = make_server(s, ner)
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{gw.server_address[1]}"

    body = {"model": a.model, "messages": [
        {"role": "system", "content": "You are a support agent. Be brief."},
        {"role": "user", "content": TICKET}]}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer demo-user"})
    with urllib.request.urlopen(req, timeout=600) as r:
        answer = json.loads(r.read())
        redacted = r.headers.get("X-PII-Redacted")

    print("CLIENT SENDS\n  " + TICKET + "\n")
    if fixture:
        print("UPSTREAM RECEIVES (recorded by the echo fixture)\n  "
              + _Echo.seen[-1]["messages"][-1]["content"] + "\n")
    print(f"gateway redacted: {redacted}"
          + ("" if a.ner else "  (NER off: the name is not caught; run with --ner)") + "\n")
    print("CLIENT GETS BACK\n  " + answer["choices"][0]["message"]["content"])
    if fixture:
        print("\n(the upstream here is a fixture that repeats its input, not a model)")
    gw.shutdown()
    if fixture:
        fixture.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
