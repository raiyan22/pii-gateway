"""Test fixtures.

FakeUpstream is a test fixture, not a model: a real HTTP server on 127.0.0.1 that
records what it receives and answers like an OpenAI-compatible server. By default it
echoes the last user message back, so placeholders in the request come back in the
answer and restoring can be checked end to end. Scripts can make it answer with
specific text, stream in small chunks, call tools, or redirect.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pii_gateway.config import Settings
from pii_gateway.detectors import Span
from pii_gateway.proxy import make_server


class NameNer:
    """Stand-in for GLiNER in fast tests: finds a fixed list of names."""

    name = "gliner"

    def __init__(self, names=("Maria Garcia", "John Smith"), fail: bool = False):
        self.names = names
        self.fail = fail
        self.calls = 0

    def find(self, text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("model crashed")
        for n in self.names:
            for m in re.finditer(re.escape(n), text):
                yield Span(m.start(), m.end(), "PERSON", 0.9, "gliner")


class FakeUpstream:
    def __init__(self):
        self.received: list[dict] = []
        self.headers: list[dict] = []
        self.reply: str | None = None          # fixed answer text; None = echo
        self.tool_args: str | None = None      # answer with a tool call instead
        self.stream_chunk = 3                  # characters per SSE chunk
        self.redirect_to: str | None = None
        self.status = 200
        up = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"data": [{"id": "fake"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                req = json.loads(self.rfile.read(n))
                up.received.append(req)
                up.headers.append(dict(self.headers))
                if up.redirect_to:
                    self.send_response(307)
                    self.send_header("Location", up.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if up.status != 200:
                    body = json.dumps({"error": {"message": "bad: " + json.dumps(req)}}).encode()
                    self.send_response(up.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                text = up.reply
                if text is None:
                    if "messages" in req:
                        user = [m for m in req["messages"] if m.get("role") == "user"]
                        c = user[-1]["content"] if user else ""
                        text = c if isinstance(c, str) else " ".join(
                            p.get("text", "") for p in c if isinstance(p, dict))
                    else:
                        text = req.get("prompt", "") if isinstance(req.get("prompt"), str) else ""
                if self.path.endswith("/embeddings"):
                    return self._json({"data": [{"embedding": [0.1, 0.2]}]})
                if req.get("stream"):
                    return self._stream(text, "messages" in req)
                if "messages" in req:
                    msg = {"role": "assistant", "content": text}
                    if up.tool_args is not None:
                        msg = {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "call_1", "type": "function",
                             "function": {"name": "fetch", "arguments": up.tool_args}}]}
                    self._json({"id": "x", "object": "chat.completion",
                                "choices": [{"index": 0, "message": msg,
                                             "finish_reason": "stop"}]})
                else:
                    self._json({"id": "x", "object": "text_completion",
                                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}]})

            def _json(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _stream(self, text, chat):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                k = up.stream_chunk
                pieces = [text[i:i + k] for i in range(0, len(text), k)] or [""]
                for p in pieces:
                    if chat and up.tool_args is not None:
                        ch = {"index": 0, "delta": {"tool_calls": [
                            {"index": 0, "function": {"arguments": p}}]}, "finish_reason": None}
                    elif chat:
                        ch = {"index": 0, "delta": {"content": p}, "finish_reason": None}
                    else:
                        ch = {"index": 0, "text": p, "finish_reason": None}
                    self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
                end = ({"index": 0, "delta": {}, "finish_reason": "stop"} if chat
                       else {"index": 0, "text": "", "finish_reason": "stop"})
                self.wfile.write(f"data: {json.dumps({'choices': [end]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def upstream():
    up = FakeUpstream()
    yield up
    up.close()


@pytest.fixture
def gateway(upstream):
    """Start a gateway in front of the fake upstream. Returns a factory so tests can
    change settings; every gateway started is shut down afterwards."""
    started = []

    def start(ner=None, **kw):
        s = Settings(upstream=upstream.url, master_key=secrets.token_bytes(32),
                     ner="off", host="127.0.0.1", port=0, **kw)
        srv = make_server(s, ner if ner is not None else NameNer())
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()
