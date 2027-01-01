"""The HTTP gateway: an OpenAI-compatible endpoint that redacts on the way in and
restores on the way out.

    client --> POST /v1/chat/completions --> [redact] --> upstream model
    client <-- restored answer <------------ [restore] <-- answer with placeholders

Only a fixed list of endpoints is forwarded; anything else gets 404 from the gateway
itself, so a new API surface can't become an unredacted side door. If detection
fails for any reason the request is refused with 503 and nothing is sent upstream.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from . import placeholders as ph
from .config import Settings
from .detectors import default_rules
from .redact import Redactor, Refused
from .restore import Restoration, StreamState, dumps, restore_response

log = logging.getLogger("pii_gateway")

# path -> does the response carry model text to restore
ROUTES = {
    "/v1/chat/completions": True,
    "/v1/completions": True,
    "/v1/embeddings": False,
}
GET_ROUTES = {"/v1/models"}
SESSION_HEADER = "X-PII-Session"
_FORWARD_RESPONSE_HEADERS = {"content-type"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect from upstream would send the (redacted) body somewhere the
    operator didn't choose. Treat it as an error instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "upstream redirect refused",
                                     headers, fp)


_opener = urllib.request.build_opener(_NoRedirect)


class Gateway:
    def __init__(self, settings: Settings, ner=None) -> None:
        self.s = settings
        if ner is None and settings.ner == "gliner":
            from .ner import Gliner
            ner = Gliner(settings.ner_model, settings.ner_threshold)
        self.ner = ner
        self.rules = default_rules(settings.phone_region)

    def redactor_for(self, credential: str, session: str) -> Redactor:
        key = ph.scope_key(self.s.master_key, credential, session)
        return Redactor(key, self.rules, self.ner, self.s.allow_media)

    def upstream_url(self, path: str) -> str:
        base = self.s.upstream.rstrip("/")
        # routes are written with /v1; the upstream base usually ends in /v1 too
        if base.endswith("/v1"):
            base = base[:-3]
        return base + path


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "pii-gateway"
    sys_version = ""
    gw: Gateway  # set on the subclass made by make_server

    def log_message(self, fmt, *args):  # no request lines with query strings in logs
        log.debug("%s %s", self.command, self.path.split("?")[0])

    # --------------------------------------------------------------- helpers

    def _json(self, status: int, obj: dict, extra: Optional[dict] = None) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, msg: str, kind: str = "pii_gateway_error") -> None:
        # The request body may not have been read. Keeping the connection open would
        # let those bytes be parsed as the next request, so always close it.
        self.close_connection = True
        self._json(status, {"error": {"message": msg, "type": kind}},
                   {"Connection": "close"})

    def _credential(self) -> str:
        return self.headers.get("Authorization", "")

    def _upstream_headers(self, length: Optional[int] = None) -> dict:
        h = {"Accept": self.headers.get("Accept", "application/json")}
        if length is not None:
            h["Content-Type"] = "application/json"
        auth = ("Bearer " + self.gw.s.upstream_key) if self.gw.s.upstream_key \
            else self.headers.get("Authorization")
        if auth:
            h["Authorization"] = auth
        return h

    # ------------------------------------------------------------------- GET

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/healthz":
            return self._json(200, {"ok": True})
        if path not in GET_ROUTES:
            return self._error(404, "not served by the gateway")
        req = urllib.request.Request(self.gw.upstream_url(path),
                                     headers=self._upstream_headers())
        try:
            with _opener.open(req, timeout=self.gw.s.timeout) as r:
                body, status = r.read(), r.status
        except urllib.error.HTTPError as e:
            body, status = e.read(), e.code
        except OSError:
            return self._error(502, "upstream unreachable")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------ POST

    def do_POST(self):
        path = self.path.split("?")[0]
        if self.path != path:
            return self._error(400, "query strings are not forwarded")
        if path not in ROUTES:
            return self._error(404, "not served by the gateway")
        if self.headers.get("Transfer-Encoding"):
            return self._error(411, "send a Content-Length")
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(411, "send a Content-Length")
        if n < 0 or n > self.gw.s.max_body:
            return self._error(413, "request body too large")
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._error(400, "body must be UTF-8 JSON")
        if not isinstance(body, dict):
            return self._error(400, "body must be a JSON object")

        session = self.headers.get(SESSION_HEADER, "")
        if len(session) > 200:
            return self._error(400, f"{SESSION_HEADER} too long")
        try:
            red = self.gw.redactor_for(self._credential(), session)
            clean, info = red.request(body)
        except Refused as e:
            return self._error(422, str(e), "pii_gateway_refused")
        except Exception:  # detection failed: fail closed
            log.exception("detection failed")
            return self._error(503, "PII detection failed; request not forwarded")

        log.info("%s redacted=%s lookalikes=%d", path, info.counts, info.lookalikes)
        data = json.dumps(clean, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.gw.upstream_url(path), data=data, method="POST",
                                     headers=self._upstream_headers(len(data)))
        try:
            resp = _opener.open(req, timeout=self.gw.s.timeout)
        except urllib.error.HTTPError as e:
            # Upstream errors can quote the request. It was redacted, so passing the
            # body on is safe; it is not restored.
            err = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        except OSError:
            return self._error(502, "upstream unreachable")

        with resp:
            ctype = resp.headers.get("Content-Type", "")
            counts = ",".join(f"{k}={v}" for k, v in sorted(info.counts.items()))
            if "text/event-stream" in ctype:
                self._stream(resp, info.issued, ROUTES[path], counts)
            else:
                self._whole(resp, info.issued, ROUTES[path], counts)

    def _whole(self, resp, issued, restore: bool, counts: str) -> None:
        raw = resp.read()
        stats = Restoration()
        if restore:
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                obj = None
            if obj is not None:
                obj = restore_response(obj, issued, self.gw.s.restore_tool_args, stats)
                raw = dumps(obj).encode("utf-8")
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-PII-Redacted", counts or "none")
        self.send_header("X-PII-Restored", str(stats.restored))
        self.end_headers()
        self.wfile.write(raw)

    def _stream(self, resp, issued, restore: bool, counts: str) -> None:
        self.send_response(resp.status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-PII-Redacted", counts or "none")
        self.end_headers()
        self.close_connection = True
        state = StreamState(issued, self.gw.s.restore_tool_args)

        def emit(line: str) -> None:
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        for raw in resp:
            line = raw.decode("utf-8", errors="replace")
            if not line.startswith("data:"):
                emit(line)
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                for extra in state.leftovers():
                    emit("data: " + dumps(extra) + "\n\n")
                emit(line)
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                emit(line)
                continue
            if restore:
                obj = state.chunk(obj)
            emit("data: " + dumps(obj) + "\n")
        if restore:
            for extra in state.leftovers():
                emit("data: " + dumps(extra) + "\n\n")


def make_server(settings: Settings, ner=None) -> ThreadingHTTPServer:
    gw = Gateway(settings, ner)
    handler = type("BoundHandler", (Handler,), {"gw": gw})
    srv = ThreadingHTTPServer((settings.host, settings.port), handler)
    srv.daemon_threads = True
    srv.gateway = gw  # type: ignore[attr-defined]
    return srv


def serve_in_thread(settings: Settings, ner=None) -> tuple[ThreadingHTTPServer, threading.Thread]:
    srv = make_server(settings, ner)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t


if __name__ == "__main__":  # pragma: no cover
    from .cli import main
    sys.exit(main(["serve"]))
