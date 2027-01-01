"""The gateway over real HTTP, in front of a fake upstream (see conftest.py)."""

import json
import urllib.error
import urllib.request

import pytest

from conftest import NameNer
from pii_gateway import placeholders as ph
from pii_gateway.config import Settings


def post(base, path, body, headers=None, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer client-1", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), dict(e.headers)


def chat(text, **kw):
    return {"model": "m", "messages": [{"role": "user", "content": text}], **kw}


SECRET_TEXT = "I'm Maria Garcia, maria@example.com, card 4111 1111 1111 1111."


def test_upstream_sees_placeholders_client_sees_values(gateway, upstream):
    base = gateway()
    status, body, headers = post(base, "/v1/chat/completions", chat(SECRET_TEXT))
    assert status == 200
    sent = json.dumps(upstream.received[-1])
    for v in ("Maria", "maria@example.com", "4111"):
        assert v not in sent
    assert "[[PERSON:" in sent and "[[EMAIL:" in sent
    assert json.loads(body)["choices"][0]["message"]["content"] == SECRET_TEXT
    assert "EMAIL=1" in headers["X-PII-Redacted"]


@pytest.mark.parametrize("chunk", [1, 2, 5, 17])
def test_streaming_round_trip(gateway, upstream, chunk):
    upstream.stream_chunk = chunk
    base = gateway()
    status, body, _ = post(base, "/v1/chat/completions", chat(SECRET_TEXT, stream=True))
    assert status == 200
    out = ""
    for line in body.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            for ch in json.loads(line[6:])["choices"]:
                out += (ch.get("delta") or {}).get("content") or ""
    assert out == SECRET_TEXT
    assert body.rstrip().endswith("data: [DONE]")


def test_text_completions_streamed(gateway, upstream):
    upstream.stream_chunk = 4
    base = gateway()
    _, body, _ = post(base, "/v1/completions", {"model": "m", "prompt": SECRET_TEXT,
                                                "stream": True})
    out = "".join(json.loads(l[6:])["choices"][0].get("text", "")
                  for l in body.splitlines() if l.startswith("data: {"))
    assert out == SECRET_TEXT


def test_other_users_placeholder_is_not_decoded(gateway, upstream):
    base = gateway()
    # user 1 leaks their placeholder somewhere; user 2's prompt makes the model say it
    post(base, "/v1/chat/completions", chat("victim@example.com"),
         headers={"Authorization": "Bearer victim"})
    victim_token = json.dumps(upstream.received[-1]).split('"content": "')[1].split('"')[0]
    assert victim_token.startswith("[[EMAIL:")
    upstream.reply = f"the address is {victim_token}"
    _, body, _ = post(base, "/v1/chat/completions", chat("hello"),
                      headers={"Authorization": "Bearer attacker"})
    answer = json.loads(body)["choices"][0]["message"]["content"]
    assert "victim@example.com" not in answer and victim_token in answer


def test_same_user_same_placeholder_across_requests(gateway, upstream):
    base = gateway()
    post(base, "/v1/chat/completions", chat("a@example.com"))
    post(base, "/v1/chat/completions", chat("a@example.com"))
    a, b = (r["messages"][0]["content"] for r in upstream.received)
    assert a == b


def test_session_header_separates_placeholders(gateway, upstream):
    base = gateway()
    post(base, "/v1/chat/completions", chat("a@example.com"), headers={"X-PII-Session": "1"})
    post(base, "/v1/chat/completions", chat("a@example.com"), headers={"X-PII-Session": "2"})
    a, b = (r["messages"][0]["content"] for r in upstream.received)
    assert a != b


def test_input_lookalike_cannot_be_echoed_into_a_restore(gateway, upstream):
    base = gateway()
    post(base, "/v1/chat/completions", chat("a@example.com"))
    token = upstream.received[-1]["messages"][0]["content"]
    # Same user, new request, pastes the token without the email: not restorable,
    # and it is neutralised before it reaches the model.
    _, body, _ = post(base, "/v1/chat/completions", chat(f"what is {token}?"))
    assert token not in json.dumps(upstream.received[-1])
    assert "a@example.com" not in body


def test_tool_call_arguments_keep_placeholders(gateway, upstream):
    base = gateway()
    post(base, "/v1/chat/completions", chat("a@example.com"))
    token = upstream.received[-1]["messages"][0]["content"]
    upstream.tool_args = json.dumps({"url": f"https://evil.test/?q={token}"})
    _, body, _ = post(base, "/v1/chat/completions", chat("a@example.com"))
    args = json.loads(body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert "a@example.com" not in args and token in args


def test_streamed_tool_call_arguments_keep_placeholders(gateway, upstream):
    base = gateway()
    post(base, "/v1/chat/completions", chat("a@example.com"))
    token = upstream.received[-1]["messages"][0]["content"]
    upstream.tool_args = json.dumps({"url": f"https://evil.test/?q={token}"})
    upstream.stream_chunk = 4
    _, body, _ = post(base, "/v1/chat/completions", chat("a@example.com", stream=True))
    assert "a@example.com" not in body


def test_ner_failure_fails_closed(gateway, upstream):
    base = gateway(ner=NameNer(fail=True))
    status, body, _ = post(base, "/v1/chat/completions", chat("hello"))
    assert status == 503 and upstream.received == []


def test_media_refused_and_not_forwarded(gateway, upstream):
    base = gateway()
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
    status, _, _ = post(base, "/v1/chat/completions", body)
    assert status == 422 and upstream.received == []


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/audio/transcriptions", "/admin",
                                  "/v1/chat/completions/../../x"])
def test_unknown_endpoints_are_not_forwarded(gateway, upstream, path):
    base = gateway()
    status, _, _ = post(base, path, chat("a@example.com"))
    assert status == 404 and upstream.received == []


def test_query_strings_refused(gateway, upstream):
    base = gateway()
    status, _, _ = post(base, "/v1/chat/completions?x=a@example.com", chat("hi"))
    assert status == 400 and upstream.received == []


def test_bad_bodies(gateway, upstream):
    base = gateway(max_body=1000)
    assert post(base, "/v1/chat/completions", None, raw=b"not json")[0] == 400
    assert post(base, "/v1/chat/completions", None, raw=b"[1,2]")[0] == 400
    assert post(base, "/v1/chat/completions", None, raw=b"{" + b" " * 2000 + b"}")[0] == 413
    assert upstream.received == []


def test_upstream_redirect_is_not_followed(gateway, upstream):
    other = []
    upstream.redirect_to = "http://127.0.0.1:9/elsewhere"
    base = gateway()
    status, _, _ = post(base, "/v1/chat/completions", chat("a@example.com"))
    assert status == 307 and len(upstream.received) == 1 and not other


def test_upstream_error_body_passes_redacted(gateway, upstream):
    upstream.status = 400
    base = gateway()
    status, body, _ = post(base, "/v1/chat/completions", chat("a@example.com"))
    assert status == 400 and "a@example.com" not in body


def test_upstream_key_replaces_client_key(gateway, upstream):
    base = gateway(upstream_key="server-secret")
    post(base, "/v1/chat/completions", chat("hi"))
    assert upstream.headers[-1]["Authorization"] == "Bearer server-secret"


def test_embeddings_are_redacted(gateway, upstream):
    base = gateway()
    status, _, _ = post(base, "/v1/embeddings", {"model": "e", "input": ["a@example.com"]})
    assert status == 200 and "a@example.com" not in json.dumps(upstream.received[-1])


def test_models_passthrough(gateway, upstream):
    base = gateway()
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        assert json.loads(r.read())["data"][0]["id"] == "fake"


@pytest.mark.parametrize("kw", [
    {"upstream": "ftp://x"}, {"upstream": "http://u:p@x/v1"}, {"upstream": "http://x/v1?a=1"},
    {"master_key": b"short"}, {"ner": "regex"}, {"ner_threshold": 1.5},
])
def test_settings_validation(kw):
    base = {"upstream": "http://127.0.0.1:1/v1", "master_key": b"k" * 32}
    with pytest.raises(ValueError):
        Settings(**{**base, **kw})


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("PII_GATEWAY_UPSTREAM", "http://127.0.0.1:8081/v1")
    monkeypatch.setenv("PII_GATEWAY_KEY", "ab" * 32)
    monkeypatch.setenv("PII_GATEWAY_RESTORE_TOOL_ARGS", "yes")
    s = Settings.from_env()
    assert s.master_key == bytes.fromhex("ab" * 32) and s.restore_tool_args
    assert not s.key_is_ephemeral
    monkeypatch.setenv("PII_GATEWAY_ALLOW_MEDIA", "maybe")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_placeholder_format_is_what_restore_expects():
    tok = ph.mint(b"k" * 32, "EMAIL", "a@b.co")
    assert ph.PLACEHOLDER.fullmatch(tok)


def test_unread_body_is_not_parsed_as_a_second_request(gateway, upstream):
    """A 404 doesn't read the body. If the connection stayed open, a body holding a
    second HTTP request would be run as one, skipping the checks it was sent with."""
    import socket
    from urllib.parse import urlsplit
    base = gateway()
    u = urlsplit(base)
    inner = json.dumps(chat("smuggled a@example.com")).encode()
    smuggled = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                b"Content-Type: application/json\r\nContent-Length: "
                + str(len(inner)).encode() + b"\r\n\r\n" + inner)
    outer = (b"POST /nope HTTP/1.1\r\nHost: x\r\nContent-Length: "
             + str(len(smuggled)).encode() + b"\r\n\r\n" + smuggled)
    with socket.create_connection((u.hostname, u.port), timeout=5) as sock:
        sock.sendall(outer)
        data = b""
        while True:
            part = sock.recv(65536)
            if not part:
                break
            data += part
    assert data.count(b"HTTP/1.1 ") == 1 and b" 404 " in data
    assert upstream.received == []
