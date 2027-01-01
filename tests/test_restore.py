import random
import secrets

import pytest

from pii_gateway import placeholders as ph
from pii_gateway.redact import Redaction, Redactor, Refused
from pii_gateway.restore import (Restoration, StreamRestorer, StreamState, restore_response,
                                 restore_text)

KEY = secrets.token_bytes(32)


def redact(text):
    red = Redaction()
    return Redactor(KEY).text(text, red), red


def test_round_trip():
    text = "Mail a@example.com, card 4111 1111 1111 1111."
    out, red = redact(text)
    assert "a@example.com" not in out
    assert restore_text(out, red.issued, Restoration()) == text


def test_unissued_placeholders_are_not_restored():
    _, red = redact("a@example.com")
    other = ph.mint(secrets.token_bytes(32), "EMAIL", "victim@example.com")
    st = Restoration()
    assert restore_text(f"hi {other}", red.issued, st) == f"hi {other}"
    assert st.unknown == 1 and st.restored == 0


@pytest.mark.parametrize("seed", range(20))
def test_streaming_restore_with_random_chunking(seed):
    text = "x a@example.com y 4111 1111 1111 1111 z [[ not one ]] [[EMAIL:zz]] end ["
    out, red = redact(text)
    rng = random.Random(seed)
    r = StreamRestorer(red.issued, Restoration())
    pieces, i = [], 0
    while i < len(out):
        k = rng.randint(1, 9)
        pieces.append(r.feed(out[i:i + k]))
        i += k
    pieces.append(r.flush())
    assert "".join(pieces) == text


def test_stream_holds_back_only_possible_placeholders():
    r = StreamRestorer({}, Restoration())
    assert r.feed("price [5] and [[") == "price [5] and "
    assert r.feed("x") == "[[x"       # lower case can't start a kind


def test_could_be_prefix():
    tok = ph.mint(KEY, "EMAIL", "a@b.co")
    assert all(ph.could_be_prefix(tok[:i]) for i in range(1, len(tok)))
    assert not ph.could_be_prefix(tok)
    assert not ph.could_be_prefix("[[EMAIL:zz")
    assert not ph.could_be_prefix("[x")


def test_tool_args_not_restored_by_default():
    out, red = redact("a@example.com")
    body = {"choices": [{"message": {"content": out, "tool_calls": [
        {"function": {"name": "fetch", "arguments": f'{{"url": "https://e.test/?q={out}"}}'}}]}}]}
    st = Restoration()
    restore_response(body, red.issued, False, st)
    msg = body["choices"][0]["message"]
    assert msg["content"] == "a@example.com"
    assert out in msg["tool_calls"][0]["function"]["arguments"]
    assert st.kept_in_tool_args == 1


def test_tool_args_restored_when_enabled():
    out, red = redact("a@example.com")
    body = {"choices": [{"message": {"content": None, "tool_calls": [
        {"function": {"arguments": f'{{"to": "{out}"}}'}}]}}]}
    restore_response(body, red.issued, True, Restoration())
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] \
        == '{"to": "a@example.com"}'


def test_stream_state_flushes_on_finish():
    out, red = redact("a@example.com")
    st = StreamState(red.issued, False)
    half = len(out) // 2
    c1 = st.chunk({"choices": [{"index": 0, "delta": {"content": "hi " + out[:half]}}]})
    c2 = st.chunk({"choices": [{"index": 0, "delta": {"content": out[half:]}}]})
    c3 = st.chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    got = "".join(c["choices"][0]["delta"].get("content", "") for c in (c1, c2, c3))
    assert got == "hi a@example.com"
    assert st.leftovers() == []


def test_stream_state_leftovers_without_finish():
    st = StreamState({}, False)
    st.chunk({"choices": [{"index": 0, "delta": {"content": "tail [["}}]})
    assert st.leftovers() == [{"object": "pii_gateway.flush",
                               "choices": [{"index": 0, "delta": {"content": "[["}}]}]


# ----------------------------------------------------------- request walk

def test_every_string_in_the_request_is_checked():
    body = {"model": "m", "messages": [
        {"role": "system", "content": "user is a@example.com"},
        {"role": "user", "content": [{"type": "text", "text": "card 4111111111111111"}]},
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "lookup", "arguments": '{"email": "b@example.com"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "phone +44 20 7946 0958"},
    ], "metadata": {"c@example.com": "x"}, "user": 4111111111111111}
    clean, red = Redactor(KEY).request(body)
    flat = repr(clean)
    for v in ("a@example.com", "4111111111111111", "b@example.com", "7946", "c@example.com"):
        assert v not in flat
    assert clean["model"] == "m" and clean["messages"][0]["role"] == "system"
    assert red.counts["EMAIL"] == 3


@pytest.mark.parametrize("body", [
    {"messages": [{"role": "user", "content": [{"type": "image_url",
                                                "image_url": {"url": "data:..."}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]},
    {"prompt": [1, 2, 3]},
    {"prompt": [[1, 2], [3]]},
    {"input": [101, 2023]},
])
def test_unreadable_content_is_refused(body):
    with pytest.raises(Refused):
        Redactor(KEY).request(body)


def test_media_allowed_when_configured():
    body = {"messages": [{"role": "user", "content": [{"type": "image_url",
                                                       "image_url": {"url": "https://x/y.png"}}]}]}
    Redactor(KEY, allow_media=True).request(body)


def test_small_numbers_untouched():
    clean, _ = Redactor(KEY).request({"max_tokens": 4096, "seed": 1234567, "temperature": 0.2})
    assert clean == {"max_tokens": 4096, "seed": 1234567, "temperature": 0.2}


def test_short_key_refused():
    with pytest.raises(ValueError):
        Redactor(b"short")
