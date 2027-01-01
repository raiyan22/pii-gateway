import secrets

import pytest

from pii_gateway.detectors import default_rules, iban_ok, luhn_ok
from pii_gateway.redact import LOOKALIKE_TEXT, Redaction, Redactor, resolve
from pii_gateway.detectors import Span
from pii_gateway.textview import TextView


def kinds(text, **kw):
    red = Redaction()
    out = Redactor(secrets.token_bytes(32), **kw).text(text, red)
    return out, red


@pytest.mark.parametrize("text, kind", [
    ("write to jane.roe+tag@mail.example.org today", "EMAIL"),
    ("card 4111 1111 1111 1111 exp", "CREDIT_CARD"),
    ("card 4111-1111-1111-1111", "CREDIT_CARD"),
    ("IBAN GB82 WEST 1234 5698 7654 32", "IBAN"),
    ("DE89370400440532013000", "IBAN"),
    ("ssn 123-45-6789", "US_SSN"),
    ("call +1 415 555 2671", "PHONE"),
    ("call (415) 555-2671", "PHONE"),
    ("host 192.168.1.20 is mine", "IP_ADDRESS"),
    ("v6 2001:db8::8a2e:370:7334", "IP_ADDRESS"),
    ("AKIAIOSFODNN7EXAMPLE", "SECRET"),
    ("token ghp_" + "a" * 36, "SECRET"),
    ("key sk-proj-" + "Ab1_" * 8, "SECRET"),
    ("https://admin:hunter2@db.example.com/x", "CREDENTIAL"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----", "SECRET"),
])
def test_rules_find(text, kind):
    _, red = kinds(text)
    assert red.counts.get(kind) == 1, red.counts


@pytest.mark.parametrize("text", [
    "order 1234 5678 9012 3456 shipped",      # fails Luhn
    "0000 0000 0000 0000",                    # passes Luhn, but one repeated digit
    "ssn 000-12-3456", "ssn 666-12-3456", "ssn 900-12-3456", "ssn 123-00-4567",
    "GB00 WEST 1234 5698 7654 32",            # bad IBAN checksum
    "localhost 127.0.0.1 and 0.0.0.0",
    "version 1.2.3.4.5",
    "the year 2027 and 42 apples",
    "call 555-0000",                          # not a valid number for the region
])
def test_rules_do_not_fire_on(text):
    out, red = kinds(text)
    assert out == text, red.counts


def test_validators():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_ok("GB82WEST12345698765432") and not iban_ok("GB82WEST12345698765433")


# ---------------------------------------------------------------- evasion

@pytest.mark.parametrize("text", [
    "card ４１１１ １１１１ １１１１ １１１１",               # fullwidth digits
    "card 4111\u200b1111\u200b1111\u200b1111",               # zero-width spaces
    "card 4\u0336111 1111 1111 1111",                        # combining overlay
    "mail j\u00adohn@exam\u2060ple.com",                     # soft hyphen, word joiner
    "mail ｊｏｈｎ＠ｅｘａｍｐｌｅ．ｃｏｍ",
    "ssn \u202e123-45-6789\u202c",                          # bidi override
])
def test_obfuscated_pii_is_found_and_fully_covered(text):
    out, red = kinds(text)
    assert sum(red.counts.values()) == 1, red.counts
    # the whole obfuscated value is replaced, including the invisible characters
    # inside it; nothing of it is left around the placeholder
    prefix = text.split(" ", 1)[0]
    assert out.startswith(prefix + " [[") and out.endswith("]]"), out


def test_same_value_different_spelling_same_placeholder():
    out, red = kinds("a 4111 1111 1111 1111 b 4111111111111111 c ４１１１-1111-1111-1111")
    assert len(red.issued) == 1 and red.counts["CREDIT_CARD"] == 3


def test_placeholders_depend_on_the_key():
    a, _ = kinds("x@example.com")
    b, _ = kinds("x@example.com")
    assert a != b


def test_offsets_map_back_to_the_original():
    v = TextView.of("a\u200bb\uff11c")
    assert v.text == "ab1c"
    assert v.to_original(1, 3) == (1, 4)   # the zero-width space next to it goes too


# ------------------------------------------------------------ model spans

def test_model_span_around_a_rule_span_keeps_both():
    text = "Maria Garcia maria@example.com"
    spans = [Span(0, len(text), "PERSON", 0.8, "gliner"),
             Span(13, len(text), "EMAIL", 1.0, "rule")]
    got = resolve(spans, text)
    assert [(s.kind, text[s.start:s.end]) for s in got] == [
        ("PERSON", "Maria Garcia"), ("EMAIL", "maria@example.com")]


def test_ner_results_are_used():
    from conftest import NameNer
    out, red = kinds("Maria Garcia called", ner=NameNer())
    assert red.counts == {"PERSON": 1} and "Maria" not in out


def test_ner_failure_propagates():
    from conftest import NameNer
    with pytest.raises(RuntimeError):
        kinds("hello there", ner=NameNer(fail=True))


# -------------------------------------------------------------- lookalikes

@pytest.mark.parametrize("text", [
    "[[EMAIL:1b4e28ba-2fa1-8d3b-883f-0dd2b6e2a6c3]]",
    "[ [ email : 1B4E28BA-2FA1-4D3B-883F-0DD2B6E2A6C3 ] ]",
    "\uff3b\uff3bEMAIL\uff1a1b4e28ba2fa18d3b883f0dd2b6e2a6c3\uff3d\uff3d",
    "\u27e6EMAIL:1b4e28ba-2fa1-8d3b-883f-0dd2b6e2a6c3\u27e7",
])
def test_placeholder_lookalikes_in_input_are_neutralised(text):
    out, red = kinds(f"see {text} ok")
    assert out == f"see {LOOKALIKE_TEXT} ok" and red.lookalikes == 1


def test_rules_are_the_default_set():
    names = {d.name for d in default_rules()}
    assert {"email", "credit card", "iban", "phone", "jwt"} <= names
