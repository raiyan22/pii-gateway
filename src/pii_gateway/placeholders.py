"""Placeholders: [[KIND:uuid]].

The UUID is an HMAC of the value, under a key derived for the caller:

    scope_key = HMAC(master_key, "scope" || H(credential) || session)
    uuid      = HMAC(scope_key, kind || canonical(value))[:16], as a version-8 UUID

So the same email gets the same placeholder on every turn of a conversation (the model
can tell "same person" from "different person"), a different caller gets a different
placeholder for the same email (placeholders can't be used to link users), and nobody
without the key can test guesses. A plain hash would not do: phone numbers, SSNs and
dates of birth have so few possible values that every one of them can be hashed in
minutes.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
import uuid

PLACEHOLDER = re.compile(
    r"\[\[([A-Z][A-Z_]{1,31}):([0-9a-f]{8}-[0-9a-f]{4}-8[0-9a-f]{3}-[89ab][0-9a-f]{3}-"
    r"[0-9a-f]{12})\]\]")

# Anything in incoming text that a model could turn into a placeholder by tidying it
# up: other bracket characters, spaces, upper-case hex, any UUID version.
LOOKALIKE = re.compile(
    r"[\[\u27e6\uff3b]\s*[\[\u27e6\uff3b]?\s*[A-Za-z_]{2,32}\s*[:\uff1a]\s*"
    r"[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}"
    r"(?:\s*[\]\u27e7\uff3d]){0,2}")

MAX_LEN = 2 + 32 + 1 + 36 + 2


def canonical(kind: str, value: str) -> str:
    """The form two spellings of the same value share."""
    v = unicodedata.normalize("NFKC", value)
    if kind in ("CREDIT_CARD", "US_SSN", "PHONE", "ID_NUMBER", "BANK_ACCOUNT"):
        digits = re.sub(r"[^0-9A-Za-z]", "", v).upper()
        return digits or v
    if kind == "IBAN":
        return v.replace(" ", "").upper()
    if kind in ("EMAIL", "USERNAME"):
        return v.strip().casefold()
    if kind == "IP_ADDRESS":
        import ipaddress
        try:
            return str(ipaddress.ip_address(v.strip()))
        except ValueError:
            return v.strip()
    if kind in ("SECRET", "CREDENTIAL"):
        return v
    return " ".join(v.split()).casefold()


def scope_key(master: bytes, credential: str, session: str = "") -> bytes:
    cred = hashlib.sha256(credential.encode("utf-8")).digest()
    msg = b"scope\x00" + cred + b"\x00" + session.encode("utf-8")
    return hmac.new(master, msg, hashlib.sha256).digest()


def mint(key: bytes, kind: str, value: str) -> str:
    msg = kind.encode() + b"\x00" + canonical(kind, value).encode("utf-8")
    raw = bytearray(hmac.new(key, msg, hashlib.sha256).digest()[:16])
    raw[6] = (raw[6] & 0x0F) | 0x80      # version 8 (RFC 9562: custom)
    raw[8] = (raw[8] & 0x3F) | 0x80      # RFC variant
    return f"[[{kind}:{uuid.UUID(bytes=bytes(raw))}]]"


def could_be_prefix(s: str) -> bool:
    """True if `s` is a strict prefix of some placeholder, i.e. more text could turn
    it into one. Used to hold back the tail of a streamed chunk."""
    if not s or len(s) >= MAX_LEN or not s.startswith("["):
        return False
    if len(s) == 1:
        return True
    if s[1] != "[":
        return False
    rest = s[2:]
    m = re.match(r"[A-Z][A-Z_]{0,31}", rest)
    if not m:
        return rest == ""
    kind_len = m.end()
    if kind_len == len(rest):
        return True
    if rest[kind_len] != ":" or kind_len < 2:
        return False
    tail = rest[kind_len + 1:]
    shape = "xxxxxxxx-xxxx-8xxx-Vxxx-xxxxxxxxxxxx]]"
    if len(tail) >= len(shape):
        return False
    for c, want in zip(tail, shape):
        if want == "x":
            ok = c in "0123456789abcdef"
        elif want == "V":
            ok = c in "89ab"
        else:
            ok = c == want
        if not ok:
            return False
    return True
