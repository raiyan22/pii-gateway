"""Rule-based PII detectors. Each one finds candidates with a pattern and keeps only
those that pass a real check (Luhn, IBAN mod-97, phone-number metadata, SSN rules,
address parsing), so "4111 1111 1111 1111" is a card and "1234 5678 9012 3456" is not.

All detectors take normalised text (see textview.py) and return spans into it.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Iterable, Protocol


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str          # EMAIL, PHONE, CREDIT_CARD, ... (upper case, A-Z and _)
    score: float = 1.0
    source: str = "rule"

    @property
    def length(self) -> int:
        return self.end - self.start


class Detector(Protocol):
    name: str

    def find(self, text: str) -> Iterable[Span]: ...


# ------------------------------------------------------------------ helpers

def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = ord(d) - 48
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


_IBAN_LEN = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22,
    "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FO": 18, "FR": 27,
    "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20,
    "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24,
    "ME": 22, "MK": 19, "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24, "SC": 31,
    "SE": 24, "SI": 19, "SK": 24, "SM": 27, "ST": 25, "SV": 28, "TL": 23, "TN": 24,
    "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
}


def iban_ok(iban: str) -> bool:
    iban = iban.upper()
    if _IBAN_LEN.get(iban[:2]) != len(iban) or not iban[2:4].isdigit():
        return False
    moved = iban[4:] + iban[:4]
    num = "".join(str(int(c, 36)) for c in moved)
    return int(num) % 97 == 1


# ---------------------------------------------------------------- detectors

class Regex:
    """A pattern plus an optional check on the matched text."""

    def __init__(self, name: str, kind: str, pattern: str, check=None, group: int = 0,
                 flags: int = 0) -> None:
        self.name, self.kind = name, kind
        self.pattern = re.compile(pattern, flags)
        self.check = check
        self.group = group

    def find(self, text: str) -> Iterable[Span]:
        for m in self.pattern.finditer(text):
            s, e = m.span(self.group)
            if s == e:
                continue
            if self.check is None or self.check(m.group(self.group)):
                yield Span(s, e, self.kind, 1.0, self.name)


def _card_ok(s: str) -> bool:
    d = re.sub(r"\D", "", s)
    return 13 <= len(d) <= 19 and luhn_ok(d) and len(set(d)) > 1


def _ssn_ok(s: str) -> bool:
    a, g, n = re.split(r"[- ]", s)
    return a not in ("000", "666") and not a.startswith("9") and g != "00" and n != "0000"


def _ip_ok(s: str) -> bool:
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return False
    # Loopback/unspecified addresses identify nobody; everything else (private
    # ranges included) can point at a person's machine or network.
    return not (ip.is_loopback or ip.is_unspecified)


_B = r"(?<![\w@.+-])"      # left boundary for tokens that may contain . + -
_E = r"(?![\w@])"

RULES: list[Regex] = [
    Regex("email", "EMAIL",
          _B + r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
          r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}" + _E),
    Regex("credit card", "CREDIT_CARD",
          r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])", _card_ok),
    Regex("iban", "IBAN",
          r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?: ?[A-Za-z0-9]){11,30}(?![A-Za-z0-9])",
          lambda s: iban_ok(s.replace(" ", ""))),
    Regex("us ssn", "US_SSN", r"(?<![\d-])\d{3}([- ])\d{2}\1\d{4}(?![\d-])", _ssn_ok),
    Regex("ipv4", "IP_ADDRESS",
          r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
          r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])", _ip_ok),
    Regex("ipv6", "IP_ADDRESS",
          r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])", _ip_ok),
    # Credentials. These aren't personal data in the legal sense, but a prompt is
    # the last place an API key should go.
    Regex("url credentials", "CREDENTIAL",
          r"\b[a-z][a-z0-9+.-]*://([^\s/@:]+:[^\s/@]+)@", group=1, flags=re.I),
    Regex("private key", "SECRET",
          r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
    Regex("aws key id", "SECRET", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    Regex("github token", "SECRET", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_\w{60,})\b"),
    Regex("slack token", "SECRET", r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    Regex("openai-style key", "SECRET", r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    Regex("google api key", "SECRET", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    Regex("jwt", "SECRET", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    Regex("bearer token", "SECRET", r"(?i)\bbearer\s+([A-Za-z0-9._~+/-]{20,}=*)", group=1),
]


class Phone:
    """Phone numbers via Google's libphonenumber metadata (the `phonenumbers`
    package). Without it, only numbers written in +CC international form are found."""

    name = "phone"

    def __init__(self, region: str = "US") -> None:
        self.region = region
        try:
            import phonenumbers
        except ImportError:   # pragma: no cover - exercised only without the extra
            phonenumbers = None
        self._pn = phonenumbers
        self._fallback = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}\d(?!\d)")

    def find(self, text: str) -> Iterable[Span]:
        if self._pn is None:
            for m in self._fallback.finditer(text):
                if 8 <= len(re.sub(r"\D", "", m.group())) <= 15:
                    yield Span(m.start(), m.end(), "PHONE", 0.9, "phone (fallback)")
            return
        pn = self._pn
        for m in pn.PhoneNumberMatcher(text, self.region, leniency=pn.Leniency.VALID):
            yield Span(m.start, m.end, "PHONE", 1.0, self.name)


def default_rules(region: str = "US") -> list:
    return [*RULES, Phone(region)]
