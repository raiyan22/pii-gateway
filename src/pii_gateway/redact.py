"""Find PII in a request and swap it for placeholders.

`Redactor.text` handles one string. `Redactor.request` walks a whole JSON request
body: every string anywhere in it (keys too), not just `messages[].content`, because
PII can sit in a tool result, a function-call argument from an earlier turn, a `name`
field or `metadata`. Things the gateway can't look inside are refused rather than
passed on: images, audio and files, and prompts given as token-id arrays.

Every placeholder minted for a request is recorded in that request's `issued` map.
That map is the only thing restoring reads, and it is thrown away with the request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from . import placeholders as ph
from .detectors import Span, default_rules
from .textview import TextView

LOOKALIKE_TEXT = "[placeholder removed]"
_PRIORITY = {"lookalike": 3, "rule": 2, "ner": 1}
_MEDIA_TYPES = {"image_url", "input_image", "image", "input_audio", "audio", "file",
                "input_file", "video_url", "video"}
_TOKEN_FIELDS = {"prompt", "input"}


class Refused(Exception):
    """The request can't be made safe, so it must not be forwarded."""


@dataclass
class Redaction:
    issued: dict[str, str] = field(default_factory=dict)   # placeholder -> original
    counts: dict[str, int] = field(default_factory=dict)   # kind -> spans replaced
    lookalikes: int = 0

    def _count(self, kind: str) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1


def _tier(span: Span) -> int:
    if span.kind == "_LOOKALIKE":
        return _PRIORITY["lookalike"]
    return _PRIORITY["ner"] if span.source == "gliner" else _PRIORITY["rule"]


def resolve(spans: Iterable[Span], text: str) -> list[Span]:
    """Non-overlapping spans. Higher tiers win (lookalike > rule > model), then longer
    spans. A losing span is not thrown away: whatever part of it no winner covers is
    kept as its own span, so a model's ADDRESS that contains a rule's EMAIL still gets
    the rest of the address redacted."""
    ordered = sorted(spans, key=lambda s: (-_tier(s), -s.length, s.start))
    taken: list[tuple[int, int]] = []
    out: list[Span] = []
    for sp in ordered:
        pieces = [(sp.start, sp.end)]
        for ts, te in taken:
            nxt = []
            for ps, pe in pieces:
                if pe <= ts or ps >= te:
                    nxt.append((ps, pe))
                    continue
                if ps < ts:
                    nxt.append((ps, ts))
                if pe > te:
                    nxt.append((te, pe))
            pieces = nxt
        for ps, pe in pieces:
            frag = text[ps:pe]
            if len(frag.strip()) < (2 if sp.source == "gliner" else 1):
                continue
            # don't start or end a piece on whitespace
            ps += len(frag) - len(frag.lstrip())
            pe -= len(frag) - len(frag.rstrip())
            out.append(Span(ps, pe, sp.kind, sp.score, sp.source))
            taken.append((ps, pe))
    return sorted(out, key=lambda s: s.start)


class Redactor:
    def __init__(self, key: bytes, detectors: Optional[list] = None, ner=None,
                 allow_media: bool = False) -> None:
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("scope key must be at least 32 bytes")
        self.key = key
        self.detectors = list(detectors) if detectors is not None else default_rules()
        self.ner = ner
        self.allow_media = allow_media

    # ------------------------------------------------------------ one string

    def spans(self, view: TextView) -> list[Span]:
        text = view.text
        found: list[Span] = [Span(m.start(), m.end(), "_LOOKALIKE", 1.0, "lookalike")
                             for m in ph.LOOKALIKE.finditer(text)]
        for d in self.detectors:
            found.extend(d.find(text))
        if self.ner is not None:
            # Any failure here propagates: a request we couldn't check is not sent.
            found.extend(self.ner.find(text))
        return resolve(found, text)

    def find(self, s: str) -> list[tuple[int, int, str, str]]:
        """Spans to replace, in the original string: (start, end, kind, normalised
        value). Sorted and non-overlapping."""
        if not s:
            return []
        view = TextView.of(s)
        if not view.text:
            return []
        # Two normalised spans can map onto overlapping original ranges when one
        # original character expanded to several, or when both absorbed the same
        # invisible character; merge those.
        mapped: list[list] = []          # [orig start, orig end, kind, norm start, norm end]
        for sp in self.spans(view):
            os_, oe = view.to_original(sp.start, sp.end)
            if mapped and os_ < mapped[-1][1]:
                prev = mapped[-1]
                prev[1], prev[4] = max(prev[1], oe), max(prev[4], sp.end)
                continue
            mapped.append([os_, oe, sp.kind, sp.start, sp.end])
        return [(os_, oe, kind, view.text[ns:ne]) for os_, oe, kind, ns, ne in mapped]

    def text(self, s: str, red: Redaction) -> str:
        spans = self.find(s)
        if not spans:
            return s
        out, last = [], 0
        for os_, oe, kind, norm_value in spans:
            out.append(s[last:os_])
            if kind == "_LOOKALIKE":
                out.append(LOOKALIKE_TEXT)
                red.lookalikes += 1
            else:
                token = ph.mint(self.key, kind, norm_value)
                red.issued.setdefault(token, s[os_:oe])
                out.append(token)
                red._count(kind)
            last = oe
        out.append(s[last:])
        return "".join(out)

    # ------------------------------------------------------------- a request

    def request(self, body: Any) -> tuple[Any, Redaction]:
        red = Redaction()
        return self._walk(body, red, None), red

    def _walk(self, obj: Any, red: Redaction, key: Optional[str]) -> Any:
        if isinstance(obj, str):
            return self.text(obj, red)
        if isinstance(obj, bool) or obj is None or isinstance(obj, float):
            return obj
        if isinstance(obj, int):
            # A card or phone number can arrive as a JSON number. Small ints are
            # parameters (max_tokens, n, seed) and are left alone.
            if abs(obj) < 10 ** 7:
                return obj
            s = str(obj)
            r = self.text(s, red)
            return obj if r == s else r
        if isinstance(obj, list):
            if key in _TOKEN_FIELDS and obj and all(
                    isinstance(x, int) or (isinstance(x, list) and all(isinstance(y, int) for y in x))
                    for x in obj):
                raise Refused(f"'{key}' given as token ids; the gateway can only check text")
            return [self._walk(x, red, key) for x in obj]
        if isinstance(obj, dict):
            t = obj.get("type")
            if isinstance(t, str) and t in _MEDIA_TYPES and not self.allow_media:
                raise Refused(f"content of type '{t}' can't be checked for PII")
            out = {}
            for k, v in obj.items():
                nk = self.text(k, red) if isinstance(k, str) else k
                if nk in out:
                    raise Refused("two keys redact to the same placeholder")
                out[nk] = self._walk(v, red, k if isinstance(k, str) else None)
            return out
        raise Refused(f"unexpected JSON value of type {type(obj).__name__}")
