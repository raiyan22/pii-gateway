"""A normalised view of a string that remembers where each character came from.

Detection runs on the normalised view, so PII written with fullwidth digits
("４１１１..."), split with zero-width spaces ("john\u200b@example.com") or wrapped
in bidi controls is found the same as the plain form. Replacement happens on the
original string, using the offset map to find the original characters.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Default_Ignorable_Code_Point ranges (DerivedCoreProperties.txt) plus blanks that
# render as nothing. Python's unicodedata has no property for this.
_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)


def invisible(ch: str) -> bool:
    if ch in "\n\t\r ":
        return False
    cp = ord(ch)
    for lo, hi in _IGNORABLE:
        if lo <= cp <= hi:
            return True
    # Cf format, Cc control, Mn/Me combining marks left over after NFKC (strike-
    # through overlays and the like): none of them change what a number or an
    # address is, and all of them can be used to break up a pattern.
    return unicodedata.category(ch) in ("Cf", "Cc", "Mn", "Me")


@dataclass(frozen=True)
class TextView:
    original: str
    text: str                  # normalised
    origin: tuple[int, ...]    # origin[i] = index in original of text[i]

    @classmethod
    def of(cls, s: str) -> "TextView":
        out: list[str] = []
        origin: list[int] = []
        # NFKC per character keeps the offset map exact. It folds fullwidth and
        # other compatibility forms, which is what matters here; it does not
        # compose sequences, so combining marks are dropped by `invisible` instead.
        for i, ch in enumerate(s):
            if invisible(ch):
                continue
            for c in unicodedata.normalize("NFKC", ch):
                if invisible(c):
                    continue
                out.append(c)
                origin.append(i)
        return cls(s, "".join(out), tuple(origin))

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open span of the normalised text to the original string. The
        result covers any invisible characters inside the span and directly next to
        it, so a bidi override wrapped around a value goes with the value."""
        if not (0 <= start < end <= len(self.text)):
            raise ValueError("span out of range")
        s, e = self.origin[start], self.origin[end - 1] + 1
        while s > 0 and invisible(self.original[s - 1]):
            s -= 1
        while e < len(self.original) and invisible(self.original[e]):
            e += 1
        return s, e
