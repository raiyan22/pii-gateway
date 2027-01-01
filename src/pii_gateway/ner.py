"""Names, addresses and other free-form PII, found with a GLiNER model.

Rules can't find a person's name. GLiNER is a small span-extraction model that takes
the entity labels as text at inference time; urchade/gliner_multi_pii-v1 (Apache-2.0)
was fine-tuned for PII in several languages. It runs on CPU.

GLiNER reads a limited window (384 subword tokens for this model), so long text is
cut into overlapping word windows and the results are merged.
"""

from __future__ import annotations

import re
import threading
from typing import Iterable, Optional

from .detectors import Span

DEFAULT_MODEL = "urchade/gliner_multi_pii-v1"

# GLiNER label -> our kind. Labels that rules already cover well (email, card,
# IBAN, phone) are left to the rules: their checks are exact, the model's aren't.
LABELS: dict[str, str] = {
    "person": "PERSON",
    "address": "ADDRESS",
    "date of birth": "DATE_OF_BIRTH",
    "passport number": "ID_NUMBER",
    "driver's license number": "ID_NUMBER",
    "national id number": "ID_NUMBER",
    "tax identification number": "ID_NUMBER",
    "social security number": "ID_NUMBER",
    "health insurance id number": "ID_NUMBER",
    "bank account number": "BANK_ACCOUNT",
    "medical condition": "HEALTH",
    "username": "USERNAME",
    "license plate number": "ID_NUMBER",
}

_WORD = re.compile(r"\S+")


def windows(text: str, size: int = 200, overlap: int = 40) -> Iterable[tuple[int, int]]:
    """Character ranges covering `text` in windows of `size` words that overlap by
    `overlap` words, so an entity cut by one window boundary is whole in the next."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    words = [m.span() for m in _WORD.finditer(text)]
    if not words:
        return
    i = 0
    while True:
        j = min(i + size, len(words))
        yield words[i][0], words[j - 1][1]
        if j == len(words):
            return
        i = j - overlap


class Gliner:
    name = "gliner"

    def __init__(self, model: str = DEFAULT_MODEL, threshold: float = 0.5,
                 labels: Optional[dict[str, str]] = None, window_words: int = 200) -> None:
        self.model_name = model
        self.threshold = threshold
        self.labels = dict(labels or LABELS)
        self.window_words = window_words
        self._model = None
        self._lock = threading.Lock()   # the model isn't safe to call from two threads

    def load(self) -> None:
        if self._model is None:
            from gliner import GLiNER  # heavy import: torch, transformers
            self._model = GLiNER.from_pretrained(self.model_name)
            self._model.eval()

    def find(self, text: str) -> Iterable[Span]:
        if not text.strip():
            return []
        self.load()
        out: list[Span] = []
        names = list(self.labels)
        with self._lock:
            for ws, we in windows(text, self.window_words, self.window_words // 5):
                chunk = text[ws:we]
                for ent in self._model.predict_entities(chunk, names, threshold=self.threshold):
                    kind = self.labels.get(ent["label"])
                    if kind is None:
                        continue
                    s, e = ws + int(ent["start"]), ws + int(ent["end"])
                    if s < e:
                        out.append(Span(s, e, kind, float(ent["score"]), self.name))
        return out
