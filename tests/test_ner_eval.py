import os
import sys
from pathlib import Path

import pytest

from pii_gateway.ner import windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from nemotron_eval import parse_spans, wilson  # noqa: E402


def test_windows_cover_everything_with_overlap():
    text = " ".join(f"w{i}" for i in range(50))
    ws = list(windows(text, size=20, overlap=5))
    assert ws[0][0] == 0 and ws[-1][1] == len(text)
    for (a, b), (c, d) in zip(ws, ws[1:]):
        assert c < b            # consecutive windows overlap


def test_windows_edge_cases():
    assert list(windows("")) == []
    assert list(windows("one")) == [(0, 3)]
    with pytest.raises(ValueError):
        list(windows("a b", size=2, overlap=2))


def test_parse_spans_handles_python_repr_and_json():
    assert parse_spans("[{'start': 3, 'end': 8, 'label': 'first_name'}]")[0]["end"] == 8
    assert parse_spans('[{"start": 1, "end": 2, "label": "x"}]')[0]["label"] == "x"


def test_wilson():
    lo, hi = wilson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04
    assert wilson(0, 0) == (0.0, 1.0)


@pytest.mark.model
@pytest.mark.skipif(os.environ.get("PII_RUN_MODEL") != "1",
                    reason="set PII_RUN_MODEL=1 to load GLiNER (slow)")
def test_gliner_finds_a_name_and_address():
    from pii_gateway.ner import Gliner
    kinds = {s.kind for s in Gliner().find(
        "Please ship it to Maria Garcia, 221B Baker Street, London NW1 6XE.")}
    assert {"PERSON", "ADDRESS"} <= kinds
