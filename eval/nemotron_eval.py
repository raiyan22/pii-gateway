"""Score the redactor on nvidia/Nemotron-PII (CC BY 4.0): synthetic English documents
(forms, emails, notes, reports) with character-offset PII spans.

    python eval/nemotron_eval.py --docs 2000 --seed 7              # rules + GLiNER
    python eval/nemotron_eval.py --docs 2000 --seed 7 --no-ner     # rules only

The data is not included in the repo. It is downloaded from the Hugging Face hub on
first use (about 150 MB for the test split) into HF_HOME.

What is measured, per gold label:

  recall     share of gold spans the redactor covered, where "covered" means at
             least 90% of the span's characters ended up inside redacted text.
             A half-redacted card number still leaks, so partial hits don't count.
  leaked     share of gold PII characters left in the clear.

And over everything:

  precision  share of redacted characters that fall inside some gold span (any
             label). Over-redaction costs usefulness, not privacy.

Every rate is given with a 95% Wilson interval. Only labels the gateway claims to
handle are scored for recall (see LABELS); the rest are listed as out of scope.
The script only reads the test split, and no rule was written looking at it.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import secrets
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from pii_gateway.detectors import default_rules  # noqa: E402
from pii_gateway.redact import Redactor  # noqa: E402

# Nemotron label -> what the gateway should do with it. "rule" labels are expected
# from the rule detectors, "ner" from GLiNER; scoring runs either way.
LABELS = {
    "email": "rule", "phone_number": "rule", "ssn": "rule", "ipv4": "rule",
    "credit_debit_card": "rule", "password": "rule",
    "first_name": "ner", "last_name": "ner", "street_address": "ner",
    "date_of_birth": "ner", "medical_record_number": "ner", "account_number": "ner",
    "certificate_license_number": "ner", "license_plate": "ner", "user_name": "ner",
    "health_plan_beneficiary_number": "ner", "employee_id": "ner", "customer_id": "ner",
}
COVERED = 0.9


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def parse_spans(raw) -> list[dict]:
    if isinstance(raw, list):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return ast.literal_eval(raw)   # stored as a Python-repr string


def load(split: str):
    from datasets import load_dataset
    return load_dataset("nvidia/Nemotron-PII", split=split)


def run(docs: int, seed: int, ner: bool, split: str = "test") -> dict:
    ds = load(split)
    idx = random.Random(seed).sample(range(len(ds)), min(docs, len(ds)))
    model = None
    if ner:
        from pii_gateway.ner import Gliner
        model = Gliner()
        model.load()
    red = Redactor(secrets.token_bytes(32), default_rules("US"), model)

    hit = defaultdict(int)
    total = defaultdict(int)
    leaked_chars = defaultdict(int)
    gold_chars = defaultdict(int)
    out_of_scope = defaultdict(int)
    redacted_chars = redacted_in_gold = 0
    bad_rows = 0
    t0 = time.time()
    for i in idx:
        row = ds[i]
        text = row["text"]
        try:
            gold = parse_spans(row["spans"])
        except (ValueError, SyntaxError):
            bad_rows += 1
            continue
        mask = bytearray(len(text))
        for s, e, _kind, _v in red.find(text):
            for j in range(s, e):
                mask[j] = 1
        gold_mask = bytearray(len(text))
        for g in gold:
            s, e, label = int(g["start"]), int(g["end"]), g["label"]
            if not 0 <= s < e <= len(text):
                bad_rows += 1
                continue
            for j in range(s, e):
                gold_mask[j] = 1
            if label not in LABELS:
                out_of_scope[label] += 1
                continue
            covered = sum(mask[s:e])
            total[label] += 1
            gold_chars[label] += e - s
            leaked_chars[label] += (e - s) - covered
            if covered >= COVERED * (e - s):
                hit[label] += 1
        redacted_chars += sum(mask)
        redacted_in_gold += sum(1 for a, b in zip(mask, gold_mask) if a and b)

    per_label = {}
    for label in sorted(total):
        lo, hi = wilson(hit[label], total[label])
        per_label[label] = {
            "expected_from": LABELS[label], "spans": total[label],
            "recall": round(hit[label] / total[label], 4), "recall_ci95": [round(lo, 4), round(hi, 4)],
            "leaked_char_share": round(leaked_chars[label] / max(1, gold_chars[label]), 4),
        }
    all_hit, all_n = sum(hit.values()), sum(total.values())
    plo, phi = wilson(redacted_in_gold, redacted_chars)
    rlo, rhi = wilson(all_hit, all_n)
    return {
        "dataset": "nvidia/Nemotron-PII", "split": split, "docs": len(idx), "seed": seed,
        "ner": "urchade/gliner_multi_pii-v1" if ner else "off",
        "covered_threshold": COVERED, "bad_rows": bad_rows,
        "seconds": round(time.time() - t0, 1),
        "recall_in_scope": round(all_hit / max(1, all_n), 4), "recall_ci95": [round(rlo, 4), round(rhi, 4)],
        "precision_chars": round(redacted_in_gold / max(1, redacted_chars), 4),
        "precision_ci95": [round(plo, 4), round(phi, 4)],
        "per_label": per_label,
        "out_of_scope_spans": dict(sorted(out_of_scope.items(), key=lambda kv: -kv[1])),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-ner", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = run(a.docs, a.seed, not a.no_ner)
    name = a.out or f"nemotron-{'rules' if a.no_ner else 'rules+gliner'}.json"
    out = HERE / "results" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"recall (in scope) {res['recall_in_scope']:.3f} {res['recall_ci95']}  "
          f"precision (chars) {res['precision_chars']:.3f} {res['precision_ci95']}")
    for label, r in res["per_label"].items():
        print(f"  {label:32} n={r['spans']:5}  recall {r['recall']:.3f} {r['recall_ci95']}  "
              f"leaked {r['leaked_char_share']:.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
