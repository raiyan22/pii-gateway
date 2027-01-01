"""pii-gateway: command line.

  pii-gateway serve [--port N] [--host H] [--no-ner]
        run the gateway. The upstream and the key come from the environment:
          PII_GATEWAY_UPSTREAM      e.g. http://127.0.0.1:8081/v1   (required)
          PII_GATEWAY_KEY           64 hex chars; without it a random key is used and
                                    placeholders change when the gateway restarts
          PII_GATEWAY_UPSTREAM_KEY  API key sent upstream instead of the client's
          PII_GATEWAY_NER           gliner | off
          PII_GATEWAY_RESTORE_TOOL_ARGS, PII_GATEWAY_ALLOW_MEDIA   1 to enable
  pii-gateway redact [FILE] [--no-ner] [--show-map]
        print FILE (or stdin) with PII replaced. --show-map prints the
        placeholder -> value map to stderr.
  pii-gateway keygen
        print a new random key for PII_GATEWAY_KEY.
"""

from __future__ import annotations

import argparse
import logging
import secrets
import sys

from .config import Settings


def _ner(disabled: bool, settings: Settings | None = None):
    if disabled or (settings and settings.ner == "off"):
        return None
    from .ner import Gliner
    if settings:
        return Gliner(settings.ner_model, settings.ner_threshold)
    return Gliner()


def cmd_serve(a) -> int:
    from .proxy import make_server
    try:
        s = Settings.from_env(port=a.port, host=a.host, ner="off" if a.no_ner else None)
    except ValueError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if s.key_is_ephemeral:
        print("warning: PII_GATEWAY_KEY not set; using a random key for this run",
              file=sys.stderr)
    if s.ner == "off":
        print("warning: NER is off; names and addresses will not be found", file=sys.stderr)
    ner = _ner(False, s)
    if ner is not None:
        print("loading NER model...", file=sys.stderr)
        ner.load()
    srv = make_server(s, ner)
    print(f"pii-gateway on http://{s.host}:{s.port}/v1 -> {s.upstream}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_redact(a) -> int:
    from .detectors import default_rules
    from .redact import Redaction, Redactor
    text = open(a.file, encoding="utf-8").read() if a.file else sys.stdin.read()
    r = Redactor(secrets.token_bytes(32), default_rules(a.region), _ner(a.no_ner))
    red = Redaction()
    print(r.text(text, red))
    for kind, n in sorted(red.counts.items()):
        print(f"redacted {kind} x{n}", file=sys.stderr)
    if a.show_map:
        for token, value in red.issued.items():
            print(f"{token} = {value}", file=sys.stderr)
    return 1 if red.issued else 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(prog="pii-gateway", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int)
    s.add_argument("--host")
    s.add_argument("--no-ner", action="store_true")
    s.set_defaults(fn=cmd_serve)
    r = sub.add_parser("redact")
    r.add_argument("file", nargs="?")
    r.add_argument("--no-ner", action="store_true")
    r.add_argument("--region", default="US")
    r.add_argument("--show-map", action="store_true")
    r.set_defaults(fn=cmd_redact)
    k = sub.add_parser("keygen")
    k.set_defaults(fn=lambda a: print(secrets.token_hex(32)) or 0)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
