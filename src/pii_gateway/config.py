"""Gateway settings. They come from environment variables (or the CLI), never from
the requests the gateway serves: a client must not be able to pick the upstream,
switch detection off or ask for tool arguments to be restored."""

from __future__ import annotations

import os
import secrets
import urllib.parse
from dataclasses import dataclass


def _flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    if v.lower() in ("1", "true", "yes", "on"):
        return True
    if v.lower() in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{name} must be 1/0, true/false, yes/no or on/off")


@dataclass(frozen=True)
class Settings:
    upstream: str                          # e.g. http://127.0.0.1:8081/v1
    master_key: bytes
    upstream_key: str = ""                 # sent upstream instead of the client's key
    ner: str = "gliner"                    # "gliner" or "off"
    ner_model: str = "urchade/gliner_multi_pii-v1"
    ner_threshold: float = 0.5
    phone_region: str = "US"
    restore_tool_args: bool = False
    allow_media: bool = False
    max_body: int = 4 * 1024 * 1024
    timeout: float = 300.0
    host: str = "127.0.0.1"
    port: int = 8790
    key_is_ephemeral: bool = False

    def __post_init__(self) -> None:
        u = urllib.parse.urlsplit(self.upstream)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("upstream must be an http(s) URL")
        if u.username or u.password or u.query or u.fragment:
            raise ValueError("upstream must not carry credentials, a query or a fragment")
        if len(self.master_key) < 32:
            raise ValueError("master key must be at least 32 bytes")
        if self.ner not in ("gliner", "off"):
            raise ValueError("ner must be 'gliner' or 'off'")
        if not 0.0 < self.ner_threshold < 1.0:
            raise ValueError("ner threshold must be between 0 and 1")

    @classmethod
    def from_env(cls, **override) -> "Settings":
        env = os.environ
        hexkey = env.get("PII_GATEWAY_KEY", "")
        ephemeral = not hexkey
        key = bytes.fromhex(hexkey) if hexkey else secrets.token_bytes(32)
        kw = dict(
            upstream=env.get("PII_GATEWAY_UPSTREAM", ""),
            master_key=key,
            upstream_key=env.get("PII_GATEWAY_UPSTREAM_KEY", ""),
            ner=env.get("PII_GATEWAY_NER", "gliner"),
            ner_model=env.get("PII_GATEWAY_NER_MODEL", "urchade/gliner_multi_pii-v1"),
            ner_threshold=float(env.get("PII_GATEWAY_NER_THRESHOLD", "0.5")),
            phone_region=env.get("PII_GATEWAY_PHONE_REGION", "US"),
            restore_tool_args=_flag("PII_GATEWAY_RESTORE_TOOL_ARGS"),
            allow_media=_flag("PII_GATEWAY_ALLOW_MEDIA"),
            max_body=int(env.get("PII_GATEWAY_MAX_BODY", str(4 * 1024 * 1024))),
            key_is_ephemeral=ephemeral,
        )
        kw.update({k: v for k, v in override.items() if v is not None})
        return cls(**kw)
