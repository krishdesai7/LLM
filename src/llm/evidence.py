"""Immutable observed passages, separate from the mutable live page cache."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

from . import repair, web

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .chat import ToolCall

CITE = re.compile(r"\[(S(?:[0-9a-fA-F]{16}|[0-9]+))\](?!\()")
READS = ("fetch_url", "find_in_page", "web_search")


@dataclass(frozen=True, slots=True)
class Snapshot:
    id: str
    call: str
    tool: str
    target: str
    locator: str
    text: str
    observed: str
    sha256: str
    worker: str
    destination: str
    document: str

    @property
    def lead(self) -> bool:
        return self.tool == "web_search"

    def label(self) -> str:
        kind = "lead only" if self.lead else "passage"
        return f"{self.id} {kind} {self.target[:200]} {self.locator[:100]}"

    @classmethod
    def load(cls, raw: dict[str, Any]) -> Snapshot:
        if not all(isinstance(v, str) for v in raw.values()):
            raise ValueError("invalid snapshot fields")
        snapshot = cls(**raw)
        if snapshot.sha256 != fingerprint(snapshot.text):
            raise ValueError("snapshot checksum mismatch")
        return snapshot


def search_origin() -> str:
    if web.recorder.get() is not None:
        return "cassette"
    try:
        return web.active_backend().name
    except web.WebError:
        return "unknown"


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def capture(
    call: ToolCall,
    output: str,
    worker: str | None,
    destination: str = "",
    document: str = "",
) -> Snapshot | None:
    tool = repair.canonical_name(call.name, READS)
    if not tool or output.startswith("Error:"):
        return None
    try:
        args, _ = repair.parse_arguments(call.arguments)
    except ValueError:
        return None
    target = str(args.get("url") or args.get("query") or "")
    locator = json.dumps(
        {k: v for k, v in args.items() if k != "url"}, ensure_ascii=False
    )
    return Snapshot(
        "S" + call.local_id[:16],
        call.local_id,
        tool,
        target,
        locator,
        output,
        datetime.now(UTC).isoformat(),
        fingerprint(output),
        worker or "",
        destination,
        document,
    )


def resolve(text: str, sources: Mapping[str, Snapshot]) -> str:
    def link(match: re.Match[str]) -> str:
        key = match[1]
        row = sources.get(key)
        if row is None or row.lead:
            return f"[{key} · unverified]"
        url = row.destination or row.target
        try:
            parsed = urlsplit(url)
            if parsed.scheme in ("https", "http") and parsed.hostname:
                safe = quote(url, safe=":/?#&=%+;,@")
                return f"[{key}]({safe})"
        except ValueError:
            pass
        return f"[{key} · unavailable]"

    return CITE.sub(link, text)


def page(text: str, cursor: int) -> str:
    if type(cursor) is not int or cursor < 0 or cursor > len(text):
        raise ValueError("cursor must be a valid character offset")
    end = cursor + 6000
    return text[cursor:end] + (f"\n[next cursor {end}]" if end < len(text) else "")
