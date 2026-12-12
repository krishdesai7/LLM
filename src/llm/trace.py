"""Local run manifests. Hash private input instead of duplicating provider payloads."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


@cache
def revision() -> dict[str, str]:
    root = Path(__file__).parent
    lock = root.parents[1] / "uv.lock"
    return {
        "code": digest(
            {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*.py")
            }
        ),
        "lock": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.is_file()
        else "unknown",
        "sdk": version("openai"),
    }


class Trace:
    def __init__(self, sink: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.sink = sink
        self.started = time.monotonic()

    def emit(self, run: str, event: str, **fields: Any) -> None:
        if self.sink is None:
            return
        record = {
            "version": 1,
            "run": run,
            "event": event,
            "at": time.monotonic() - self.started,
            **fields,
        }
        if event == "start":
            record.update(revision(), utc=datetime.now(UTC).isoformat())
        self.sink(record)
