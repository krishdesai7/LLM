"""A recorded web, so every model in an eval reads the same pages.

While a :class:`Cassette` is active (it sets ``web.recorder``), every page
read and search the tools make goes through it. In the default mode a
response already recorded is replayed, and anything new is fetched live and
added, so models that visit the same pages see the same thing, while one that
explores further still can. Errors are recorded too: a site that blocked the
first model blocks every model.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from .. import web
from ..registry import LLMError

if TYPE_CHECKING:
    from _thread import lock
    from contextvars import Token
    from pathlib import Path
    from types import TracebackType
    from typing import Any, Self

    from ..web import Network

__all__: list[str] = ["Cassette", "Mode", "SuiteError"]

#: ``auto`` replays what is recorded and records what is new; ``record``
#: starts the recording afresh; ``offline`` uses only what is recorded.
type Mode = Literal["auto", "record", "offline"]


class SuiteError(LLMError):
    """A suite or cassette file is missing, unreadable, or malformed."""


class Cassette:
    """Swaps the web module's network calls for a recording, while active."""

    def __init__(self, path: Path, *, mode: Mode = "auto") -> None:
        self.path: Path = path
        self.mode: Mode = mode
        self._entries: dict[str, dict[str, Any]] = {"read": {}, "search": {}}
        self._changed = False
        # Sub-agents read from their own threads.
        self._lock: lock = threading.Lock()
        self._token: Token[Network | None] | None = None
        self._cursor: dict[tuple[str, str], int] = {}
        self._gates: dict[tuple[str, str], threading.Lock] = {}
        self.misses = 0
        self.simulated_seconds = 0.0

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self._entries, sort_keys=True).encode()
        ).hexdigest()

    def __enter__(self) -> Self:
        # A fresh recording replaces the old one even if it ends up empty.
        self._entries = {"read": {}, "search": {}}
        self._cursor.clear()
        self.misses = 0
        self.simulated_seconds = 0.0
        self._changed = self.mode == "record"
        if self.mode != "record" and self.path.is_file():
            saved: dict[str, Any] = _load_cassette(self.path)
            for kind in self._entries:
                section: Any = saved.get(kind, {})
                if not isinstance(section, dict):
                    msg: str = f"invalid cassette section {kind!r} at {self.path}"
                    raise SuiteError(msg)
                self._entries[kind].update(section)
        network: web.Network = self
        self._token = web.recorder.set(network)
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if self._token is not None:
            web.recorder.reset(self._token)
        if self._changed:
            self._save()

    # -- the two network calls, as web.Network --------------------------------

    def read(self, url: str) -> str:
        key: str = web.normalize_url(url)

        def acquire() -> dict[str, str]:
            text = web.live_read(url)
            if isinstance(text, web.Document):
                return {"text": text, "destination": text.destination}
            return {"text": text}

        entry = self._obtain("read", key, acquire)
        if entry is None:
            raise web.FetchError(
                "unreachable", url, detail="not in the recording (offline run)"
            )
        if "error" in entry:
            raise _error(recorded=entry["error"])
        if "destination" in entry:
            return web.Document(entry["text"], entry["destination"])
        return entry["text"]

    def search(
        self, query: str, *, count: int = web.DEFAULT_RESULTS
    ) -> list[web.Result]:
        key: str = f"{' '.join(query.casefold().split())}|{count}"
        entry = self._obtain(
            "search",
            key,
            lambda: {
                "results": [asdict(r) for r in web.live_search(query, count=count)]
            },
        )
        if entry is None:
            msg = "search is not in the recording (offline run)"
            raise web.RecordingMissError(msg)
        if "error" in entry:
            raise _error(recorded=entry["error"])
        return [web.Result(**result) for result in entry["results"]]

    # -- bookkeeping ----------------------------------------------------------------

    def _obtain(self, kind: str, key: str, fetch: Any) -> dict[str, Any] | None:
        identity = kind, key
        with self._lock:
            gate = self._gates.setdefault(identity, threading.Lock())
        with gate:
            raw = self._entries[kind].get(key, [])
            sequence = raw if isinstance(raw, list) else [raw]
            index = self._cursor.get(identity, 0)
            self._cursor[identity] = index + 1
            if index < len(sequence):
                return self._play(sequence[index])
            if sequence:
                last = sequence[-1]
                if self.mode == "offline" or not _transient(last):
                    return self._play(last)
            if self.mode == "offline":
                with self._lock:
                    self.misses += 1
                return None
            start = time.monotonic()
            try:
                entry: dict[str, Any] = fetch()
            except web.WebError as exc:
                entry = {"error": _recorded(exc)}
            entry["seconds"] = time.monotonic() - start
            with self._lock:
                self._entries[kind][key] = [*sequence, entry]
                self._changed = True
            return entry

    def _play(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.simulated_seconds += entry.get("seconds", 0.0)
        return entry

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial: Path = self.path.with_suffix(suffix=f".{uuid4().hex}.partial")
        with self._lock:
            text: str = json.dumps(
                obj={"version": 2, **self._entries}, ensure_ascii=False, indent=1
            )
        partial.write_text(data=text, encoding="utf-8")
        partial.replace(target=self.path)


def _transient(entry: dict[str, Any]) -> bool:
    if "error" not in entry:
        return False
    error = _error(entry["error"])
    return isinstance(error, web.FetchError) and error.retryable


def _recorded(exc: web.WebError) -> dict[str, Any]:
    if isinstance(exc, web.FetchError):
        return {
            "fetch": {
                "kind": exc.kind,
                "url": exc.url,
                "status": exc.status,
                "detail": exc.detail,
                "retry_after": exc.retry_after,
            }
        }
    return {"message": str(object=exc)}


def _error(recorded: dict[str, Any]) -> web.WebError:
    if "fetch" in recorded:
        fields: Any = recorded["fetch"]
        return web.FetchError(
            fields["kind"],
            fields["url"],
            status=fields.get("status"),
            detail=fields.get("detail") or "",
            retry_after=fields.get("retry_after"),
        )
    return web.WebError(recorded.get("message", "recorded error"))


def _load_cassette(path: Path) -> dict[str, Any]:
    try:
        saved: Any = json.loads(s=path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg: str = f"could not read cassette at {path}: {exc}"
        raise SuiteError(msg) from exc
    if not isinstance(saved, dict):
        msg = f"invalid cassette at {path}: expected a JSON object"
        raise SuiteError(msg)
    return saved
