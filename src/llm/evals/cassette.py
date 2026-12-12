"""A recorded web, so every model in an eval reads the same pages.

While a :class:`Cassette` is active (it sets ``web.recorder``), every page
read and search the tools make goes through it. In the default mode a
response already recorded is replayed, and anything new is fetched live and
added, so models that visit the same pages see the same thing, while one that
explores further still can. Errors are recorded too: a site that blocked the
first model blocks every model.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal, Self

from .. import web
from ..registry import LLMError

if TYPE_CHECKING:
    from _thread import lock
    from pathlib import Path
    from types import TracebackType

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
        self._outer: web.Network | None = None

    def __enter__(self) -> Self:
        # A fresh recording replaces the old one even if it ends up empty.
        self._changed: bool = self.mode == "record"
        if self.mode != "record" and self.path.is_file():
            saved: dict[str, Any] = _load_cassette(self.path)
            for kind in self._entries:
                section: Any = saved.get(kind, {})
                if not isinstance(section, dict):
                    msg: str = f"invalid cassette section {kind!r} at {self.path}"
                    raise SuiteError(msg)
                self._entries[kind].update(section)
        network: web.Network = self
        self._outer: Network | None = web.recorder
        web.recorder = network
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        web.recorder = self._outer
        if self._changed:
            self._save()

    # -- the two network calls, as web.Network --------------------------------

    def read(self, url: str) -> str:
        key: str = web.normalize_url(url)
        entry: dict[str, Any] | None = self._replay("read", key)
        if entry is None:
            if self.mode == "offline":
                raise web.FetchError(
                    "unreachable", url, detail="not in the recording (offline run)"
                )
            entry = self._live("read", key, fetch=lambda: {"text": web.live_read(url)})
        if "error" in entry:
            raise _error(recorded=entry["error"])
        return entry["text"]

    def search(
        self, query: str, *, count: int = web.DEFAULT_RESULTS
    ) -> list[web.Result]:
        key = f"{' '.join(query.casefold().split())}|{count}"
        entry = self._replay("search", key)
        if entry is None:
            if self.mode == "offline":
                msg = f"search for {query!r} is not in the recording (offline run)"
                raise web.WebError(msg)
            entry = self._live(
                "search",
                key,
                lambda: {
                    "results": [asdict(r) for r in web.live_search(query, count=count)]
                },
            )
        if "error" in entry:
            raise _error(entry["error"])
        return [web.Result(**result) for result in entry["results"]]

    # -- bookkeeping ----------------------------------------------------------------

    def _replay(self, kind: str, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._entries[kind].get(key)

    def _live(self, kind: str, key: str, fetch: Any) -> dict[str, Any]:
        """Fetch live and record the outcome, an error included."""
        try:
            entry = fetch()
        except web.WebError as exc:
            entry = {"error": _recorded(exc)}
        with self._lock:
            self._entries[kind][key] = entry
            self._changed = True
        return entry

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".json.partial")
        with self._lock:
            text = json.dumps(self._entries, ensure_ascii=False, indent=1)
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)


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
    return {"message": str(exc)}


def _error(recorded: dict[str, Any]) -> web.WebError:
    if "fetch" in recorded:
        fields = recorded["fetch"]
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
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"could not read cassette at {path}: {exc}"
        raise SuiteError(msg) from exc
    if not isinstance(saved, dict):
        msg = f"invalid cassette at {path}: expected a JSON object"
        raise SuiteError(msg)
    return saved
