"""Chats on disk: one append-only JSON Lines file per conversation.

Every line is an object with a ``type``: ``meta`` (first line), ``settings``
(written at creation and again whenever the user changes one; the latest
wins), ``message``, ``turn_end`` (root and worker outcomes), or ``spent`` (money
the chat cost, as measured by :mod:`llm.gui.meter`; the cost is their sum).
Stream-only ``notice``, ``usage``, and ``error`` events live only on active
:class:`~llm.gui.runs.ChatRun` buffers and are intentionally omitted from disk
so reloaded LLM context stays clean. Appending never rewrites earlier bytes, so
a crash can at worst truncate the last line, which loading ignores.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..chat import Message, Outcome, ToolCall, TurnState
from ..depth import DEFAULT, DepthName, parse
from ..evidence import Snapshot

__all__ = [
    "ChatNotFoundError",
    "ChatStore",
    "ChatSummary",
    "Settings",
    "StoredChat",
    "default_root",
    "title_of",
]

_ID = re.compile(r"[0-9A-Za-z_-]+")
_ROLES = ("system", "user", "assistant", "tool")
_TITLE_CHARS = 60


class ChatNotFoundError(LookupError):
    """No such chat, or the id is not one this store would ever issue."""


@dataclass(frozen=True, slots=True)
class Settings:
    """What the page can change about a chat after it starts."""

    model: str
    system: str | None = None
    temperature: float | None = None
    web: bool = False
    depth: DepthName = DEFAULT


@dataclass(frozen=True, slots=True)
class ChatSummary:
    id: str
    title: str
    updated: float
    model: str


@dataclass(slots=True)
class StoredChat:
    id: str
    created: float
    updated: float
    settings: Settings
    messages: list[Message]
    spent: float = 0.0


def default_root() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "share"
    return root / "llm" / "chats"


class ChatStore:
    """Reads and appends chat files under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._chat_locks: dict[str, threading.Lock] = {}
        # path stem -> (mtime_ns, size) it was read at, and what it summarised to
        # (None: not a usable chat). Lets the sidebar skip files that didn't change.
        self._seen: dict[str, tuple[tuple[int, int], ChatSummary | None]] = {}
        self._spent: dict[str, tuple[tuple[int, int], float]] = {}

    def _lock_for(self, chat_id: str) -> threading.Lock:
        with self._lock:
            return self._chat_locks.setdefault(chat_id, threading.Lock())

    def create(self, settings: Settings) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = _line(_settings_to_dict(settings))
        for _ in range(8):
            chat_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"
            meta = {"type": "meta", "id": chat_id, "created": time.time()}
            line = _line(meta) + payload
            path = self._path(chat_id)
            try:
                with path.open("x", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                    info = os.fstat(handle.fileno())
            except FileExistsError:
                continue
            with self._lock:
                self._spent[chat_id] = ((info.st_mtime_ns, info.st_size), 0.0)
            return chat_id
        msg = "could not allocate a unique chat id"
        raise RuntimeError(msg)

    def append_message(self, chat_id: str, message: Message) -> None:
        self._append(chat_id, _message_to_dict(message))

    def append_trace(self, chat_id: str, event: dict[str, Any]) -> None:
        self._append(chat_id, {"type": "trace", **event})

    def finish_turn(self, chat_id: str, turn: TurnState) -> None:
        self._append(
            chat_id,
            {
                "type": "turn_end",
                "turn_id": turn.id,
                "outcome": turn.outcome,
                "workers": turn.workers,
                "used": turn.used,
            },
        )

    def set_settings(self, chat_id: str, settings: Settings) -> None:
        self._append(chat_id, _settings_to_dict(settings))

    def add_spent(self, chat_id: str, amount: float) -> None:
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
        ):
            msg = f"spent amount must be a finite number, got {amount!r}"
            raise ValueError(msg)
        with self._lock_for(chat_id):
            stamp = self._append_locked(chat_id, {"type": "spent", "amount": amount})
            with self._lock:
                if chat_id in self._spent:
                    self._spent[chat_id] = (stamp, self._spent[chat_id][1] + amount)

    def spent_of(self, chat_id: str) -> float:
        """Total spent for ``chat_id``, reusing the cached value when unchanged."""
        path = self._path(chat_id)
        try:
            info = path.stat()
        except OSError:
            raise ChatNotFoundError(chat_id) from None
        stamp = (info.st_mtime_ns, info.st_size)
        with self._lock:
            cached = self._spent.get(chat_id)
            if cached is not None and cached[0] == stamp:
                return cached[1]
        return self.load(chat_id).spent

    def summary(self, chat_id: str) -> ChatSummary:
        """Metadata summary for ``chat_id``, cached by mtime/size."""
        path = self._path(chat_id)
        entry = self._entry(path)
        if entry is None or entry[1] is None:
            raise ChatNotFoundError(chat_id)
        with self._lock:
            self._seen[chat_id] = entry
        return entry[1]

    def load(self, chat_id: str) -> StoredChat:
        path = self._path(chat_id)
        try:
            info = path.stat()
        except OSError:
            raise ChatNotFoundError(chat_id) from None
        stored = _parse(path)
        if stored is None:
            raise ChatNotFoundError(chat_id)
        stamp = (info.st_mtime_ns, info.st_size)
        with self._lock:
            self._spent[chat_id] = (stamp, stored.spent)
        return stored

    def summaries(self) -> list[ChatSummary]:
        """Every readable chat, most recently updated first.

        Only files whose size or mtime changed since the last call are re-read.
        """
        if not self.root.is_dir():
            with self._lock:
                self._seen = {}
            return []
        seen: dict[str, tuple[tuple[int, int], ChatSummary | None]] = {}
        for path in self.root.glob("*.jsonl"):
            if _ID.fullmatch(path.stem) and (entry := self._entry(path)) is not None:
                seen[path.stem] = entry
        with self._lock:
            self._seen = seen
        found = [summary for _, summary in seen.values() if summary is not None]
        return sorted(found, key=lambda summary: summary.updated, reverse=True)

    def _entry(self, path: Path) -> tuple[tuple[int, int], ChatSummary | None] | None:
        try:
            info = path.stat()
        except OSError:
            return None
        stamp = (info.st_mtime_ns, info.st_size)
        with self._lock:
            known = self._seen.get(path.stem)
        if known is not None and known[0] == stamp:
            return known
        stored = _parse(path)
        summary = (
            None
            if stored is None
            else ChatSummary(
                stored.id,
                title_of(stored.messages),
                stored.updated,
                stored.settings.model,
            )
        )
        if stored is not None:
            with self._lock:
                self._spent[path.stem] = (stamp, stored.spent)
        return stamp, summary

    def delete(self, chat_id: str) -> None:
        path = self._path(chat_id)
        with self._lock_for(chat_id):
            try:
                path.unlink()
            except FileNotFoundError:
                raise ChatNotFoundError(chat_id) from None
            with self._lock:
                self._seen.pop(chat_id, None)
                self._spent.pop(chat_id, None)
                self._chat_locks.pop(chat_id, None)

    # -- internals ------------------------------------------------------------

    def _path(self, chat_id: str) -> Path:
        if not _ID.fullmatch(chat_id):
            raise ChatNotFoundError(chat_id)
        return self.root / f"{chat_id}.jsonl"

    def _append(self, chat_id: str, record: dict[str, Any]) -> None:
        with self._lock_for(chat_id):
            self._append_locked(chat_id, record)

    def _append_locked(self, chat_id: str, record: dict[str, Any]) -> tuple[int, int]:
        path = self._path(chat_id)
        if not path.is_file():
            raise ChatNotFoundError(chat_id)
        # A crash mid-write leaves a line with no newline; start on a fresh line
        # rather than gluing this record onto the fragment.
        lead = "\n" if _ends_mid_line(path) else ""
        encoded = lead + _line(record)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            info = os.fstat(handle.fileno())
        return info.st_mtime_ns, info.st_size


def _line(record: dict[str, Any]) -> str:
    # Lone surrogates (a split emoji pair from a provider) cannot be encoded;
    # they become "?" instead of failing the write. Non-finite floats are rejected.
    flat = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    return flat.encode("utf-8", errors="replace").decode("utf-8")


def _ends_mid_line(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            return False
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"


def _settings_to_dict(settings: Settings) -> dict[str, Any]:
    return {
        "type": "settings",
        "model": settings.model,
        "system": settings.system,
        "temperature": settings.temperature,
        "web": settings.web,
        "depth": settings.depth,
    }


def _message_to_dict(message: Message) -> dict[str, Any]:
    return {
        "type": "message",
        "event_id": message.event_id,
        "role": message.role,
        "turn_id": message.turn.id if message.turn else None,
        "fresh": bool(message.turn and message.turn.fresh),
        "content": message.content,
        "tool_calls": [
            {
                "id": call.id,
                "name": call.name,
                "arguments": call.arguments,
                "local_id": call.local_id,
            }
            for call in message.tool_calls
        ],
        "tool_call_id": message.tool_call_id,
        "reasoning": message.reasoning,
        "reasoning_seconds": message.reasoning_seconds,
    }


def _text(value: Any) -> str:
    """A string field; ``null`` reads as empty, anything else is damage."""
    if value is None:
        return ""
    if not isinstance(value, str):
        msg = f"expected text, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def _number(value: Any, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"expected a number, got {type(value).__name__}"
        raise TypeError(msg)
    result = float(value)
    if not math.isfinite(result):
        msg = f"expected a finite number, got {value!r}"
        raise ValueError(msg)
    return result


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _tool_call_from_dict(raw: Any) -> ToolCall:
    if not isinstance(raw, dict):
        msg = "a tool call must be an object"
        raise TypeError(msg)
    return ToolCall(
        id=_text(raw["id"]),
        name=_text(raw["name"]),
        arguments=_text(raw["arguments"]),
        local_id=_text(raw.get("local_id")),
    )


def _message_from_dict(record: dict[str, Any]) -> Message:
    role = record["role"]
    calls = record.get("tool_calls") or []
    if role not in _ROLES or not isinstance(calls, list):
        msg = "not a message"
        raise ValueError(msg)
    call_id = record.get("tool_call_id")
    turn_id = _text(record.get("turn_id"))
    return Message(
        role=role,
        turn=TurnState(turn_id, fresh=record.get("fresh") is True)
        if turn_id and role == "user"
        else None,
        content=_text(record.get("content")),
        tool_calls=[_tool_call_from_dict(call) for call in calls],
        tool_call_id=None if call_id is None else _text(call_id),
        reasoning=_text(record.get("reasoning")),
        reasoning_seconds=_number(record.get("reasoning_seconds"), 0.0),
    )


def _settings_from_dict(record: dict[str, Any]) -> Settings:
    model = record["model"]
    if not isinstance(model, str) or not model:
        msg = "a model name is required"
        raise ValueError(msg)
    system = record.get("system")
    temperature = record.get("temperature")
    return Settings(
        model=model,
        system=None if system is None else _text(system),
        temperature=None if temperature is None else _number(temperature, 0.0),
        web=bool(record.get("web")),
        depth=_depth(record.get("depth")),
    )


def _depth(value: object) -> DepthName:
    """A stored depth. Missing or unknown, as in older files, means the default."""
    try:
        return parse(value) if isinstance(value, str) else DEFAULT
    except ValueError:
        return DEFAULT


def _parse(path: Path) -> StoredChat | None:
    """Read a chat file, or ``None`` if it is not a usable chat."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
        updated = path.stat().st_mtime
    except OSError:
        return None

    # JSON permits literal Unicode line separators inside strings.
    meta, body = _fold_lines(text.split("\n"))
    if meta is None or body.settings is None:
        return None
    return StoredChat(
        id=path.stem,
        created=_number(meta.get("created"), updated)
        if _is_number(meta.get("created"))
        else updated,
        updated=updated,
        settings=body.settings,
        messages=_without_dangling_tool_calls(body.messages),
        spent=body.spent,
    )


def _fold_lines(lines: list[str]) -> tuple[dict[str, Any] | None, _Body]:
    meta: dict[str, Any] | None = None
    body = _Body()
    for raw in lines:
        if not raw.strip():
            continue
        record = _load_object(raw)
        if record is None:
            if meta is None:
                return None, body
            continue
        if meta is None:
            if record.get("type") != "meta":
                return None, body
            meta = record
        else:
            body.safe_take(record)
    return meta, body


def _load_object(raw: str) -> dict[str, Any] | None:
    try:
        record = json.loads(raw)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


@dataclass(slots=True)
class _Body:
    """What the lines after ``meta`` add up to."""

    settings: Settings | None = None
    messages: list[Message] = field(default_factory=list)
    spent: float = 0.0
    current: TurnState | None = None
    seen: set[str] = field(default_factory=set)

    def safe_take(self, record: dict[str, Any]) -> None:
        key = record.get("event_id") if record.get("type") == "message" else None
        if isinstance(key, str) and key in self.seen:
            return
        with suppress(ValueError, KeyError, TypeError):
            self.take(record)
            if isinstance(key, str) and key:
                self.seen.add(key)
                self.messages[-1].event_id = key

    def _trace(self, record: dict[str, Any], current: TurnState) -> None:
        if record.get("run") != current.id:
            return
        if record.get("event") == "snapshot" and isinstance(
            record.get("snapshot"), dict
        ):
            snapshot = Snapshot.load(record["snapshot"])
            current.snapshots.setdefault(snapshot.id, snapshot)
        if record.get("event") == "action" and record.get("admitted"):
            current.used += 1

    def take(self, record: dict[str, Any]) -> None:
        """Fold in one record; raises on a damaged one, changing nothing."""
        kind = record["type"]
        if kind == "settings":
            self.settings = _settings_from_dict(record)
        elif kind == "message":
            message = _message_from_dict(record)
            self.messages.append(message)
            if message.role == "user":
                self.current = message.turn
        elif kind == "trace" and self.current:
            self._trace(record, self.current)
        elif (
            kind == "turn_end" and self.current and record["turn_id"] == self.current.id
        ):
            workers = record.get("workers", {})
            if isinstance(workers, dict):
                parsed = {key: Outcome(value) for key, value in workers.items()}
                self.current.outcome = Outcome(record["outcome"])
                self.current.workers = parsed
                if type(record.get("used")) is int:
                    self.current.used = record["used"]
                self.current = None
        elif kind == "spent":
            self.spent += _number(record["amount"], 0.0)


def _without_dangling_tool_calls(messages: list[Message]) -> list[Message]:
    """Drop incomplete tool calls while keeping any partial assistant output.

    The API rejects a ``tool_calls`` message without a reply to each call, which
    is what a stop or crash mid-tool-run leaves behind. Keep completed siblings.
    """
    kept: list[Message] = []
    index = 0
    current = None
    while index < len(messages):
        message = messages[index]
        index += 1
        if message.role == "user":
            current = message.turn
        if not message.tool_calls:
            if message.role != "tool":
                kept.append(message)
            continue
        results: list[Message] = []
        while index < len(messages) and messages[index].role == "tool":
            results.append(messages[index])
            index += 1
        kept.extend(_recover(message, results, tracked=current is not None))
    return kept


def _recover(
    message: Message, results: list[Message], *, tracked: bool
) -> list[Message]:
    kept: list[Message] = []
    answered = {result.tool_call_id for result in results}
    requested = {call.id for call in message.tool_calls}
    if (
        (tracked or results)
        and answered <= requested
        and "" not in requested
        and len(requested) == len(message.tool_calls)
        and len(answered) == len(results)
    ):
        kept.extend([message, *results])
        kept.extend(
            Message(
                "tool",
                "Error: interrupted, outcome unknown. Inspect before retry.",
                tool_call_id=call.id,
            )
            for call in message.tool_calls
            if call.id not in answered
        )
    elif message.content or message.reasoning:
        kept.append(replace(message, tool_calls=[]))
    return kept


def title_of(messages: list[Message]) -> str:
    first = next((m.content for m in messages if m.role == "user"), "")
    flat = " ".join(first.split())
    if not flat:
        return "New chat"
    return flat if len(flat) <= _TITLE_CHARS else flat[:_TITLE_CHARS].rstrip() + "…"
