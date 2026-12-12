"""Replies as server-side tasks, independent of the browser that asked.

A :class:`ChatRun` drives ``ChatSession.stream`` on a worker thread, buffers
every event, and persists each message as soon as it exists. Subscribers
replay the buffer and then follow it live, so a page can leave (switch chats)
and come back mid-reply without losing anything. :class:`RunManager` keeps one
unfinished run per chat and cancels runs whose page stopped sending heartbeats.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import closing, suppress
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from openai import OpenAIError

from .. import reddit
from ..chat import Message, Outcome, TurnState
from ..registry import LLMError
from ..trace import Trace

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from ..chat import ChatSession
    from .store import ChatStore

__all__ = ["ChatRun", "RunBusyError", "RunManager"]

#: How long a page may go without a heartbeat before its replies are cancelled.
GRACE_SECONDS = 15.0


class RunBusyError(Exception):
    """The chat already has a reply in progress."""


class ChatRun:
    """One reply, from the user's prompt to the final ``done`` event.

    Events are dicts with a ``seq`` (their index in :attr:`events`) and a
    ``type``: ``text``, ``reasoning``, ``tool_call``, ``tool_result`` or
    ``notice`` (each with ``text``), then optionally ``usage`` and ``error``,
    and always a last ``done``. Notice/usage/error events are intentionally
    ephemeral live-stream telemetry and are not written to ``store``.
    """

    def __init__(
        self,
        chat_id: str,
        session: ChatSession,
        store: ChatStore,
        prompt: str,
        owner: str,
        *,
        prepare: Callable[[], None] | None = None,
    ) -> None:
        self.chat_id = chat_id
        self.session = session
        self.store = store
        self.prompt = prompt
        self.turn = TurnState()
        self.owner = owner
        self._prepare = prepare
        self._prepare_thread: threading.Thread | None = None
        self._user_persisted = False
        self._startup_error: Exception | None = None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._listeners = 0
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._work, name=f"reply-{chat_id}", daemon=True
        )

    @property
    def finished(self) -> bool:
        return self._done.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def listening(self) -> bool:
        """Whether any page has this reply's stream open right now."""
        with self._lock:
            return self._listeners > 0

    def start(self) -> None:
        try:
            self.store.append_message(
                self.chat_id, Message("user", self.prompt, turn=self.turn)
            )
            self._user_persisted = True
        # ruff: ignore[blind-except] - worker emits error and done events instead
        except Exception as exc:
            self._startup_error = exc
        if self._prepare is not None:
            self._prepare_thread = threading.Thread(
                target=self._run_prepare, name=f"prepare-{self.chat_id}", daemon=True
            )
            self._prepare_thread.start()
        self._thread.start()

    def _run_prepare(self) -> None:
        if self._prepare is None:
            return
        with suppress(Exception):
            self._prepare()

    def cancel(self) -> None:
        """Stop after the next streamed fragment; what arrived is kept."""
        self._cancel.set()

    async def subscribe(self, after: int = 0) -> AsyncGenerator[dict[str, Any]]:
        """Yield events from index ``after`` on, ending after ``done``."""
        loop = asyncio.get_running_loop()
        wake = asyncio.Event()
        entry = (loop, wake)
        with self._lock:
            self._waiters.append(entry)
            self._listeners += 1
        index = max(after, 0)
        try:
            while True:
                wake.clear()
                with self._lock:
                    fresh = self.events[index:]
                    ended = bool(self.events) and self.events[-1]["type"] == "done"
                for event in fresh:
                    yield event
                    index += 1
                    if event["type"] == "done":
                        return
                if not fresh:
                    if ended:
                        return
                    await wake.wait()
        finally:
            with self._lock:
                self._waiters.remove(entry)
                self._listeners -= 1

    # -- worker thread --------------------------------------------------------

    def _work(self) -> None:
        session = self.session
        persisted = len(session.messages) + (1 if self._user_persisted else 0)
        started_at = time.monotonic()
        try:
            if self._startup_error is not None:
                raise self._startup_error
            session.cancel = self._cancel
            session.trace = Trace(
                lambda event: self.store.append_trace(self.chat_id, event)
            )
            with (
                reddit.cancel_on(self._cancel),
                closing(session.stream(self.prompt, turn=self.turn)) as stream,
            ):
                for delta in stream:
                    event: dict[str, Any] = {
                        "type": delta.kind,
                        "text": delta.text,
                    }
                    if delta.call_id:
                        event["call_id"] = delta.call_id
                        event["parent_call_id"] = delta.parent_call_id
                        event["run_id"] = self.turn.id
                    if delta.replacement is not None:
                        event["replacement"] = delta.replacement
                    if delta.kind in ("reasoning", "text", "tool_call", "error"):
                        event["at"] = round(time.monotonic() - started_at, 3)
                    self._emit(event)
                    if delta.kind not in ("text", "reasoning"):
                        persisted = self._flush(persisted)
                    if self._cancel.is_set():
                        break
        except (OpenAIError, LLMError) as exc:
            self.turn.outcome = Outcome.FAILED
            self._emit(
                {
                    "type": "error",
                    "text": f"{type(exc).__name__}: {exc}",
                    "at": round(time.monotonic() - started_at, 3),
                }
            )
        # ruff: ignore[blind-except] - a worker must always end with `done`
        except Exception as exc:
            self.turn.outcome = Outcome.FAILED
            self._emit(
                {
                    "type": "error",
                    "text": f"{type(exc).__name__}: {exc}",
                    "at": round(time.monotonic() - started_at, 3),
                }
            )
        finally:
            session.trace = Trace()
            session.cancel = threading.Event()
            self._show_partial(session)
            self._finish(persisted)

    def _show_partial(self, session: ChatSession) -> None:
        if (
            session.messages
            and session.messages[-1].content.startswith("Stopped: partial research.")
            and self.turn.outcome == Outcome.FAILED
        ):
            self._emit({"type": "text", "text": session.messages[-1].content})

    def _finish(self, persisted: int) -> None:
        """Save what is left and end the run. ``done`` is sent no matter what."""
        try:
            self._answer_unrun_tool_calls()
            self._flush(persisted)
            if self._user_persisted:
                self.store.finish_turn(self.chat_id, self.turn)
        # ruff: ignore[blind-except] - nothing may stop the run ending with `done`
        except Exception as exc:
            self._emit({"type": "error", "text": f"could not save chat: {exc}"})
        finally:
            if self._prepare_thread is not None:
                self._prepare_thread.join(timeout=10.0)
            usage = self.session.last_usage
            if usage is not None and usage.total:
                self._emit(
                    {
                        "type": "usage",
                        "prompt": usage.prompt_tokens,
                        "completion": usage.completion_tokens,
                    }
                )
            self._emit(
                {
                    "type": "done",
                    "cancelled": self._cancel.is_set(),
                    "outcome": self.turn.outcome,
                    "workers": self.turn.workers,
                    **(
                        {
                            "snapshots": asdict(self.turn)["snapshots"],
                            "used": self.turn.used,
                        }
                        if self.turn.snapshots
                        else {}
                    ),
                }
            )
            self._done.set()

    def _answer_unrun_tool_calls(self) -> None:
        """Reply to tool requests that Stop (or an error) cut off before they ran.

        The API rejects a request whose last assistant message asks for tools
        that were never answered, which would break every later reply in this
        chat for as long as the session lives.
        """
        messages = self.session.messages
        last = next(
            (i for i in reversed(range(len(messages))) if messages[i].tool_calls), None
        )
        if last is None:
            return
        answered = {m.tool_call_id for m in messages[last + 1 :] if m.role == "tool"}
        for call in messages[last].tool_calls:
            if call.id not in answered:
                note = "Error: cancelled before this tool ran"
                messages.append(Message("tool", note, tool_call_id=call.id))

    def _flush(self, persisted: int) -> int:
        """Append any session messages not yet on disk; return the new count."""
        pending = self.session.messages[persisted:]
        for message in pending:
            self.store.append_message(self.chat_id, message)
        return persisted + len(pending)

    def _emit(self, event: dict[str, Any]) -> None:
        with self._lock:
            stamped = {"seq": len(self.events), **event}
            self.events.append(stamped)
            waiters = list(self._waiters)
        for loop, wake in waiters:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:  # that subscriber's loop has already closed
                continue


class RunManager:
    """The unfinished runs, one per chat, plus who is still watching them."""

    def __init__(
        self,
        grace_seconds: float = GRACE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._grace = grace_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._runs: dict[str, ChatRun] = {}
        self._beats: dict[str, float] = {}

    def start(
        self,
        chat_id: str,
        session: ChatSession,
        store: ChatStore,
        prompt: str,
        owner: str,
        *,
        prepare: Callable[[], None] | None = None,
        fresh: bool = False,
    ) -> ChatRun:
        with self._lock:
            current = self._runs.get(chat_id)
            if current is not None and not current.finished:
                raise RunBusyError(chat_id)
            run = ChatRun(chat_id, session, store, prompt, owner, prepare=prepare)
            run.turn.fresh = fresh
            self._runs[chat_id] = run
            self._beats[owner] = self._clock()
        run.start()
        return run

    def get(self, chat_id: str) -> ChatRun | None:
        """The chat's reply in progress, if any."""
        with self._lock:
            run = self._runs.get(chat_id)
        return run if run is not None and not run.finished else None

    def running_ids(self) -> set[str]:
        with self._lock:
            return {cid for cid, run in self._runs.items() if not run.finished}

    def heartbeat(self, owner: str) -> None:
        with self._lock:
            self._beats[owner] = self._clock()

    def reap(self) -> None:
        """Cancel orphaned replies and evict finished runs and stale beats."""
        now = self._clock()
        with self._lock:
            active = [
                (run, run.owner) for run in self._runs.values() if not run.finished
            ]
            beats = dict(self._beats)
            self._evict_locked(now)
        for run, owner in active:
            if run.listening:
                continue  # a page with the stream open is there, timers or not
            if now - beats.get(owner, 0.0) > self._grace:
                run.cancel()

    def _evict_locked(self, now: float) -> None:
        finished = [
            cid for cid, run in self._runs.items() if run.finished and not run.listening
        ]
        for cid in finished:
            del self._runs[cid]
        active_owners = {run.owner for run in self._runs.values() if not run.finished}
        stale_after = max(self._grace * 4, 60.0)
        stale_owners = [
            owner
            for owner, seen_at in self._beats.items()
            if owner not in active_owners and now - seen_at > stale_after
        ]
        for owner in stale_owners:
            del self._beats[owner]

    def adopt(self, run: ChatRun, owner: str) -> None:
        """Hand a reply to the page that has just attached to it."""
        with self._lock:
            run.owner = owner
            self._beats[owner] = self._clock()
