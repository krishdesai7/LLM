"""The HTTP API behind the page: chats, settings, and streamed replies.

Every route sits behind :class:`~llm.gui.security.Guard`. Replies are started
here but live in :class:`~llm.gui.runs.RunManager`, so the request that carries
a reply's events is only a window onto it: closing or leaving it cancels nothing.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from litestar import Litestar, MediaType, Request, Response, delete, get, post, put
from litestar.datastructures import CacheControlHeader, State
from litestar.exceptions import ClientException, HTTPException
from litestar.middleware import DefineMiddleware
from litestar.params import FromPath, JSONBody
from litestar.response import ServerSentEvent
from litestar.static_files import create_static_files_router

from .. import balance, catalog, depth, reddit, ui
from ..registry import LLMError, Provider, Registry, UnknownModelError
from .meter import BalanceMeter
from .runs import ChatRun, RunBusyError, RunManager
from .security import Guard
from .sessions import apply_settings, build_session
from .store import ChatNotFoundError, ChatStore, Settings, StoredChat, title_of

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from ..chat import ChatSession, Message

__all__ = ["create_app"]

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class SettingsBody:
    model: str | None = None
    system: str | None = None
    temperature: float | None = None
    web: bool = False
    depth: str = depth.DEFAULT


@dataclass
class ReplyBody:
    prompt: str
    owner: str
    fresh: bool = False


@dataclass
class AttachBody:
    after: int = 0
    owner: str = ""


@dataclass
class OwnerBody:
    owner: str


MAX_CACHED_SESSIONS = 32
SESSION_IDLE_SECONDS = 1800.0


class Hub:
    """Shared state: the registry, the store, and one live session per chat."""

    def __init__(
        self,
        registry: Registry,
        store: ChatStore,
        runs: RunManager,
        reap_interval: float,
    ) -> None:
        self.registry = registry
        self.store = store
        self.runs = runs
        self.reap_interval = reap_interval
        self.meter = BalanceMeter(store)
        self._sessions: dict[str, ChatSession] = {}
        self._last_used: dict[str, float] = {}
        self._chat_locks: dict[str, threading.RLock] = {}
        self._lock = threading.Lock()

    def chat_lock(self, chat_id: str) -> threading.RLock:
        with self._lock:
            return self._chat_locks.setdefault(chat_id, threading.RLock())

    def session(self, chat_id: str) -> ChatSession:
        """The chat's live session, resuming it from disk on first use."""
        now = time.monotonic()
        with self._lock:
            cached = self._sessions.get(chat_id)
            if cached is not None:
                self._last_used[chat_id] = now
                return cached
        built = _llm(lambda: build_session(self.registry, self.store.load(chat_id)))
        with self._lock:
            session = self._sessions.setdefault(chat_id, built)
            self._last_used[chat_id] = now
            return session

    def reconfigure(self, stored: StoredChat, settings: Settings) -> None:
        """Prepare a session, persist the edit, then publish it under the chat lock."""
        with self.chat_lock(stored.id):
            if settings == stored.settings:
                return
            with self._lock:
                session = self._sessions.get(stored.id)
            if session is not None:
                built = replace(session)
                _llm(lambda: apply_settings(built, self.registry, settings))
            else:
                built = _llm(
                    lambda: build_session(
                        self.registry, replace(stored, settings=settings)
                    )
                )
            self.store.set_settings(stored.id, settings)
            with self._lock:
                self._sessions[stored.id] = built
                self._last_used[stored.id] = time.monotonic()

    def account_for_model(self, model: str) -> Provider | None:
        """The provider whose balance ``model`` spends, if it reports one."""
        try:
            provider = self.registry.resolve(model).provider
        except LLMError:
            return None
        return provider if balance.supports(provider) else None

    def account_of(self, stored: StoredChat) -> Provider | None:
        """The provider whose balance this chat spends, if it reports one."""
        return self.account_for_model(stored.settings.model)

    def evict_idle(
        self,
        *,
        max_sessions: int = MAX_CACHED_SESSIONS,
        ttl: float = SESSION_IDLE_SECONDS,
    ) -> None:
        """Drop inactive non-running sessions from memory."""
        running = self.runs.running_ids()
        cutoff = time.monotonic() - ttl
        with self._lock:
            expired = [
                cid
                for cid, ts in self._last_used.items()
                if cid not in running and ts < cutoff
            ]
            for cid in expired:
                self._sessions.pop(cid, None)
                self._last_used.pop(cid, None)
            idle = [
                (ts, cid)
                for cid, ts in self._last_used.items()
                if cid not in running and cid in self._sessions
            ]
            if len(self._sessions) > max_sessions:
                idle.sort()
                excess = len(self._sessions) - max_sessions
                for _, cid in idle[:excess]:
                    self._sessions.pop(cid, None)
                    self._last_used.pop(cid, None)

    def forget(self, chat_id: str) -> None:
        with self._lock:
            self._sessions.pop(chat_id, None)
            self._last_used.pop(chat_id, None)
            self._chat_locks.pop(chat_id, None)


def create_app(
    registry: Registry,
    store: ChatStore,
    token: str,
    port: int,
    *,
    runs: RunManager | None = None,
    reap_interval: float = 5.0,
) -> Litestar:
    """The Litestar app, guarded by ``token`` and bound to ``port`` on loopback."""
    manager = runs if runs is not None else RunManager()
    hub = Hub(registry, store, manager, reap_interval)
    return Litestar(
        [
            *_ROUTES,
            # no-cache: revalidate by ETag each load, so an updated GUI never
            # runs new app.js against an old style.css
            create_static_files_router(
                path="/static",
                directories=[STATIC_DIR],
                cache_control=CacheControlHeader(no_cache=True),
            ),
        ],
        middleware=[DefineMiddleware(Guard, token=token, port=port)],
        exception_handlers={ChatNotFoundError: _chat_not_found},
        lifespan=[_reaper],
        state=State({"hub": hub}),
    )


# -- pages and metadata -----------------------------------------------------------


@get("/", sync_to_thread=True)
def index() -> Response[bytes]:
    page = (STATIC_DIR / "index.html").read_bytes()
    return Response(page, media_type=MediaType.HTML)


@get("/api/state", sync_to_thread=True)
def app_state(state: State) -> dict[str, Any]:
    hub: Hub = state.hub
    return {
        "backend": ui.search_status(),
        "providers": [
            {"name": p.name, "title": p.title, "ready": p.is_ready()}
            for p in hub.registry.sorted_providers()
        ],
        "default_model": hub.registry.default_model,
        "profiles": {
            name: {"spec": ref.spec, "fixed_sampling": ref.fixed_sampling}
            for name, ref in hub.registry.model_profiles().items()
        },
        "depths": [
            {"name": d.name, "soft": d.soft, "hard": d.hard}
            for d in depth.DEPTHS.values()
        ],
    }


@get("/api/reddit", sync_to_thread=True)
def reddit_status() -> dict[str, str | None]:
    """Whether Redlib is up. Kept out of /api/state since it probes the network."""
    return asdict(reddit.check())


@get("/api/models/{provider:str}", sync_to_thread=True)
def models(provider: FromPath[str], state: State) -> list[str]:
    hub: Hub = state.hub
    try:
        target = hub.registry.provider(provider)
    except UnknownModelError:
        raise HTTPException(status_code=404, detail="unknown provider") from None
    return catalog.list_models(target)


# -- chats ------------------------------------------------------------------------


@get("/api/chats", sync_to_thread=True)
def list_chats(state: State) -> list[dict[str, Any]]:
    hub: Hub = state.hub
    running = hub.runs.running_ids()
    return [
        {**asdict(summary), "running": summary.id in running}
        for summary in hub.store.summaries()
    ]


@post("/api/chats", sync_to_thread=True)
def create_chat(data: JSONBody[SettingsBody], state: State) -> dict[str, str]:
    hub: Hub = state.hub
    settings = _settings_of(data, hub.registry)
    _llm(lambda: hub.registry.open(settings.model))  # fail now, not on first reply
    return {"id": hub.store.create(settings)}


@get("/api/chats/{chat_id:str}", sync_to_thread=True)
def get_chat(chat_id: FromPath[str], state: State) -> dict[str, Any]:
    hub: Hub = state.hub
    with hub.chat_lock(chat_id):
        # If it finishes during load, attach will refresh the snapshot.
        running = hub.runs.get(chat_id) is not None
        stored = hub.store.load(chat_id)
    return {
        "id": stored.id,
        "title": title_of(stored.messages),
        "settings": asdict(stored.settings),
        "messages": [_message_json(m) for m in stored.messages],
        "running": running,
    }


@delete("/api/chats/{chat_id:str}", status_code=204, sync_to_thread=True)
def delete_chat(chat_id: FromPath[str], state: State) -> None:
    hub: Hub = state.hub
    with hub.chat_lock(chat_id):
        hub.store.load(chat_id)  # 404 for anything that is not a chat
        if (run := hub.runs.get(chat_id)) is not None:
            run.cancel()
        hub.store.delete(chat_id)
    hub.forget(chat_id)


@put("/api/chats/{chat_id:str}/settings", status_code=204, sync_to_thread=True)
def put_settings(
    chat_id: FromPath[str], data: JSONBody[SettingsBody], state: State
) -> None:
    hub: Hub = state.hub
    with hub.chat_lock(chat_id):
        stored = hub.store.load(chat_id)
        if hub.runs.get(chat_id) is not None:
            raise HTTPException(status_code=409, detail="a reply is in progress")
        settings = _settings_of(data, hub.registry)
        hub.reconfigure(stored, settings)


# -- replies ----------------------------------------------------------------------


@post("/api/chats/{chat_id:str}/reply", status_code=200, sync_to_thread=True)
def reply(
    chat_id: FromPath[str], data: JSONBody[ReplyBody], state: State
) -> ServerSentEvent:
    hub: Hub = state.hub
    with hub.chat_lock(chat_id):
        stored = hub.store.load(chat_id)  # 404 first
        prompt = data.prompt.strip()
        if not prompt:
            raise ClientException(detail="the prompt is empty")
        session = hub.session(chat_id)
        account = hub.account_of(stored)
        prepare = (lambda: hub.meter.switch(account, chat_id)) if account else None
        try:
            run = hub.runs.start(
                chat_id,
                session,
                hub.store,
                prompt,
                data.owner,
                prepare=prepare,
                fresh=data.fresh,
            )
        except RunBusyError:
            raise HTTPException(
                status_code=409, detail="a reply is already in progress"
            ) from None
    return ServerSentEvent(_sse(run, 0))


@get("/api/chats/{chat_id:str}/cost", sync_to_thread=True)
def chat_cost(chat_id: FromPath[str], state: State) -> dict[str, Any]:
    """What the chat has cost so far, by its provider's balance; see meter.py."""
    hub: Hub = state.hub
    account = hub.account_for_model(hub.store.summary(chat_id).model)
    if account is None:
        return {"tracked": False}
    reading = hub.meter.settle(account)
    return {
        "tracked": True,
        "spent": hub.store.spent_of(chat_id),
        "balance": None if reading is None else reading.available,
        "currency": None if reading is None else reading.currency,
    }


@post("/api/chats/{chat_id:str}/attach", status_code=200, sync_to_thread=True)
def attach(
    chat_id: FromPath[str], data: JSONBody[AttachBody], state: State
) -> ServerSentEvent:
    hub: Hub = state.hub
    run = hub.runs.get(chat_id)
    if run is None:
        raise HTTPException(status_code=404, detail="no reply in progress")
    if data.owner:
        hub.runs.adopt(run, data.owner)  # a reloaded page has a new id
    return ServerSentEvent(_sse(run, data.after))


@post("/api/chats/{chat_id:str}/stop", status_code=204, sync_to_thread=True)
def stop(chat_id: FromPath[str], state: State) -> None:
    hub: Hub = state.hub
    if (run := hub.runs.get(chat_id)) is not None:
        run.cancel()


@post("/api/heartbeat", status_code=204, sync_to_thread=False)
def heartbeat(data: JSONBody[OwnerBody], state: State) -> None:
    hub: Hub = state.hub
    hub.runs.heartbeat(data.owner)
    hub.runs.reap()


_ROUTES = [
    index,
    app_state,
    reddit_status,
    models,
    list_chats,
    create_chat,
    get_chat,
    delete_chat,
    put_settings,
    reply,
    chat_cost,
    attach,
    stop,
    heartbeat,
]


# -- helpers ----------------------------------------------------------------------


@asynccontextmanager
async def _reaper(app: Litestar) -> AsyncGenerator[None]:
    """Cancel replies whose page vanished without a word."""
    hub: Hub = app.state.hub

    async def sweep() -> None:
        while True:
            await asyncio.sleep(hub.reap_interval)
            hub.runs.reap()
            hub.evict_idle()

    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _chat_not_found(
    _request: Request[Any, Any, Any], _exc: Exception
) -> Response[dict[str, str]]:
    return Response({"detail": "no such chat"}, status_code=404)


def _llm[T](call: Callable[[], T]) -> T:
    """Run ``call``, turning provider/registry failures into a 400."""
    try:
        return call()
    except LLMError as exc:
        raise ClientException(detail=str(exc)) from exc


def _settings_of(data: SettingsBody, registry: Registry) -> Settings:
    model = data.model or registry.default_model
    if not model:
        raise ClientException(detail="no model given and no default_model is set")
    temp = data.temperature
    if temp is not None and (isinstance(temp, bool) or not math.isfinite(temp)):
        raise ClientException(detail="temperature must be a finite number")
    try:
        level = depth.parse(data.depth)
    except ValueError as exc:
        raise ClientException(detail=str(exc)) from exc
    ref = _llm(lambda: registry.resolve(model))
    return Settings(
        model, data.system, None if ref.fixed_sampling else temp, data.web, level
    )


async def _sse(run: ChatRun, after: int) -> AsyncGenerator[str]:
    async for event in run.subscribe(after):
        yield json.dumps(event)


def _message_json(message: Message) -> dict[str, Any]:
    return {
        "turn": asdict(message.turn) if message.turn else None,
        "role": message.role,
        "content": message.content,
        "tool_calls": [asdict(call) for call in message.tool_calls],
        "tool_call_id": message.tool_call_id,
        "reasoning": message.reasoning,
        "reasoning_seconds": message.reasoning_seconds,
    }
