"""Tools the model can ask us to run.

A tool is a JSON schema the model sees plus a Python callable it never sees.
The model can only *request* a call; :meth:`ToolBox.call` is what actually
runs, and it returns errors as text so a bad call is recoverable rather than
fatal.

A box also remembers what it has run. Models that hit a wall (a 403, a bot
check) tend to try the same call again rather than change course, so a repeat
of a failed call, or a fetch from a site that keeps blocking, is answered with
the earlier failure instead of being run. A repeat of one that worked gets the
earlier result back, which is how a model recovers a result that
:mod:`llm.chat` has since shortened.

It also helps a model that drifts: damaged arguments are repaired (see
:mod:`llm.repair`), errors show how the tool should have been called, and a
run of failures earns a nudge to change approach. ``events`` counts each of
these per turn, so you can see how much a model leaned on them.
"""

from __future__ import annotations

import difflib
import inspect
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from . import ledger, reddit, repair, web

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from .chat import Message, ToolCall

__all__ = [
    "Tool",
    "ToolBox",
    "ToolInputError",
    "fetch_url_tool",
    "find_in_page_tool",
    "record_tool",
    "web_toolbox",
]

#: Blocked fetches from one site before the box stops trying that site at all.
HOST_BLOCK_LIMIT: Final[int] = 2
#: Runs of one call that failed in a way worth retrying (a timeout, a 502).
MAX_TRIES: Final[int] = 2
#: Failed calls in a row before the model is told to change approach.
STALL_AFTER: Final[int] = 3
#: Searches in a row, with no page read, that earn a nudge to read what was
#: found or answer. Searching over and over without opening anything is how a
#: turn spirals while every call "succeeds".
SEARCH_STREAK: Final[int] = 8
#: Successful calls that use what was found, and so end a run of searches.
_READS: Final[frozenset[str]] = frozenset({"fetch_url", "find_in_page"})


class ToolInputError(Exception):
    """A tool was called with arguments it can't use; the message says why."""


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[..., str]
    writes_notes: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def usage(self) -> str:
        """How to call this tool, for error messages: parameters and an example."""
        properties: dict[str, Any] = self.parameters.get("properties", {})
        required = set(self.parameters.get("required", []))
        lines = [f"{self.name} takes a JSON object with:"]
        for name, spec in properties.items():
            kind = spec.get("type", "any")
            flags = f"{kind}, required" if name in required else kind
            about = f": {spec['description']}" if spec.get("description") else ""
            lines.append(f'  "{name}" ({flags}){about}')
        if len(lines) == 1:
            lines = [f"{self.name} takes an empty JSON object, {{}}."]
        shown = [name for name in properties if name in required] or list(properties)[
            :1
        ]
        example = {name: _example(name, properties[name].get("type")) for name in shown}
        lines.append(f"Example: {json.dumps(example)}")
        return "\n".join(lines)


def _example(name: str, kind: str | None) -> Any:
    match kind:
        case "integer":
            return 5
        case "number":
            return 1.5
        case "boolean":
            return True
        case "array":
            return ["example"]
        case "object":
            return dict[str, Any]()
    if "url" in name:
        return "https://example.com/page"
    return "search terms" if "query" in name else "text"


@dataclass(slots=True)
class _Attempt:
    """How a call went the last time it ran."""

    number: int
    output: str
    failed: bool
    retryable: bool = False
    tries: int = 1
    expires: float = float("inf")

    @property
    def may_retry(self) -> bool:
        return self.failed and self.retryable and self.tries < MAX_TRIES

    def repeat(self) -> str:
        if not self.failed:
            # In full, since the original may have been shortened since.
            return (
                f"(This is the same call as #{self.number}, so no new request "
                f"was made. Its result again:)\n\n{self.output}"
            )
        failed = "failed twice" if self.tries > 1 else "failed"
        return (
            f"Error: not run, because it repeats call #{self.number}, which "
            f"{failed} and would fail the same way again:\n\n{self.output}"
        )


@dataclass(slots=True)
class _InFlight:
    """Signal held under ``_Memory.inflight`` while a call is running."""

    done: threading.Event = field(default_factory=threading.Event)


@dataclass(slots=True)
class _Memory:
    """What a box has tried, shared with the boxes of its sub-agents."""

    seen: dict[str, _Attempt] = field(default_factory=dict)
    blocks: dict[str, dict[str, tuple[int, float]]] = field(default_factory=dict)
    search_until: float = 0.0
    transient_until: float = 0.0
    inflight: dict[str, _InFlight] = field(default_factory=dict)
    count: int = 0
    #: sub-agents call from their own threads
    lock: threading.Lock = field(default_factory=threading.Lock)

    def clear(self) -> None:
        with self.lock:
            self.seen.clear()
            self.blocks.clear()
            self.search_until = 0.0
            self.transient_until = 0.0
            self.inflight.clear()
            self.count = 0


class ToolBox:
    """The set of tools offered on a request, and the dispatcher for them."""

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        *,
        memory: _Memory | None = None,
        pages: web.Pages | None = None,
    ) -> None:
        self.decision = "new"
        self._controls: list[str] = []
        self._tools = {tool.name: tool for tool in tools}
        self._memory = memory or _Memory()
        self._pages = pages
        self._failures: list[str] = []
        #: searches since this box last read a page
        self._searches = 0
        #: what the box did to keep the model on track, this turn
        self.events: Counter[str] = Counter()

    def document(self, url: str) -> tuple[str, str]:
        return self._pages.identity(url) if self._pages else ("", "")

    def child(self, *, exclude: Iterable[str] = ()) -> ToolBox:
        """A box for a sub-agent: shared failure/block memory, own turn counts."""
        skip = set(exclude)
        kept = [tool for tool in self._tools.values() if tool.name not in skip]
        return ToolBox(kept, memory=self._memory, pages=self._pages)

    def __bool__(self) -> bool:
        return bool(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    @property
    def tools(self) -> list[Tool]:
        """The tools themselves, for building a box on top of this one."""
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def reset(self) -> None:
        """Forget earlier calls, as when the conversation is cleared."""
        self._memory.clear()
        self.start_turn()

    def start_turn(self) -> None:
        """Begin counting afresh. What was tried stays remembered."""
        self._failures.clear()
        self._searches = 0
        self._controls.clear()
        self.events.clear()

    def take_controls(self) -> list[str]:
        controls, self._controls = self._controls, list[str]()
        return controls

    def call(
        self,
        name: str,
        arguments: str,
        *,
        history: Sequence[Message] = (),
        separate: bool = False,
    ) -> str:
        """Run a requested tool. Never raises: failures come back as text."""
        memory = self._memory
        with memory.lock:
            memory.count += 1
            number = memory.count
        self.decision = "execute"
        refused = self.events["refused"]
        try:
            output = self._dispatch(name, arguments, number, history)
        except ToolInputError as exc:
            output = f"Error: {exc}."
        # ruff: ignore[blind-except] - contain failures during dispatch too
        except Exception as exc:
            output = f"Error: {type(exc).__name__}: {exc}"
        raw = output
        if (
            self.events["refused"] == refused
        ):  # an answer from memory counts for neither
            output = self._count_search(name, output)
            if separate and raw != output:
                self._controls.append(output[len(raw) :].strip())
                output = raw
        if not output.startswith("Error:"):
            self._failures.clear()
            return output
        reason = _compact(output.removeprefix("Error:").split("\n", 1)[0], 100)
        self._failures.append(f"#{number} {name}({_compact(arguments, 60)}): {reason}")
        if len(self._failures) % STALL_AFTER:
            return output
        self.events["stalled"] += 1
        if separate:
            self._controls.append(
                "No progress. Switch to a different source or branch."
            )
            return output
        tried = "\n".join(f"- {line}" for line in self._failures[-STALL_AFTER:])
        return (
            f"{output}\n\n[No progress: the last {STALL_AFTER} calls all failed:\n"
            f"{tried}\nVariations on an approach that keeps failing won't start "
            "working. Change tack: try a different kind of source (another site "
            "that covers this, a listing or review page, a search from a "
            "different angle), or record this as a dead end and move on to "
            "what's left.]"
        )

    def parallel(
        self, calls: list[ToolCall], cancel: threading.Event
    ) -> Generator[str]:
        """Independent read batches only. Publish results in model request order."""
        group = ThreadPoolExecutor(max_workers=4, thread_name_prefix="page")
        try:
            readers = [self.child() for _ in calls]
            futures = [
                group.submit(
                    copy_context().run,
                    box.call,
                    call.name,
                    call.arguments,
                    separate=True,
                )
                for box, call in zip(readers, calls, strict=True)
            ]
            for box, future in zip(readers, futures, strict=True):
                while not future.done() and not cancel.is_set():
                    wait([future], timeout=0.1)
                if cancel.is_set():
                    yield "Error: read interrupted. Execution outcome unknown."
                    continue
                output = future.result()
                self.events.update(box.events)
                self.decision = box.decision
                self._searches = 0
                yield output
        finally:
            group.shutdown(wait=False, cancel_futures=True)

    def _count_search(self, name: str, output: str) -> str:
        """Track searches since the last read, nudging after a long run."""
        known = repair.canonical_name(name, self._tools)
        if known in _READS and not output.startswith("Error:"):
            self._searches = 0
        if known != "web_search":
            return output
        self._searches += 1
        if self._searches % SEARCH_STREAK:
            return output
        self.events["searching"] += 1
        return (
            f"{output}\n\n[You have run {self._searches} searches without reading "
            "a page. Read the most promising result you already have, or answer "
            "from what you have found and say what you couldn't find.]"
        )

    def _dispatch(
        self, name: str, arguments: str, number: int, history: Sequence[Message]
    ) -> str:
        known = repair.canonical_name(name, self._tools)
        if known is None:
            return self._unknown(name)
        if known != name:
            self.events["repaired"] += 1
        tool = self._tools[known]
        try:
            kwargs, repaired = repair.parse_arguments(arguments)
        except ValueError as exc:
            if "JSON object" in str(exc):
                return f"Error: arguments must be a JSON object.\n{tool.usage()}"
            return f"Error: arguments were not valid JSON ({exc}).\n{tool.usage()}"
        if repaired:
            self.events["repaired"] += 1
        if known == "inspect":
            return _run(inspect_tool(ledger.Ledger.from_messages(history)), kwargs)[0]
        if known == "web_search" and type(kwargs.get("count")) is int:
            kwargs["count"] = min(10, max(1, kwargs["count"]))
        if tool.writes_notes:
            # A write must reflect earlier successful transitions, including
            # siblings in this batch. Its acknowledgment cannot be cached.
            return _run(record_tool(ledger.Ledger.from_messages(history)), kwargs)[0]
        return self._acquire(tool, kwargs, number)

    def _acquire(self, tool: Tool, kwargs: dict[str, Any], number: int) -> str:
        known = tool.name
        url = kwargs.get("url")
        _validate_url(url)
        key = _call_key(tool, kwargs)
        host = _block_host(url)
        if known == "web_search" and self._memory.search_until > time.monotonic():
            self.decision = "cooldown"
            return (
                "Error: search backend unavailable during cooldown. "
                "Changing query terms cannot help. Use a known source."
            )
        bypass = (
            self._pages is not None
            and known in _READS
            and isinstance(url, str)
            and self._pages.has(url)
        )
        slot, earlier, refusal = self._claim_slot(key, host, bypass)
        if slot is None:
            self.decision = "cached" if earlier and not earlier.failed else "refused"
            return refusal or ""
        if bypass:
            self.decision = "page_cache"
        return self._execute_slot(tool, kwargs, key, slot, host, number, earlier)

    def _refusal(
        self, key: str, host: str | None, bypass_block: bool
    ) -> tuple[_Attempt | None, str | None]:
        earlier = self._memory.seen.get(key)
        if earlier and earlier.expires <= time.monotonic():
            earlier = None
        if earlier is not None and not earlier.may_retry:
            return earlier, earlier.repeat()
        if bypass_block or not host:
            return earlier, None
        blocks = [
            number
            for number, expires in self._memory.blocks.get(host, {}).values()
            if expires > time.monotonic()
        ]
        if len(blocks) < HOST_BLOCK_LIMIT:
            return earlier, None
        numbers = ", ".join(f"#{n}" for n in blocks)
        return (
            earlier,
            (
                f"Error: not run. {host} blocked calls {numbers}. "
                "This route is cooling down. Try another source."
            ),
        )

    def _claim_slot(
        self, key: str, host: str | None, bypass_block: bool
    ) -> tuple[_InFlight | None, _Attempt | None, str | None]:
        while True:
            with self._memory.lock:
                active = self._memory.inflight.get(key)
                if active is None:
                    earlier, refusal = self._refusal(key, host, bypass_block)
                    if refusal is not None:
                        self.events["refused"] += 1
                        return None, earlier, refusal
                    slot = _InFlight()
                    self._memory.inflight[key] = slot
                    return slot, earlier, None
            active.done.wait()

    def _execute_slot(
        self,
        tool: Tool,
        kwargs: dict[str, Any],
        key: str,
        slot: _InFlight,
        host: str | None,
        number: int,
        earlier: _Attempt | None,
    ) -> str:
        attempt: _Attempt | None = None
        blocked = False
        try:
            output, error = _run(tool, kwargs)
            blocked = _is_host_block(error, output)
            self._failure_policy(tool, error)
            attempt = _Attempt(
                number=number,
                output=output,
                failed=error is not None,
                expires=time.monotonic() + 120 if error else float("inf"),
                retryable=isinstance(error, web.FetchError) and error.retryable,
                tries=earlier.tries + 1 if earlier else 1,
            )
            return output
        finally:
            with self._memory.lock:
                if attempt is not None:
                    if self._pages is None or tool.name not in _READS:
                        self._memory.seen[key] = attempt
                    if host and blocked:
                        self._memory.blocks.setdefault(host, {})[
                            web.normalize_url(kwargs["url"]).partition("?")[0]
                        ] = (number, time.monotonic() + 120.0)
                if self._memory.inflight.get(key) is slot:
                    del self._memory.inflight[key]
            slot.done.set()

    def _failure_policy(self, tool: Tool, error: Exception | None) -> None:
        if isinstance(error, web.RecordingMissError):
            self.decision = "recording_miss"
            return
        if isinstance(error, web.DeferredError):
            self.decision = "deferred"
            self.events["refused"] += 1
        if isinstance(error, web.FetchError):
            self.decision = error.kind
        if tool.name == "web_search":
            with self._memory.lock:
                self._search_health(error)

    def _search_health(self, error: Exception | None) -> None:
        memory = self._memory
        if error is None:
            memory.transient_until = 0.0
            return
        if not isinstance(error, web.WebError):
            return
        now = time.monotonic()
        delay = 30.0
        if isinstance(error, web.FetchError):
            if (
                error.kind in {"timeout", "server_error"}
                and memory.transient_until <= now
            ):
                memory.transient_until = now + 30.0
                return
            delay = error.retry_after if error.retry_after is not None else delay
        memory.search_until = max(memory.search_until, now + delay)
        memory.transient_until = 0.0

    def _unknown(self, name: str) -> str:
        close = difflib.get_close_matches(name, self.names, n=1, cutoff=0.5)
        if close:
            return (
                f"Error: no tool named {name!r}. Did you mean {close[0]!r}?\n"
                f"{self._tools[close[0]].usage()}"
            )
        return f"Error: no tool named {name!r}. Available: {', '.join(self.names)}"


def _run(tool: Tool, kwargs: dict[str, Any]) -> tuple[str, Exception | None]:
    """The tool's output, or an error message and the exception behind it."""
    try:
        inspect.signature(tool.run).bind(**kwargs)
    except TypeError as exc:
        return f"Error: wrong arguments for {tool.name} ({exc}).\n{tool.usage()}", exc
    try:
        output = tool.run(**kwargs)
        if output.startswith("Error:"):
            output = "Retrieved text:\n" + output
        return output, None
    except ToolInputError as exc:
        return f"Error: {exc}.\n{tool.usage()}", exc
    except web.WebError as exc:
        return f"Error: {exc}", exc
    # ruff: ignore[blind-except] - a tool must never kill the turn
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}", exc


def _validate_url(url: Any) -> None:
    if isinstance(url, str):
        try:
            parsed = urlsplit(url.strip())
            _ = parsed.port
        except ValueError as exc:
            raise ToolInputError(f"invalid URL ({exc})") from exc


def _block_host(url: Any) -> str | None:
    if not isinstance(url, str):
        return None
    if reddit.handles(url):
        return "reddit.com"
    return web.host_of(url)


def _is_host_block(error: Exception | None, output: str) -> bool:
    if isinstance(error, web.FetchError) and error.kind == "blocked":
        return True
    return isinstance(error, web.WebError) and reddit.GIVE_UP in output


def _require_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ToolInputError(f"{field_name} must be a string")
    if not value.strip():
        raise ToolInputError(f"{field_name} cannot be blank")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError(f"{field_name} must be an integer")
    return value


def _bound_kwargs(tool: Tool, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        bound = inspect.signature(tool.run).bind(**kwargs)
    except TypeError:
        return kwargs
    bound.apply_defaults()
    return dict(bound.arguments)


def _call_key(tool: Tool, kwargs: dict[str, Any]) -> str:
    """What makes two calls "the same", ignoring differences that change nothing.

    Defaults on ``tool.run`` are filled in, spacing and string case are
    folded recursively, and URLs are canonicalized via :func:`web.normalize_url`.
    """
    bound = _bound_kwargs(tool, kwargs)
    return json.dumps(
        [tool.name, {key: _normalized(value) for key, value in bound.items()}],
        sort_keys=True,
        default=str,
    )


def _normalized(value: Any) -> Any:
    if isinstance(value, str):
        text = " ".join(value.split())
        if "://" in text:
            return web.normalize_url(text)
        return text.casefold()
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    if isinstance(value, dict):
        return {
            key if isinstance(key, str) else str(key): _normalized(val)
            for key, val in value.items()
        }
    return value


def _web_search(query: str, count: int = web.DEFAULT_RESULTS) -> str:
    needle = _require_str(query, "query")
    limit = _require_int(count, "count")
    results = web.search(needle, count=max(1, min(limit, 10)))
    return web.render(results)


WEB_SEARCH = Tool(
    name="web_search",
    description=(
        "Search the web and return ranked results with titles, URLs, and "
        "snippets. Use it for anything current, niche, or that you would "
        "otherwise be guessing at. Follow up with fetch_url to read a result "
        "in full."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query, phrased as you would type it.",
            },
            "count": {
                "type": "integer",
                "description": "How many results to return (1-10, default 5).",
            },
        },
        "required": ["query"],
    },
    run=_web_search,
)


def fetch_url_tool(pages: web.Pages) -> Tool:
    """``fetch_url``, reading through ``pages`` so long pages can be paged."""

    def run(url: str, offset: int = 0) -> str:
        target = _require_str(url, "url")
        start = _require_int(offset, "offset")
        if start < 0:
            raise ToolInputError("offset must be non-negative")
        return web.window(pages.text(target), start, web.page_chars(target))

    return Tool(
        name="fetch_url",
        description=(
            "Download a public http(s) URL and return its readable text, a "
            "part at a time: a long page ends by giving the offset to read on "
            "from. Use it to read a page found via web_search. Reddit links "
            "work too and return the post with its comment tree (scores in "
            "brackets, replies indented)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "An absolute http:// or https:// URL.",
                },
                "offset": {
                    "type": "integer",
                    "description": (
                        "Character to start reading from, as given at the end "
                        "of an earlier fetch_url or by find_in_page (default 0)."
                    ),
                },
            },
            "required": ["url"],
        },
        run=run,
    )


def find_in_page_tool(pages: web.Pages) -> Tool:
    """``find_in_page``, searching the same ``pages`` that ``fetch_url`` reads."""

    def run(url: str, query: str) -> str:
        target = _require_str(url, "url")
        needle = _require_str(query, "query")
        return web.find_passages(pages.text(target), needle)

    return Tool(
        name="find_in_page",
        description=(
            "Search a page for words or a phrase and return the matching "
            "passages with their offsets, without reading all of it. Use it on "
            "long pages (a full menu, a big thread) to find what you need, then "
            "read around a match with fetch_url and its offset. Fetches the "
            "page first if it hasn't been read yet."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "An absolute http:// or https:// URL.",
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Words or a phrase to look for, e.g. 'vegetarian' or "
                        "'eggplant parm'. Ignores case; passages with more of "
                        "the words come first."
                    ),
                },
            },
            "required": ["url", "query"],
        },
        run=run,
    )


def inspect_tool(notes: ledger.Ledger | None = None) -> Tool:
    def run(ref: str = "index", cursor: int = 0) -> str:
        return (notes if notes is not None else ledger.Ledger()).inspect(
            _require_str(ref, "ref"), cursor
        )

    return Tool(
        "inspect",
        "Recall an exact saved observation, work item or index. "
        "Continue at the returned cursor.",
        {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "index, W item ID, or S snapshot ID",
                },
                "cursor": {"type": "integer", "minimum": 0},
            },
        },
        run,
    )


def record_tool(notes: ledger.Ledger | None = None) -> Tool:
    """``record``, for research notes; :mod:`llm.ledger` rebuilds them from history."""

    def run(
        item: str | None = None,
        items: list[str] | None = None,
        status: str | None = None,
        finding: str | None = None,
        source: str | None = None,
        **details: str,
    ) -> str:
        args = {
            "item": item,
            "items": items,
            "status": status,
            "finding": finding,
            "source": source,
            **details,
        }
        try:
            if unknown := details.keys() - ledger.DETAILS:
                raise ValueError(f"Unknown fields: {sorted(unknown)}")
            return (notes if notes is not None else ledger.Ledger()).apply(args)
        except ValueError as exc:
            raise ToolInputError(str(exc)) from exc

    return Tool(
        name=ledger.RECORD,
        writes_notes=True,
        description=(
            "Keep notes on a question with many parts. Record each item you "
            "need to cover when you "
            "identify it, then record what you find about it, where, and how "
            "far along it is. Your notes are shown back to you after every "
            "tool result. Update by W ID, reopen with todo, distinguish "
            "names with qualifier. "
            "Use merge_from to copy findings and close the old item, or "
            "split_from to open a new branch. Both take W IDs. "
            "Support and opposes take S IDs. Use exact quotes. Previews are "
            "shortened. Recording an item again updates it."
        ),
        parameters={
            "type": "object",
            "properties": {
                **{key: {"type": "string"} for key in sorted(ledger.DETAILS)},
                "evidence": {
                    "type": "string",
                    "enum": ["supported", "disputed", "insufficient", "superseded"],
                },
                "item": {
                    "type": "string",
                    "description": (
                        "What this note is about, named the same way each time, "
                        "e.g. 'Claim A'."
                    ),
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Several new items to add at once, as to do.",
                },
                "status": {
                    "type": "string",
                    "enum": list(ledger.STATUSES),
                    "description": "Where the item stands; new items start as todo.",
                },
                "finding": {
                    "type": "string",
                    "description": "What you found about it, in a sentence or two.",
                },
                "source": {
                    "type": "string",
                    "description": "Where you found it, usually a URL.",
                },
            },
        },
        run=run,
    )


def web_toolbox() -> ToolBox:
    """The default toolbox: search, reading and searching pages, and notes.

    Each box has its own page cache, so one conversation's pages are reused
    by it alone.
    """
    pages = web.Pages()
    return ToolBox(
        (
            WEB_SEARCH,
            fetch_url_tool(pages),
            find_in_page_tool(pages),
            record_tool(),
            inspect_tool(),
        ),
        pages=pages,
    )


def _compact(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[:limit]}…"
