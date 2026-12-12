"""Fetching and searching the web on the model's behalf.

The model never touches the network — it emits a tool call, this module does
the HTTP, and the result goes back as a ``role: "tool"`` message.

Search backends follow the same shape as providers in :mod:`llm.registry`:
one env var each, first ready backend wins, overridable with
``$LLM_SEARCH_BACKEND``.
"""

from __future__ import annotations

import atexit
import hashlib
import ipaddress
import json
import operator
import os
import re
import socket
import threading
import time
import weakref
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, override
from urllib.parse import parse_qs, urljoin, urlparse, urlsplit, urlunsplit

import httpx

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping

__all__ = [
    "DeferredError",
    "FetchError",
    "Network",
    "Pages",
    "RecordingMissError",
    "Result",
    "SearchBackend",
    "WebError",
    "active_backend",
    "backends",
    "fetch",
    "find_passages",
    "get_guarded",
    "host_of",
    "live_read",
    "live_search",
    "normalize_url",
    "page_chars",
    "read",
    "recorder",
    "search",
    "truncate",
    "window",
]

#: Identifies us to APIs: search backends, Redlib, Reddit's feeds.
USER_AGENT = "llm-cli/0.1 (+https://github.com/)"

#: Sent when fetching pages for the model. Plenty of small sites (a
#: restaurant's own page on shared hosting, say) turn away anything that does
#: not look like a browser. Keep the version near current Chrome, as a stale
#: one is itself a bot signal. Serious bot checks look at far more than
#: headers and still say no; those come back as BLOCKED.
BROWSER_HEADERS: Mapping[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36"
    ),
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
TIMEOUT = 20.0
DEFAULT_PAGE_CHARS = 6000
DEFAULT_RESULTS = 5


class WebError(Exception):
    """A request could not be completed, or was refused by the guard."""


FetchKind = Literal[
    "blocked",
    "rate_limited",
    "not_found",
    "rejected",
    "server_error",
    "timeout",
    "unreachable",
    "needs_js",
]

#: What the model should do next, per kind of failure. A bare "403 Forbidden"
#: tells it what went wrong but not that retrying is pointless, so models tend
#: to try the same URL again and again; saying so lets them switch sources.
_ADVICE: dict[FetchKind, str] = {
    "blocked": (
        "{host} denied access here. Repeating this request may fail the "
        "same way. Find this information elsewhere: search for it, or use "
        "another site that covers the same thing (a listing, review or "
        "aggregator page)."
    ),
    "rate_limited": (
        "{host} is limiting how often it can be fetched{wait}. Use another "
        "source for now rather than retrying straight away."
    ),
    "not_found": (
        "That page does not exist; the link may be stale or mistyped. Search "
        "for the current page, or start from the site's home page."
    ),
    "rejected": (
        "{host} rejected the request, and fetching it again will fail the same "
        "way. Use another source."
    ),
    "server_error": (
        "The site had a server error, which may be temporary. One retry is "
        "reasonable; if that fails too, use another source."
    ),
    "timeout": (
        "{host} did not respond in time. One retry is reasonable; if that "
        "fails too, use another source."
    ),
    "unreachable": (
        "Could not connect to {host}. Check the URL is spelled right; the site "
        "may be down or gone, so look for another source."
    ),
    "needs_js": (
        "The page builds its content with JavaScript, which this fetcher does "
        "not run, so there is nothing to read. Look for the same information "
        "on another site."
    ),
}

_RETRYABLE: frozenset[FetchKind] = frozenset(
    {"rate_limited", "server_error", "timeout"}
)


class DeferredError(WebError):
    """Acquisition was skipped because a previous request failed."""


class RecordingMissError(WebError):
    """An offline query is absent from the fixture, independent of backend health."""


class FetchError(WebError):
    """A page could not be read, classified so the model knows what to try next.

    The message names the failure and gives advice; ``kind`` and
    ``retryable`` let the tool loop decide whether a repeat is worth running.
    """

    def __init__(
        self,
        kind: FetchKind,
        url: str,
        *,
        status: int | None = None,
        detail: str = "",
        retry_after: float | None = None,
        exhausted: bool = False,
    ) -> None:
        self.kind: FetchKind = kind
        self.url = url
        self.status = status
        self.detail = detail
        self.retry_after = retry_after
        reasons = [f"HTTP {status}"] if status is not None else []
        reasons += [detail] if detail else []
        reason = f" ({', '.join(reasons)})" if reasons else ""
        wait = f" (wait about {retry_after:g} seconds)" if retry_after else ""
        advice = _ADVICE[kind].format(host=self.host, wait=wait)
        if exhausted:
            advice = "Retry limit reached for this document. Use another source."
        label = kind.replace("_", " ").upper()
        super().__init__(f"could not fetch {url}: {label}{reason}.\n{advice}")

    @property
    def host(self) -> str:
        return host_of(self.url) or self.url

    @property
    def retryable(self) -> bool:
        return self.kind in _RETRYABLE


def host_of(url: str) -> str | None:
    """The host of ``url`` without ``www.``, so both spellings count as one site."""
    host = (urlparse(url.strip()).hostname or "").lower()
    return host.removeprefix("www.") or None


def normalize_url(url: str) -> str:
    """Canonical key for cache and duplicate-call matching.

    Lowercases scheme and host, drops default ports (:80/:443), strips trailing
    path slashes and the ``#fragment``, and keeps case-sensitive paths/queries.
    """
    cleaned = url.strip()
    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return cleaned.partition("#")[0].rstrip("/")
    if not parts.scheme or not parts.netloc:
        return cleaned.partition("#")[0].rstrip("/")
    scheme = parts.scheme.lower()
    netloc = _normalize_netloc(parts.netloc, scheme)
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _normalize_netloc(netloc: str, scheme: str) -> str:
    userinfo, sep, hostport = netloc.rpartition("@")
    if hostport.startswith("["):
        host, bracket, rest = hostport[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
        norm_host = f"[{host.lower()}]" if bracket else hostport.lower()
    else:
        host, _, port = hostport.partition(":")
        norm_host = host.lower()
    default_port = {"http": "80", "https": "443"}.get(scheme)
    port_part = f":{port}" if port and port != default_port else ""
    return f"{userinfo}{sep}{norm_host}{port_part}"


@dataclass(frozen=True, slots=True)
class Result:
    title: str
    url: str
    snippet: str = ""

    def render(self, index: int) -> str:
        head = f"[{index}] {self.title[:300]}\n    {self.url}"
        return f"{head}\n    {self.snippet[:500]}" if self.snippet else head


@dataclass(frozen=True, slots=True)
class SearchBackend:
    """A search API. ``env_var`` of ``None`` means no credential is needed."""

    name: str
    env_var: str | None
    label: str
    #: for self-hosted backends: the env var holding the instance URL
    url_var: str | None = None

    def credential(self) -> str | None:
        if self.env_var is None:
            return None
        return os.environ.get(self.env_var, "").strip() or None

    def instance_url(self) -> str | None:
        if self.url_var is None:
            return None
        return os.environ.get(self.url_var, "").strip() or None

    def is_ready(self) -> bool:
        if self.url_var is not None:
            return self.instance_url() is not None
        if self.env_var is None:
            return True  # the keyless fallback
        return self.credential() is not None


#: Priority order: a configured API beats the keyless scrape.
BACKENDS: tuple[SearchBackend, ...] = (
    SearchBackend("brave", "BRAVE_SEARCH_API_KEY", "Brave Search"),
    SearchBackend("tavily", "TAVILY_API_KEY", "Tavily"),
    SearchBackend("exa", "EXA_API_KEY", "Exa"),
    SearchBackend("searxng", None, "SearXNG (self-hosted)", url_var="SEARXNG_URL"),
    SearchBackend("duckduckgo", None, "DuckDuckGo (unofficial, no key)"),
)


def backends() -> tuple[SearchBackend, ...]:
    return BACKENDS


def active_backend() -> SearchBackend:
    """The backend that :func:`search` will use."""
    chosen = os.environ.get("LLM_SEARCH_BACKEND", "").strip().lower()
    if chosen:
        for backend in BACKENDS:
            if backend.name == chosen:
                return backend
        known = ", ".join(b.name for b in BACKENDS)
        msg = f"unknown LLM_SEARCH_BACKEND {chosen!r}; known backends: {known}"
        raise WebError(msg)
    return next(b for b in BACKENDS if b.is_ready())


class Network(Protocol):
    """Something that answers in place of the network, like an eval's recording."""

    def read(self, url: str) -> str: ...
    def search(self, query: str, *, count: int) -> list[Result]: ...


#: While set, every page read and search goes to this instead of the network
#: (see :mod:`llm.evals.cassette`). ``None``, the default, is the real thing.
recorder: ContextVar[Network | None] = ContextVar("recorder", default=None)


def search(query: str, *, count: int = DEFAULT_RESULTS) -> list[Result]:
    """Run ``query`` against the active backend."""
    if (network := recorder.get()) is not None:
        return network.search(query, count=count)
    return live_search(query, count=count)


def live_search(query: str, *, count: int = DEFAULT_RESULTS) -> list[Result]:
    """:func:`search`, always against the network."""
    backend = active_backend()
    if not backend.is_ready():
        msg = f"{backend.label} is not configured ({backend.env_var} is unset)"
        raise WebError(msg)
    runner = _RUNNERS[backend.name]
    try:
        return runner(backend, query, count)[:count]
    except httpx.HTTPStatusError as exc:
        raise _status_error(f"https://{backend.name}.search", exc.response) from exc
    except httpx.HTTPError as exc:
        raise FetchError(
            "timeout" if isinstance(exc, httpx.TimeoutException) else "unreachable",
            f"https://{backend.name}.search",
            detail="search request failed",
        ) from exc
    except ValueError as exc:
        msg = f"{backend.label} returned invalid JSON: {exc}"
        raise WebError(msg) from exc


def fetch(url: str, *, max_chars: int | None = None) -> str:
    """Download ``url`` and return it as readable plain text, truncated.

    ``max_chars`` defaults per site (see :func:`page_chars`).
    """
    return truncate(read(url), max_chars or page_chars(url))


def page_chars(url: str) -> int:
    """How much of a page to show at once. Reddit threads get more room."""
    from . import reddit  # imports this module, so it cannot sit at the top

    return reddit.REDDIT_PAGE_CHARS if reddit.handles(url) else DEFAULT_PAGE_CHARS


def read(url: str) -> str:
    """Download ``url`` and return all of it as readable plain text.

    Failures raise :class:`FetchError`, which says what went wrong and what
    to try instead.
    """
    if (network := recorder.get()) is not None:
        return network.read(url)
    return live_read(url)


def _is_text_type(mime: str) -> bool:
    if not mime or mime.startswith("text/"):
        return True
    if mime.startswith(("image/", "audio/", "video/", "font/")):
        return False
    return mime in {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/x-javascript",
    } or mime.endswith(("+json", "+xml"))


def _require_readable(url: str, text: str) -> str:
    if not text:
        raise FetchError("needs_js", url, detail="no readable text")
    return text


def _extract_response(url: str, response: httpx.Response) -> str:
    content_type = response.headers.get("content-type", "")
    mime = content_type.split(";", 1)[0].strip().lower()
    if not _is_text_type(mime):
        raise FetchError("rejected", url, detail=f"binary content ({mime})")
    body = response.text
    is_html = "html" in mime
    text = (html_to_text(body, base_url=str(response.url)) if is_html else body).strip()
    if is_html and len(text) < _CHALLENGE_MAX_CHARS:
        if (checker := _bot_check(response)) is not None:
            raise FetchError("blocked", url, detail=f"a bot check from {checker}")
        if not text or _JS_ONLY.search(text):
            raise FetchError("needs_js", url, detail="no readable text")
    return _require_readable(url, text)


# ruff: ignore[subclass-builtin] - preserve the public str and JSON serialization contract
class Document(str):
    destination: str

    def __new__(cls, text: str, destination: str) -> Self:
        doc = super().__new__(cls, text)
        doc.destination = destination
        return doc


def live_read(url: str) -> str:
    """:func:`read`, always from the network."""
    from . import reddit

    try:
        if reddit.handles(url):
            return _require_readable(url, reddit.read(url).strip())
        response = get_guarded(url)
    except httpx.HTTPStatusError as exc:
        raise _status_error(url, exc.response) from exc
    except httpx.TimeoutException as exc:
        raise FetchError("timeout", url) from exc
    except httpx.TransportError as exc:
        detail = str(exc) or type(exc).__name__
        raise FetchError("unreachable", url, detail=detail) from exc
    return Document(_extract_response(url, response), str(response.url))


# -- a page a part at a time ----------------------------------------------------

#: How long a page read this session is reused before it is fetched again.
PAGE_TTL = 3600.0
#: Pages a session keeps at once; the least recently used go first.
MAX_PAGES = 256


@dataclass(frozen=True, slots=True)
class _Failure:
    expires: float
    tries: int
    kind: FetchKind | None
    status: int | None


class Pages:
    """Pages read this session, kept whole so the model can page through them.

    Reading on through a long page, or searching it, then costs no request.
    """

    def __init__(self) -> None:
        self._texts: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._active: dict[str, Future[str]] = {}
        self._failures: dict[str, _Failure] = {}
        self._limited: dict[str, float] = {}

    def identity(self, url: str) -> tuple[str, str]:
        with self._lock:
            cached = self._texts.get(normalize_url(url))
        if cached is None:
            return "", ""
        text = cached[1]
        return (
            text.destination if isinstance(text, Document) else url,
            hashlib.sha256(text.encode()).hexdigest(),
        )

    def has(self, url: str) -> bool:
        """True when ``url`` is already in the cache and has not expired."""
        key = normalize_url(url)
        with self._lock:
            cached = self._texts.get(key)
            if cached is None:
                return False
            if _now() - cached[0] >= PAGE_TTL:
                del self._texts[key]
                return False
            return True

    def text(self, url: str) -> str:
        key = normalize_url(url)
        with self._lock:
            cached = self._texts.pop(key, None)
            if cached is not None and _now() - cached[0] < PAGE_TTL:
                self._texts[key] = cached
                return cached[1]
            active = self._active.get(key)
            leader = active is None
            tries = 0
            if active is None:
                tries = self._admit(key, url)
                active = Future[str]()
                self._active[key] = active
        future = active
        if not leader:
            return future.result()
        return self._acquire(url, key, future, tries)

    def _acquire(self, url: str, key: str, future: Future[str], tries: int) -> str:
        try:
            text = read(url)
            with self._lock:
                self._failures.pop(key, None)
                self._texts[key] = (_now(), text)
                while len(self._texts) > MAX_PAGES:
                    del self._texts[next(iter(self._texts))]
            future.set_result(text)
            return text
        except BaseException as exc:
            if isinstance(exc, WebError):
                self._remember_failure(key, tries, exc)
            if tries and isinstance(exc, FetchError) and exc.retryable:
                exhausted = FetchError(
                    exc.kind,
                    exc.url,
                    status=exc.status,
                    detail=exc.detail,
                    retry_after=exc.retry_after,
                    exhausted=True,
                )
                future.set_exception(exhausted)
                raise exhausted from exc
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._active[key]

    def _remember_failure(self, key: str, tries: int, error: WebError) -> None:
        delay = error.retry_after if isinstance(error, FetchError) else None
        with self._lock:
            now = _now()
            self._failures.pop(key, None)
            self._failures[key] = _Failure(
                now + max(120.0, delay or 0.0),
                tries + 1,
                error.kind if isinstance(error, FetchError) else None,
                error.status if isinstance(error, FetchError) else None,
            )
            if len(self._failures) > MAX_PAGES:
                del self._failures[next(iter(self._failures))]
            if isinstance(error, FetchError) and error.kind == "rate_limited":
                origin = urlsplit(key).netloc
                until = now + (delay if delay is not None else 30.0)
                self._limited[origin] = max(self._limited.get(origin, 0.0), until)

    def _admit(self, key: str, url: str) -> int:
        delay = self._limited.get(urlsplit(key).netloc, 0.0) - _now()
        if delay > 0:
            raise FetchError("rate_limited", url, status=429, retry_after=delay)
        failed = self._failures.get(key)
        if not failed or failed.expires <= _now():
            return 0
        if failed.kind is None:
            msg = "Not run. This route already failed. Use a different source."
            raise DeferredError(msg)
        if failed.kind not in _RETRYABLE or failed.tries >= 2:
            msg = (
                "not run. This document already failed "
                f"({failed.kind}, status {failed.status}). "
            )
            msg += "Use a different source."
            raise DeferredError(msg)
        return failed.tries


def window(text: str, offset: int, size: int) -> str:
    """``size`` characters of ``text`` from ``offset``, saying how to read on.

    A part ends at a line break where there is one in its second half, so
    lines are not cut in two. Raises :class:`WebError` for an offset past
    the end.
    """
    if offset < 0:
        msg = f"offset must be non-negative, got {offset}"
        raise WebError(msg)
    total = len(text)
    start = offset
    if start and start >= total:
        msg = f"offset {offset} is past the end of the page ({total:,} characters)"
        raise WebError(msg)
    end = min(total, start + size)
    if end < total:
        newline = text.rfind("\n", start + size // 2, end)
        if newline != -1:
            end = newline + 1
    body = text[start:end].rstrip()
    head = f"[Continuing from character {start:,} of {total:,}.]\n\n" if start else ""
    if end >= total:
        return f"{head}{body}"
    return (
        f"{head}{body}\n\n[Characters {start:,}-{end:,} of {total:,}. To read on, "
        f"call fetch_url with offset {end}, or use find_in_page to jump to what "
        "you need.]"
    )


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    ]
)
#: Characters shown either side of a match on a long line.
_CONTEXT = 250


def find_passages(text: str, query: str, *, limit: int = 8) -> str:
    """The lines of ``text`` that match ``query``, best first, with offsets.

    A line scores by how many of the query's words it contains, and gets a
    bonus for the whole phrase. Matching ignores case and finds words inside
    longer ones ("pasta" in "pastas"). Each passage carries an offset to read
    on from with ``fetch_url``.
    """
    phrase = " ".join(query.casefold().split())
    tokens = re.findall(r"\w[\w'-]*", phrase)
    if not tokens:
        msg = "find_in_page needs some words to look for"
        raise WebError(msg)
    words = list(dict.fromkeys([w for w in tokens if w not in _STOPWORDS] or tokens))
    scored: list[tuple[int, int, str]] = []
    position = 0
    for line in text.splitlines(keepends=True):
        folded = line.casefold()
        hits = [folded.find(word) for word in words if word in folded]
        if hits:
            score = len(hits) + (
                len(words) if len(words) > 1 and phrase in folded else 0
            )
            first = min(hits)
            scored.append((score, position, _passage(line, first, position)))
        position += len(line)
    if not scored:
        return (
            f"No passages match {query!r} in this page ({len(text):,} "
            "characters). Try other words (a synonym, singular or plural), or "
            "read the page with fetch_url."
        )
    best = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
    shown = "\n".join(
        passage for _, _, passage in sorted(best, key=operator.itemgetter(1))
    )
    count = len(scored)
    noun = "passage" if count == 1 else "passages"
    of = f"{len(best)} of " if len(best) < count else ""
    return (
        f"{of}{count} {noun} matching {query!r} ({len(text):,} characters in "
        f"all), as @offset: text\n{shown}\n\nRead around one with fetch_url "
        "and its offset."
    )


def _passage(line: str, first: int, position: int) -> str:
    """One matching line as ``@offset: text``, cut down around the match."""
    if len(line) <= 2 * _CONTEXT:
        return f"@{position}: {' '.join(line.split())}"
    start = max(0, first - _CONTEXT)
    end = first + _CONTEXT
    lead = "…" if start else ""
    tail = "…" if end < len(line) else ""
    return f"@{position + start}: {lead}{' '.join(line[start:end].split())}{tail}"


def _now() -> float:
    return time.monotonic()


# -- telling a refusal from a page --------------------------------------------

#: Bot checks a site may serve, by a marker in their HTML. Only short pages are
#: checked: a real page can embed a CAPTCHA widget in a form and still be full
#: of content.
_BOT_CHECKS: tuple[tuple[str, str], ...] = (
    ("challenge-platform", "Cloudflare"),
    ("cf-chl", "Cloudflare"),
    ("attention required! | cloudflare", "Cloudflare"),
    ("captcha-delivery.com", "DataDome"),
    ("px-captcha", "PerimeterX"),
    ("_incapsula_resource", "Imperva"),
    ("you don't have permission to access", "Akamai"),
    ("verify you are human", "the site"),
    ("are you a robot", "the site"),
    ("unusual traffic", "the site"),
    ("captcha", "the site"),
)
_CHALLENGE_MAX_CHARS = 2000
_JS_ONLY = re.compile(
    r"(enable|requires?|turn on) javascript|javascript (is )?(required|disabled)",
    re.IGNORECASE,
)


def _bot_check(response: httpx.Response) -> str | None:
    """Who is challenging us, if ``response`` is a bot check rather than a page."""
    if response.headers.get("cf-mitigated", "").lower() == "challenge":
        return "Cloudflare"
    html = response.text.lower()
    return next((name for marker, name in _BOT_CHECKS if marker in html), None)


def _status_error(url: str, response: httpx.Response) -> FetchError:
    status = response.status_code
    checker = _bot_check(response) if status in {403, 429, 503} else None
    if checker is not None:
        return FetchError(
            "blocked", url, status=status, detail=f"a bot check from {checker}"
        )
    if status == 429:
        wait = _retry_after(response)
        return FetchError("rate_limited", url, status=status, retry_after=wait)
    kind: FetchKind
    if status == 403:
        kind = "blocked"
    elif status in {404, 410}:
        kind = "not_found"
    elif status >= 500:
        kind = "server_error"
    else:
        kind = "rejected"
    return FetchError(kind, url, status=status)


def _retry_after(response: httpx.Response, *, now: float | None = None) -> float | None:
    value = response.headers.get("retry-after", "").strip()
    if value.isascii() and value.isdigit():
        return float(value)
    if value:
        try:
            return max(
                0.0,
                parsedate_to_datetime(value).timestamp()
                - (time.time() if now is None else now),
            )
        except ValueError, TypeError, OverflowError, OSError:
            return None
    return None


def truncate(text: str, max_chars: int) -> str:
    if len(text) > max_chars:
        return f"{text[:max_chars]}\n\n[truncated at {max_chars} characters]"
    return text


# -- HTTP with a guard ------------------------------------------------------


def get_guarded(
    url: str, *, headers: Mapping[str, str] = BROWSER_HEADERS
) -> httpx.Response:
    """GET ``url``, re-checking every redirect hop against the address guard."""
    current = url
    with httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=False,
        headers=dict(headers),
        trust_env=False,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            ips = _assert_public(current)
            response, next_url = _fetch_hop(client, current, ips)
            if response is not None:
                return response
            if next_url is not None:
                current = next_url
    msg = f"too many redirects starting at {url}"
    raise WebError(msg)


def _fetch_hop(
    client: httpx.Client, current: str, ips: list[str] | None
) -> tuple[httpx.Response | None, str | None]:
    targets = _pinned_targets(current, ips)
    for index, (target, extra_headers, extensions) in enumerate(targets):
        try:
            with client.stream(
                "GET", target, headers=extra_headers, extensions=extensions
            ) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise FetchError(
                            "rejected",
                            current,
                            status=response.status_code,
                            detail="missing redirect location",
                        )
                    return None, urljoin(current, location)
                _assert_small_enough_headers(response)
                body = _read_bounded(response)
        except httpx.ConnectError, httpx.ConnectTimeout:
            if index + 1 < len(targets):
                continue
            raise
        # iter_bytes already decoded the bounded body. Rebuild its headers
        # and expose the logical document URL, never the pinned IP.
        headers = response.headers.copy()
        for name in ("content-encoding", "content-length", "transfer-encoding"):
            headers.pop(name, None)
        built = httpx.Response(
            status_code=response.status_code,
            headers=headers,
            content=body,
            request=httpx.Request("GET", current),
        )
        built.raise_for_status()
        return built, None
    msg = f"could not connect to {current}"
    raise WebError(msg)


def _pinned_targets(
    current: str, ips: list[str] | None
) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
    if not ips:
        return [(current, {}, {})]
    parsed = httpx.URL(current)
    host_header = parsed.netloc.decode("ascii")
    sni = {"sni_hostname": parsed.host} if parsed.scheme == "https" else {}
    targets: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    for ip in ips:
        if ip == parsed.host:
            targets.append((current, {}, {}))
        else:
            pinned = str(parsed.copy_with(host=ip))
            targets.append((pinned, {"Host": host_header}, sni))
    return targets


def _assert_public(url: str) -> list[str] | None:
    """Refuse anything that is not a public http(s) address.

    The model chooses these URLs, so this keeps a prompt from steering the
    fetcher at localhost or the private network. Returns validated public IPs
    to pin the connection against DNS rebinding.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        msg = f"only http(s) URLs can be fetched, got {parsed.scheme or url!r}"
        raise WebError(msg)
    host = parsed.hostname
    if not host:
        msg = f"no host in URL {url!r}"
        raise WebError(msg)
    try:
        port = parsed.port
    except ValueError as exc:
        msg = f"invalid port in URL {url!r}: {exc}"
        raise WebError(msg) from exc
    try:
        infos = socket.getaddrinfo(
            host,
            port or (443 if parsed.scheme == "https" else 80),
            proto=socket.IPPROTO_TCP,
        )
    except OSError as exc:
        msg = f"could not resolve {host}: {exc}"
        raise WebError(msg) from exc
    ips: list[str] = []
    for info in infos:
        raw_ip = str(info[4][0])
        address = ipaddress.ip_address(raw_ip)
        if not address.is_global or address.is_multicast:
            msg = f"refusing to fetch {host} ({address}): not a public address"
            raise WebError(msg)
        clean_ip = raw_ip.partition("%")[0]
        if clean_ip not in ips:
            ips.append(clean_ip)
    if port is not None and port not in {80, 443}:
        msg = f"refusing to fetch {host}:{port}: only ports 80 and 443 are allowed"
        raise WebError(msg)
    return ips


def _assert_small_enough_headers(response: httpx.Response) -> None:
    declared = response.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
        msg = f"response is {declared} bytes, over the {MAX_BYTES} limit"
        raise WebError(msg)


def _read_bounded(response: httpx.Response) -> bytes:
    body = bytearray()
    for chunk in response.iter_bytes():
        body.extend(chunk)
        if len(body) > MAX_BYTES:
            msg = f"response exceeded the {MAX_BYTES} byte limit"
            raise WebError(msg)
    return bytes(body)


# The backend endpoints below are configured by the user, not chosen by the
# model, so they skip the address guard — a self-hosted SearXNG on localhost is
# a perfectly legitimate target.


_REAL_HTTPX_CLIENT = httpx.Client
_CLIENT_POOL: weakref.WeakSet[httpx.Client] = weakref.WeakSet()
_THREAD_CLIENTS = threading.local()


@atexit.register
def _close_pooled_clients() -> None:
    for client in list(_CLIENT_POOL):
        client.close()
    _CLIENT_POOL.clear()


@contextmanager
def _search_client(*, follow_redirects: bool = False) -> Generator[httpx.Client]:
    if httpx.Client is not _REAL_HTTPX_CLIENT:
        with httpx.Client(timeout=TIMEOUT, follow_redirects=follow_redirects) as client:
            yield client
        return
    cache: dict[bool, httpx.Client] | None = getattr(_THREAD_CLIENTS, "clients", None)
    if cache is None:
        cache = {}
        _THREAD_CLIENTS.clients = cache
    client = cache.get(follow_redirects)
    if client is None or client.is_closed:
        client = _REAL_HTTPX_CLIENT(
            timeout=TIMEOUT,
            follow_redirects=follow_redirects,
            headers={"User-Agent": USER_AGENT},
        )
        cache[follow_redirects] = client
        _CLIENT_POOL.add(client)
    client.cookies.clear()
    yield client


def _json_object(response: httpx.Response) -> dict[str, Any]:
    data = response.json()
    if not isinstance(data, dict):
        msg = f"expected a JSON object, got {type(data).__name__}"
        # ruff: ignore[type-check-without-type-error] - live_search turns ValueError into WebError
        raise ValueError(msg)
    return data


def _post_json(
    url: str, payload: Mapping[str, Any], headers: Mapping[str, str]
) -> dict[str, Any]:
    with _search_client() as client:
        response = client.post(
            url, json=dict(payload), headers={"User-Agent": USER_AGENT, **headers}
        )
        response.raise_for_status()
        return _json_object(response)


def _get_json(
    url: str, params: Mapping[str, Any], headers: Mapping[str, str]
) -> dict[str, Any]:
    with _search_client() as client:
        response = client.get(
            url, params=dict(params), headers={"User-Agent": USER_AGENT, **headers}
        )
        response.raise_for_status()
        return _json_object(response)


# -- backends ---------------------------------------------------------------


def _dict_items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _text_field(item: Mapping[str, Any], key: str) -> str:
    value = item.get(key)
    if isinstance(value, str):
        return value
    return str(value) if isinstance(value, (int, float)) else ""


def _brave(backend: SearchBackend, query: str, count: int) -> list[Result]:
    data = _get_json(
        "https://api.search.brave.com/res/v1/web/search",
        {"q": query, "count": count},
        {
            "Accept": "application/json",
            "X-Subscription-Token": backend.credential() or "",
        },
    )
    web_section = data.get("web")
    raw = web_section.get("results") if isinstance(web_section, dict) else None
    return [
        Result(
            title=_text_field(item, "title"),
            url=_text_field(item, "url"),
            snippet=_clean(_text_field(item, "description")),
        )
        for item in _dict_items(raw)
    ]


def _tavily(backend: SearchBackend, query: str, count: int) -> list[Result]:
    data = _post_json(
        "https://api.tavily.com/search",
        {"query": query, "max_results": count},
        {"Authorization": f"Bearer {backend.credential()}"},
    )
    return [
        Result(
            title=_text_field(item, "title"),
            url=_text_field(item, "url"),
            snippet=_clean(_text_field(item, "content")),
        )
        for item in _dict_items(data.get("results"))
    ]


def _exa(backend: SearchBackend, query: str, count: int) -> list[Result]:
    data = _post_json(
        "https://api.exa.ai/search",
        {"query": query, "numResults": count, "contents": {"text": True}},
        {"x-api-key": backend.credential() or ""},
    )
    results: list[Result] = []
    for item in _dict_items(data.get("results")):
        url = _text_field(item, "url")
        title = _text_field(item, "title") or url
        snippet = _clean(_text_field(item, "text"))[:300]
        results.append(Result(title=title, url=url, snippet=snippet))
    return results


def _searxng(backend: SearchBackend, query: str, count: int) -> list[Result]:
    base = (backend.instance_url() or "").rstrip("/")
    data = _get_json(
        f"{base}/search", {"q": query, "format": "json", "count": count}, {}
    )
    return [
        Result(
            title=_text_field(item, "title"),
            url=_text_field(item, "url"),
            snippet=_clean(_text_field(item, "content")),
        )
        for item in _dict_items(data.get("results"))
    ]


def _duckduckgo(_backend: SearchBackend, query: str, count: int) -> list[Result]:
    """Scrape the keyless HTML endpoint. Unofficial, so it may break."""
    with _search_client(follow_redirects=True) as client:
        response = client.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query},
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
    parser = _DuckDuckGoParser()
    parser.feed(response.text)
    return parser.results()[:count]


def _ddg_url(href: str) -> str:
    cleaned = href.strip()
    if cleaned.startswith("//"):
        cleaned = f"https:{cleaned}"
    elif cleaned.startswith("/l/"):
        cleaned = urljoin("https://lite.duckduckgo.com", cleaned)
    parsed = urlparse(cleaned)
    if (parsed.hostname or "").lower().endswith(
        "duckduckgo.com"
    ) and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return target
    return cleaned


_RUNNERS: Mapping[str, Any] = {
    "brave": _brave,
    "tavily": _tavily,
    "exa": _exa,
    "searxng": _searxng,
    "duckduckgo": _duckduckgo,
}


# -- HTML ------------------------------------------------------------------

_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_BREAK_TAGS = frozenset({
    "p", "br", "div", "section", "article", "li", "tr",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
})  # fmt: skip


class _TextExtractor(HTMLParser):
    """Turn HTML into readable text without pulling in a parser dependency."""

    def __init__(self, *, base_url: str | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._has_base = False
        self._in_row = False
        self._segments: list[str] = []
        self._parts: list[str] = []
        self._pre_parts: list[str] = []
        self._skipped: list[str] = []
        self._pre_depth = 0
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def _flush_normal(self) -> None:
        if self._parts:
            if text := _collapse("".join(self._parts)):
                self._segments.append(text)
            self._parts.clear()

    def _flush_pre(self) -> None:
        if self._pre_parts:
            raw = "".join(self._pre_parts).strip("\r\n")
            lines = [line.rstrip() for line in raw.splitlines()]
            if any(lines):
                self._segments.append("\n".join(lines))
            self._pre_parts.clear()

    def _set_base(self, attrs: list[tuple[str, str | None]]) -> None:
        if self._has_base or self._skipped not in ([], ["head"]):
            return
        if base := _link_target(dict(attrs).get("href") or "", self._base_url):
            self._base_url = base
            self._has_base = True

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "base":
            self._set_base(attrs)
            return
        if tag in _SKIP_TAGS:
            self._skipped.append(tag)
            return
        if self._skipped:
            return
        if tag == "pre":
            self._flush_normal()
            self._pre_depth += 1
            return
        if tag in {"th", "td"}:
            if self._in_row:
                self._parts.append(" | ")
            self._in_row = True
        elif tag == "a":
            href = dict(attrs).get("href") or ""
            self._link_href = _link_target(href, self._base_url)
            self._link_text = []
        elif tag in _BREAK_TAGS:
            if tag == "tr":
                self._in_row = False
            target = self._pre_parts if self._pre_depth else self._parts
            target.append("\n")

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            if self._skipped:
                self._skipped.pop()
            return
        if self._skipped:
            return
        if tag == "pre":
            self._end_pre()
            return
        if tag == "a":
            self._end_link()
        elif tag in _BREAK_TAGS:
            target = self._pre_parts if self._pre_depth else self._parts
            target.append("\n")

    def _end_pre(self) -> None:
        if self._pre_depth == 1:
            self._flush_pre()
        if self._pre_depth:
            self._pre_depth -= 1

    def _end_link(self) -> None:
        if self._link_href:
            label = " ".join("".join(self._link_text).split())
            if label and self._link_href not in label:
                dest = self._pre_parts if self._pre_depth else self._parts
                dest.append(f" ({self._link_href})")
        self._link_href = None
        self._link_text = []

    @override
    def handle_data(self, data: str) -> None:
        if self._skipped:
            return
        if self._link_href:
            self._link_text.append(data)
        if self._pre_depth:
            self._pre_parts.append(data)
        else:
            self._parts.append(data if data.strip() else " ")

    def text(self) -> str:
        self._flush_normal()
        self._flush_pre()
        return "\n".join(self._segments)


def _link_target(href: str, base_url: str | None) -> str | None:
    cleaned = href.strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    if cleaned.lower().startswith(("javascript:", "data:", "vbscript:")):
        return None
    if base_url:
        try:
            resolved = urljoin(base_url, cleaned)
        except ValueError:
            return None
        return resolved if resolved.startswith(("http://", "https://")) else None
    if cleaned.startswith("//"):
        return f"https:{cleaned}"
    return cleaned if cleaned.startswith(("http://", "https://")) else None


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._links: list[tuple[str, str]] = []
        self._snippets: list[str] = []
        self._in_link = False
        self._in_snippet = False
        self._href = ""
        self._title: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "a" and "result-link" in classes:
            self._in_link = True
            self._href = values.get("href") or ""
            self._title = []
        elif tag == "td" and "result-snippet" in classes:
            self._in_snippet = True
            # Each link owns a slot even when its snippet is absent.

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            self._links.append((_collapse("".join(self._title)), self._href))
            self._snippets.append("")
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False

    @override
    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._title.append(data)
        elif self._in_snippet and self._snippets:
            self._snippets[-1] += data

    def results(self) -> list[Result]:
        out: list[Result] = []
        for (title, raw_url), snippet in zip(
            self._links, _padded(self._snippets, len(self._links)), strict=False
        ):
            url = _ddg_url(raw_url)
            if url.startswith(("http://", "https://")):
                out.append(
                    Result(title=_clean(title), url=url, snippet=_clean(snippet))
                )
        return out


def html_to_text(html: str, *, base_url: str | None = None) -> str:
    parser = _TextExtractor(base_url=base_url)
    parser.feed(html)
    return parser.text()


def _padded(values: list[str], size: int) -> Iterator[str]:
    for index in range(size):
        yield values[index] if index < len(values) else ""


def _collapse(text: str) -> str:
    lines = (" ".join(line.split()) for line in text.splitlines())
    kept = [line for line in lines if line]
    return "\n".join(kept)


def _clean(text: str) -> str:
    return _collapse(html_to_text(text)).replace("\n", " ").strip()


def render(results: list[Result]) -> str:
    """Format results for a tool message."""
    if not results:
        return "No results."
    rows = []
    seen: dict[str, int] = {}
    for rank, result in enumerate(results, start=1):
        key = normalize_url(result.url)
        if key in seen:
            rows.append(f"[{rank}] Same destination as [{seen[key]}].")
        else:
            rows.append(result.render(rank))
            seen[key] = rank
    return "\n\n".join(rows)


def dumps(results: list[Result]) -> str:
    return json.dumps(
        [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in results]
    )
