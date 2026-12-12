from __future__ import annotations

from typing import TYPE_CHECKING, Self

import httpx
import pytest

from llm import reddit, web

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from httpx import Client, Request, Response

# Trimmed from a real Redlib thread page: site chrome, a post, and a comment
# with a nested reply.
THREAD_HTML = """
<nav><a href="/">redlib.</a> Feeds MAIN FEEDS</nav>
<div class="post highlighted">
  <p class="post_header">
    <a class="post_subreddit" href="/r/FoodNYC">r/FoodNYC</a>
    <span class="dot">&bull;</span>
    <a class="post_author " href="/user/CJ9103">u/CJ9103</a>
    <span class="created" title="May 11 2025, 12:29:29 UTC">May 11 &#39;25</span>
  </p>
  <h1 class="post_title">
    <a href="/r/FoodNYC/search?q=flair" class="post_flair"><span>Question</span></a>
    Dinner recommendations (Italian, Burger, Steak)
  </h1>
  <div class="post_body"><div class="md"><p>Visiting in June.</p>
<ul>
<li><strong>Cuisine:</strong> Italian</li>
<li>Rubirosa</li>
</ul>
</div></div>
  <div class="post_score" title="5">5<span class="label"> Upvotes</span></div>
  <div class="post_footer"><ul id="post_links"><li>
    <a href="#popup">reddit</a>
    <div class="popup" id="popup"><div class="popup-inner">
      <h1>You are about to leave Redlib</h1><p>Do you want to continue?</p>
      <svg><style>.cls-1{fill:#000}</style></svg>
    </div></div>
  </li></ul></div>
</div>
<div class="thread">
<div id="a1" class="comment">
  <div class="comment_left">
    <p class="comment_score" title="2">2</p><div class="line"></div>
  </div>
  <details class="comment_right" open>
    <summary class="comment_data">
      <a class="comment_author  " href="/user/Garcon">u/Garcon</a>
      <a href="/r/FoodNYC/comments/1kjzwrv/x/a1/" class="created"
         title="May 11 2025, 15:03:48 UTC">May 11 &#39;25</a>
    </summary>
    <div class="comment_body "><div class="md"><p>Authentic Italian:</p>
<p>Via Carota<br>Rezdôra</p>
</div></div>
    <blockquote class="replies">
<div id="a2" class="comment">
  <div class="comment_left"><p class="comment_score" title="1">1</p></div>
  <details class="comment_right" open>
    <summary class="comment_data">
      <a class="comment_author  op" href="/user/CJ9103">u/CJ9103</a>
      <a href="#" class="created" title="May 11 2025, 18:48:37 UTC">May 11 &#39;25</a>
    </summary>
    <div class="comment_body "><div class="md"><p>Thank you!!</p></div></div>
  </details>
</div>
    </blockquote>
  </details>
</div>
</div>
"""

LISTING_HTML = """
<div class="post" id="1gxr0k4">
  <p class="post_header">
    <a class="post_subreddit" href="/r/FoodNYC">r/FoodNYC</a>
    <a class="post_author " href="/u/sohoships">u/sohoships</a>
    <span class="created" title="Nov 23 2024, 04:05:58 UTC">Nov 23 &#39;24</span>
  </p>
  <h2 class="post_title">
    <a href="/r/FoodNYC/comments/1gxr0k4/why_is_italian/"
      >Why is Italian food so overpriced?</a>
  </h2>
  <div class="post_score" title="968">968<span class="label"> Upvotes</span></div>
  <div class="post_body post_preview"><div class="md"><p>My take on it.</p></div></div>
  <div class="post_footer">
    <a href="/r/FoodNYC/comments/1gxr0k4/why_is_italian/" class="post_comments"
       title="417 comments">417 comments</a>
  </div>
</div>
"""

FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>Dinner recommendations (Italian, Burger, Steak) : FoodNYC</title>
<entry>
  <author><name>/u/CJ9103</name></author>
  <content type="html">&lt;div class=&quot;md&quot;&gt;
    &lt;p&gt;Visiting in June.&lt;/p&gt;&lt;/div&gt;</content>
  <link href="https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/x/"/>
  <updated>2025-05-11T12:29:29+00:00</updated>
  <title>Dinner recommendations (Italian, Burger, Steak)</title>
</entry>
<entry>
  <author><name>/u/Garcon</name></author>
  <content type="html">&lt;p&gt;Via Carota&lt;/p&gt;</content>
  <link href="https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/x/a1/"/>
  <updated>2025-05-11T15:03:48+00:00</updated>
  <title>/u/Garcon on Dinner recommendations (Italian, Burger, Steak)</title>
</entry>
</feed>
"""


@pytest.fixture(autouse=True)
def _no_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(reddit.REDDIT_URL_VAR, raising=False)
    monkeypatch.setattr(reddit, "_sleep", lambda _seconds: None)
    # no test may start a real Redlib
    monkeypatch.setattr(reddit.shutil, "which", lambda _name: None)
    monkeypatch.setattr(reddit, "_launched", {})


class _FakeRedlib:
    """Stands in for ``subprocess.Popen``; Redlib "answers" once launched."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, exits: str = "") -> None:
        """``exits``, if given, is what Redlib prints before dying on startup."""
        self.launches: list[tuple[list[str], dict[str, Any]]] = []
        self.exits = exits
        self.stopped_at_exit: list[object] = []
        monkeypatch.setattr(reddit.shutil, "which", lambda _name: "/bin/redlib")
        monkeypatch.setattr(reddit.subprocess, "Popen", self._popen)
        monkeypatch.setattr(reddit.atexit, "register", self._at_exit)
        monkeypatch.setattr(reddit, "_answering", lambda *_a, **_k: self.running)

    @property
    def running(self) -> bool:
        return bool(self.launches) and not self.exits

    def _popen(self, command: list[str], **kwargs: Any) -> Self:
        self.launches.append((command, kwargs))
        if self.exits:
            kwargs["stderr"].write(self.exits.encode())
        return self

    def _at_exit(self, _func: Any, proc: Any) -> None:
        self.stopped_at_exit.append(proc)

    def poll(self) -> int | None:
        return 1 if self.exits else None


def _thread_once_running(redlib: _FakeRedlib) -> Callable[[Request], Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.reddit.com":
            return httpx.Response(200, text=FEED_XML)
        if not redlib.running:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, html=THREAD_HTML)

    return handler


def _serve(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    """Answer every HTTP request in-process, recording what was asked."""
    seen: list[httpx.Request] = []
    monkeypatch.setattr(web, "_assert_public", lambda _url: None)
    real_client = httpx.Client

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def client(**kwargs: Any) -> Client:
        kwargs["transport"] = httpx.MockTransport(recording)
        return real_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    return seen


# -- which URLs are ours ----------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/",
        "https://old.reddit.com/r/FoodNYC/",
        "https://reddit.com/r/FoodNYC/",
        "https://redd.it/1kjzwrv",
    ],
)
def test_reddit_urls_are_handled(url: str) -> None:
    assert reddit.handles(url)


@pytest.mark.parametrize(
    "url", ["https://example.com/r/x", "https://notreddit.com/", "https://reddit.co/"]
)
def test_other_urls_are_not(url: str) -> None:
    assert not reddit.handles(url)


# -- rendering Redlib pages -------------------------------------------------


def test_thread_renders_post_and_comment_tree() -> None:
    text = reddit.render_redlib(THREAD_HTML)
    assert text.splitlines()[:2] == [
        "r/FoodNYC · u/CJ9103 · May 11 2025 · 5 points",
        "# Dinner recommendations (Italian, Burger, Steak)",
    ]
    assert "- Cuisine: Italian\n- Rubirosa" in text
    assert (
        "[2] u/Garcon · May 11 2025: Authentic Italian:\n  Via Carota\n  Rezdôra"
        in text
    )
    assert "\n  [1] u/CJ9103 (OP) · May 11 2025: Thank you!!" in text


def test_site_chrome_is_dropped() -> None:
    text = reddit.render_redlib(THREAD_HTML)
    for noise in ("redlib.", "MAIN FEEDS", "leave Redlib", "cls-1", "Question"):
        assert noise not in text


def test_listing_renders_each_post_with_a_reddit_link() -> None:
    text = reddit.render_redlib(LISTING_HTML)
    assert text.splitlines() == [
        "[968] Why is Italian food so overpriced?",
        "    r/FoodNYC · u/sohoships · Nov 23 2024 · 417 comments",
        "    https://www.reddit.com/r/FoodNYC/comments/1gxr0k4/why_is_italian/",
        "    My take on it.",
    ]


def test_unrecognised_pages_render_nothing() -> None:
    assert reddit.render_redlib("<p>Something else entirely</p>") == ""


# -- the Redlib route -------------------------------------------------------


def test_fetch_goes_through_the_configured_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089/")
    seen = _serve(monkeypatch, lambda _r: httpx.Response(200, html=THREAD_HTML))
    text = web.fetch("https://old.reddit.com/r/FoodNYC/comments/1kjzwrv/?sort=top")
    assert (
        str(seen[0].url) == "http://127.0.0.1:8089/r/FoodNYC/comments/1kjzwrv/?sort=top"
    )
    assert "u/Garcon" in text


def test_short_links_map_to_the_comments_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    seen = _serve(monkeypatch, lambda _r: httpx.Response(200, html=THREAD_HTML))
    web.fetch("https://redd.it/1kjzwrv")
    assert seen[0].url.path == "/comments/1kjzwrv"


def test_instance_errors_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _serve(monkeypatch, lambda _r: httpx.Response(404, html="<p>Post not found</p>"))
    with pytest.raises(web.WebError, match="404"):
        web.fetch("https://www.reddit.com/r/x/comments/zzz/")


REFUSED_PAGE = """<main><div id="error">
    <h1>Reddit refused this <span>request&nbsp;<a class="error_help" href="#">
    <svg><path d="M2 3h6"/></svg></a></span></h1>
    <pre class="error_url">https://www.reddit.com/r/x/comments/zzz.json</pre>
    <p class="error_links"><a href="https://www.redditstatus.com/">Reddit status</a></p>
</div></main>"""
UPSTREAM_PAGE = """<div id="error">
\t<h1>Failed to parse page JSON data: expected value at line 1 column 1</h1>
\t<h3><a href="https://www.redditstatus.com/">Reddit Status</a></h3>
</div>"""


def _refusing(
    *, probe_loads: bool, page: str = REFUSED_PAGE
) -> Callable[[Request], Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/r/popular" and probe_loads:
            return httpx.Response(200, html=THREAD_HTML)
        return httpx.Response(404, html=page)

    return handler


def test_a_bad_link_is_reported_with_redlibs_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _serve(monkeypatch, _refusing(probe_loads=True))
    with pytest.raises(web.WebError) as caught:
        web.fetch(THREAD_URL)
    message = str(caught.value)
    assert "Reddit refused this request." in message
    assert "link is probably wrong" in message
    assert reddit.GIVE_UP not in message


@pytest.mark.parametrize("page", [REFUSED_PAGE, UPSTREAM_PAGE])
def test_a_redlib_cut_off_from_reddit_says_to_stop(
    monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _serve(monkeypatch, _refusing(probe_loads=False, page=page))
    with pytest.raises(web.WebError) as caught:
        web.fetch(THREAD_URL)
    message = str(caught.value)
    assert "No other Reddit page loads" in message
    assert reddit.GIVE_UP in message
    reason = "Reddit refused" if page is REFUSED_PAGE else "Failed to parse page JSON"
    assert reason in message


def test_an_unreachable_instance_falls_back_to_the_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, text=FEED_XML)

    _serve(monkeypatch, handler)
    text = web.fetch("https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/")
    assert "unreachable" in text
    assert "Via Carota" in text


# -- starting Redlib on demand ----------------------------------------------

THREAD_URL = "https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/"


def test_a_local_instance_that_is_down_gets_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://localhost:8089")
    redlib = _FakeRedlib(monkeypatch)
    _serve(monkeypatch, _thread_once_running(redlib))
    text = web.fetch(THREAD_URL)
    assert "u/Garcon" in text
    assert "unreachable" not in text
    [(command, options)] = redlib.launches
    assert command == ["/bin/redlib", "--address", "127.0.0.1", "--port", "8089"]
    assert options["start_new_session"]
    assert redlib.stopped_at_exit == [redlib]


def test_it_is_started_at_most_once_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    redlib = _FakeRedlib(monkeypatch)
    _serve(monkeypatch, _thread_once_running(redlib))
    web.fetch(THREAD_URL)
    web.fetch(THREAD_URL)
    assert len(redlib.launches) == 1


def test_a_redlib_that_exits_falls_back_to_the_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    redlib = _FakeRedlib(monkeypatch, exits=PANIC)
    _serve(monkeypatch, _thread_once_running(redlib))
    text = web.fetch(THREAD_URL)
    assert "unreachable" in text
    assert "exited on startup with code 1: Cannot parse ::1:8089 as address" in text
    assert "Via Carota" in text


PANIC = """Running Redlib v0.36.0 on ::1:8089!

thread 'main' panicked at src/server.rs:387:56:
Cannot parse ::1:8089 as address (example format: 0.0.0.0:8080)
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
"""


def test_an_ipv6_loopback_is_bound_with_brackets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://[::1]:8089")
    redlib = _FakeRedlib(monkeypatch)
    _serve(monkeypatch, _thread_once_running(redlib))
    web.fetch(THREAD_URL)
    [(command, _options)] = redlib.launches
    assert command == ["/bin/redlib", "--address", "[::1]", "--port", "8089"]


def test_a_missing_binary_is_named_as_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _serve(monkeypatch, _feed_or_refused)
    assert "redlib binary isn't on PATH" in web.fetch(THREAD_URL)


def test_a_failed_redlib_and_a_rate_limited_feed_say_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _FakeRedlib(monkeypatch, exits=PANIC)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(429, headers={"x-ratelimit-reset": "9"})

    _serve(monkeypatch, handler)
    with pytest.raises(web.WebError) as caught:
        web.fetch(THREAD_URL)
    message = str(caught.value)
    assert "exited on startup" in message
    assert "rate-limited" in message
    assert reddit.REDDIT_URL_VAR not in message  # it is already set
    assert reddit.GIVE_UP in message


def _feed_or_refused(request: httpx.Request) -> httpx.Response:
    if request.url.host == "www.reddit.com":
        return httpx.Response(200, text=FEED_XML)
    raise httpx.ConnectError("connection refused")


@pytest.mark.parametrize(
    "base", ["http://redlib.example.com:8089", "http://127.0.0.1", "http://10.0.0.5:80"]
)
def test_only_a_local_url_with_a_port_is_started(
    monkeypatch: pytest.MonkeyPatch, base: str
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, base)
    redlib = _FakeRedlib(monkeypatch)
    _serve(monkeypatch, _thread_once_running(redlib))
    assert "unreachable" in web.fetch(THREAD_URL)
    assert redlib.launches == []


def test_status_says_when_it_will_be_started(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    _FakeRedlib(monkeypatch)
    assert "starts on the first link" in reddit.status()


def test_check_without_an_instance_is_unset() -> None:
    assert reddit.check() == reddit.RedlibStatus("unset", None, reddit.status())


def test_check_sees_a_running_redlib(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089/")
    monkeypatch.setattr(reddit, "_answering", lambda *_a, **_k: True)
    status = reddit.check()
    assert (status.state, status.base) == ("running", "http://127.0.0.1:8089")


def test_check_says_a_local_redlib_is_not_running_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    redlib = _FakeRedlib(monkeypatch)
    assert reddit.check().state == "startable"
    assert redlib.launches == []  # checking never starts it


def test_check_says_an_unreachable_redlib_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://redlib.example.com:8089")
    monkeypatch.setattr(reddit, "_answering", lambda *_a, **_k: False)
    status = reddit.check()
    assert status.state == "down"
    assert "not responding" in status.message


# -- the feed route ---------------------------------------------------------


def test_without_an_instance_the_feed_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, lambda _r: httpx.Response(200, text=FEED_XML))
    text = web.fetch("https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/")
    assert str(seen[0].url) == "https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/.rss"
    assert text.splitlines()[0] == "# Dinner recommendations (Italian, Burger, Steak)"
    assert "u/CJ9103 · 2025-05-11: Visiting in June." in text
    assert "u/Garcon · 2025-05-11: Via Carota" in text


def test_the_feed_is_asked_for_with_a_descriptive_user_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _serve(monkeypatch, lambda _r: httpx.Response(200, text=FEED_XML))
    web.fetch("https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/")
    assert seen[0].headers["user-agent"] == web.USER_AGENT


def test_feed_urls_keep_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, lambda _r: httpx.Response(200, text=FEED_XML))
    web.fetch("https://www.reddit.com/r/FoodNYC/search?q=italian&restrict_sr=on")
    assert str(seen[0].url) == (
        "https://www.reddit.com/r/FoodNYC/search.rss?q=italian&restrict_sr=on"
    )


def test_the_feed_rate_limit_is_waited_out_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(reddit, "_sleep", waits.append)
    replies = iter(
        [
            httpx.Response(429, headers={"x-ratelimit-reset": "42"}),
            httpx.Response(200, text=FEED_XML),
        ]
    )
    _serve(monkeypatch, lambda _r: next(replies))
    assert "Via Carota" in web.fetch(
        "https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/"
    )
    assert waits == [42.0]


def test_a_persistent_rate_limit_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch, lambda _r: httpx.Response(429, headers={"x-ratelimit-reset": "9"})
    )
    with pytest.raises(web.WebError, match=reddit.REDDIT_URL_VAR):
        web.fetch("https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/")


def test_a_non_feed_reply_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, lambda _r: httpx.Response(200, html="<html>login</html>"))
    with pytest.raises(web.WebError, match="feed"):
        web.fetch("https://www.reddit.com/r/FoodNYC/comments/1kjzwrv/")


def test_redlib_external_link_post_is_not_prefixed_with_reddit_site() -> None:
    html = """
    <div class="post">
      <h2 class="post_title">
        <a href="https://ny.eater.com/2025/via-carota">Via Carota Review</a>
      </h2>
      <div class="post_score" title="42">42</div>
    </div>
    """
    rendered = reddit.render_redlib(html)
    assert "https://ny.eater.com/2025/via-carota" in rendered
    assert "https://www.reddit.comhttps://" not in rendered


def test_redlib_read_timeout_falls_back_once_without_second_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(reddit.REDDIT_URL_VAR, "http://127.0.0.1:8089")
    redlib_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal redlib_hits
        if request.url.host == "127.0.0.1":
            redlib_hits += 1
            raise httpx.ReadTimeout("slow reddit", request=request)
        return httpx.Response(200, text=FEED_XML)

    _serve(monkeypatch, handler)
    text = reddit.read(THREAD_URL)
    assert redlib_hits == 1
    assert "Via Carota" in text


def test_loopback_redlib_disables_proxy_trust_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(web, "_assert_public", lambda _url: None)
    seen_trust_env: list[bool] = []
    real_client = httpx.Client

    def fake_client(**kwargs: Any) -> Client:
        seen_trust_env.append(kwargs.get("trust_env", True))
        kwargs["transport"] = httpx.MockTransport(
            lambda _r: httpx.Response(200, html=THREAD_HTML)
        )
        return real_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    assert reddit._answering("http://127.0.0.1:8089", timeout=1.0)
    assert reddit._via_redlib("http://localhost:8089", "/r/FoodNYC")
    assert reddit._answering("https://redlib.example.com", timeout=1.0)
    assert seen_trust_env == [False, False, True]


def test_launched_redlib_is_tracked_per_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redlib = _FakeRedlib(monkeypatch)
    answering: set[str] = set()

    def fake_popen(command: list[str], **kwargs: Any) -> Any:
        proc = _FakeRedlib._popen(redlib, command, **kwargs)
        port = command[-1]
        answering.add(f"http://127.0.0.1:{port}")
        return proc

    monkeypatch.setattr(reddit.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(reddit, "_answering", lambda base, **_k: base in answering)
    _serve(monkeypatch, lambda _r: httpx.Response(200, html=THREAD_HTML))
    assert reddit._start_redlib("http://127.0.0.1:8089") is None
    assert reddit._start_redlib("http://127.0.0.1:8090") is None
    # A dead/unresponsive instance on 8089 blocks 8089, not 8090.
    answering.discard("http://127.0.0.1:8089")
    assert reddit._start_redlib("http://127.0.0.1:8089") is not None
    assert reddit._start_redlib("http://127.0.0.1:8090") is None
    assert [cmd[-1] for cmd, _ in redlib.launches] == ["8089", "8090"]


def test_feed_rate_limit_wait_stops_immediately_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    _serve(
        monkeypatch, lambda _r: httpx.Response(429, headers={"x-ratelimit-reset": "60"})
    )
    stop = threading.Event()
    stop.set()
    with reddit.cancel_on(stop), pytest.raises(web.WebError, match="cancelled"):
        reddit.read(THREAD_URL)


def test_discussion_metadata() -> None:
    result = reddit.render_redlib(THREAD_HTML, sort="top")
    assert '"id": "a2", "parent": "a1"' in result
    assert "partial sample" in result
    assert "sort=top" in result
    assert "/comments/1kjzwrv/x/a1/" in result
