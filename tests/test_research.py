"""Research protocol regressions under a scripted endpoint."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from conftest import REF, FakeClient, calls_of, text_chunk, tool_call_chunks

from llm import evals, repair, web
from llm.tools import web_toolbox

if TYPE_CHECKING:
    from pathlib import Path


def test_transient_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def read(url: str) -> str:
        seen.append(url)
        if len(seen) == 1:
            raise web.FetchError("timeout", url)
        return "ok"

    monkeypatch.setattr(web, "live_read", read)
    for mode in ("record", "offline", "offline"):
        with evals.Cassette(tmp_path / "t.json", mode=mode):
            with pytest.raises(web.FetchError):
                web.read("https://a.com")
            assert web.read("https://a.com") == "ok"
            assert web.read("https://a.com") == "ok"
    assert len(seen) == 2


def test_manifest_and_raw_observations(tmp_path: Path) -> None:
    client: Any = FakeClient(
        [tool_call_chunks("record", '{"item":"x"}'), [text_chunk("done")]]
    )
    run = evals.run_task(
        evals.Task("t", "q"), REF, client, cassettes=tmp_path, mode="offline", budget=1
    )
    assert "no more tools" not in run.transcript
    assert "no more tools" in client.completions.calls[1]["messages"][0]["content"]
    events = run.trace
    assert events[0]["version"] == 1
    assert events[-1]["outcome"] == "complete"
    assert len([e for e in events if e["event"] == "action"]) == run.calls == 1
    assert len([e for e in events if e["event"] == "request"]) == 2


def test_no_execution_from_prose(make_session: Any) -> None:
    example = (
        'Example: <tool_call>{"name":"record","arguments":{"item":"X"}}</tool_call>'
    )
    session = make_session(
        chunks=[text_chunk(example)], tools=web_toolbox(), tool_budget=1
    )
    assert session.send("Explain") == example
    assert not session.notes()
    assert len(calls_of(session)) == 1


def test_literal_comma_and_nonfinite() -> None:
    assert repair.parse_arguments('{"text":"literal,}",}')[0]["text"] == "literal,}"
    with pytest.raises(ValueError, match="finite"):
        repair.parse_arguments('{"x":NaN}')


def test_views_share_failure_and_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []
    clock = [10.0]
    monkeypatch.setattr(web, "_now", lambda: clock[0])

    def read(url: str) -> str:
        attempts.append(url)
        if len(attempts) == 1:
            raise web.FetchError("rate_limited", url, status=429, retry_after=15)
        return "success"

    monkeypatch.setattr(web, "read", read)
    box = web_toolbox()
    args = {"url": "https://test.example/p"}
    box.call("fetch_url", json.dumps(args))
    box.call("find_in_page", json.dumps({**args, "query": "q"}))
    assert len(attempts) == 1
    clock[0] += 16
    assert box.call("fetch_url", json.dumps(args)) == "success"


def test_failure_budget_per_document(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def read(url: str) -> str:
        attempts.append(url)
        raise web.FetchError("timeout", url)

    monkeypatch.setattr(web, "read", read)
    box = web_toolbox()
    for term in ("a", "b", "c", "d"):
        result = box.call(
            "find_in_page", json.dumps({"url": "https://test.example/p", "query": term})
        )
        if term == "b":
            assert "retry is reasonable" not in result
            assert "another source" in result
    assert len(attempts) == 2


def test_gold_requires_correct_association_and_read_source() -> None:
    from llm.evals.pilot import CASES, assess

    case = CASES[0]
    value = case.gold
    assert not assess(case, json.dumps(value), [])["supported"]
    sources = list(case.pages)
    assert assess(case, json.dumps(value), sources)["supported"] == list(value)
    wrong = {name: ["not " + pair[0], pair[1]] for name, pair in value.items()}
    assert not assess(case, json.dumps(wrong), sources)["supported"]
    assert not assess(case, "it is not 418", sources)["supported"]


def test_single_flight_and_error_prefixed_page(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    fetched = []
    gate = threading.Event()

    def read(url: str) -> str:
        fetched.append(url)
        assert gate.wait(3)
        return "Error: statistical quantity"

    monkeypatch.setattr(web, "read", read)
    box = web_toolbox()
    args = {"url": "https://test.example/a"}
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(box.call, "fetch_url", json.dumps(args))
        others = [
            pool.submit(
                box.child().call, "find_in_page", json.dumps({**args, "query": word})
            )
            for word in ("Error", "quantity")
        ]
        gate.set()
        assert not first.result().startswith("Error:")
        assert all("statistical" in future.result() for future in others)
    assert len(fetched) == 1


def test_cached_chat_and_reload_agree(tmp_path: Path, make_session: Any) -> None:
    from llm.gui.store import ChatStore, Settings

    store = ChatStore(tmp_path)
    chat_id = store.create(Settings("fake/fake-1"))
    session = make_session(
        rounds=[tool_call_chunks("record", '{"item":"private"}'), [text_chunk("done")]],
        tools=web_toolbox(),
        tool_budget=1,
    )
    list(session.stream("q"))
    for message in session.messages:
        store.append_message(chat_id, message)
    store.finish_turn(chat_id, session.last_turn)
    cold = make_session(
        messages=store.load(chat_id).messages, tools=web_toolbox(), tool_budget=1
    )
    for instance in (cold, session):
        list(instance.stream("next"))
    warm_request = calls_of(session)[-1]["messages"]
    assert warm_request == calls_of(cold)[0]["messages"]
    assert warm_request[-1]["content"] == "next"
    assert "no more tools" not in str(warm_request)


def test_gold_wrong_citation_and_newline(tmp_path: Path) -> None:
    from llm.evals.pilot import CASES, assess

    case = CASES[1]
    east, west = case.gold.values()
    bad = {"East": [east[0], west[1]], "West": [west[0], east[1]]}
    assert not assess(case, json.dumps(bad), list(case.pages))["supported"]
    path = tmp_path / "suite.toml"
    path.write_text('[[task]]\nid="a"\nprompt="""first\n  second"""\n')
    assert evals.load_suite(path)[0].prompt == "first\n  second"


def test_session_isolation_of_cassettes(tmp_path: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(2)

    def worker(name: str) -> str:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"read": {"https://a.com": {"text": name}}}))
        with evals.Cassette(path, mode="offline"):
            barrier.wait(3)
            text = web.read("https://a.com")
            barrier.wait(3)
            return text

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker, ["a", "b"])) == ["a", "b"]


def test_offline_miss_does_not_disable_recorded_search(tmp_path: Path) -> None:
    path = tmp_path / "search.json"
    path.write_text(
        json.dumps(
            {
                "search": {
                    "known|5": {
                        "results": [
                            {
                                "title": "recorded",
                                "url": "https://a.com",
                                "snippet": "ok",
                            }
                        ]
                    }
                }
            }
        )
    )
    with evals.Cassette(path, mode="offline") as cassette:
        box = web_toolbox()
        box.call("web_search", '{"query":"novel"}')
        assert "recorded" in box.call("web_search", '{"query":"known"}')
        assert cassette.misses == 1


def test_http_date_delay() -> None:
    import httpx

    response = httpx.Response(
        429, headers={"retry-after": "Thu, 01 Jan 1970 00:00:50 GMT"}
    )
    assert web._retry_after(response, now=0.0) == 50


def test_e0_reconstructs_both_gold_runs(tmp_path: Path) -> None:
    from llm.evals.pilot import CASES, attempt
    from llm.registry import Registry
    from llm.trace import digest

    registry = Registry({"fake": REF.provider}, {})
    for case in CASES:
        rounds = [
            tool_call_chunks("fetch_url", json.dumps({"url": url}))
            for url in case.pages
        ]
        client: Any = FakeClient([*rounds, [text_chunk(json.dumps(case.gold))]])
        result = attempt(
            case, ("fake/fake-1", "neutral", None), registry, client, tmp_path
        )
        assert result["missing"] == []
        run = result["run"]
        assert run["outcome"] == "complete"
        assert run["calls"] == len(case.pages)
        events = run["trace"]
        assert events[-1]["last"] == digest(run["answer"])
        by_id = {obs["call"]: obs["result"] for obs in run["observations"]}
        actions = [event for event in events if event["event"] == "action"]
        assert len(actions) == len(case.pages)
        for action in actions:
            assert action["observation"] == digest(by_id[action["call"]])
        assert not any("reasoning_content" in str(e) for e in events)


def test_native_reissue_uses_original_user_turn(make_session: Any) -> None:
    leaked = '<tool_call>{"name":"record","arguments":{"item":"x"}}</tool_call>'
    session = make_session(
        rounds=[[text_chunk(leaked)], [text_chunk("complete")]], tools=web_toolbox()
    )
    assert session.send("research") == "complete"
    retry = calls_of(session)[1]["messages"]
    assert retry[-1] == {"role": "user", "content": "research"}
    assert leaked not in str(retry)


def test_worker_uses_frozen_cassette_and_emits_linked_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_delegate import Router

    path = tmp_path / "t.json"
    path.write_text(json.dumps({"read": {"https://a.com": {"text": "source"}}}))
    monkeypatch.setattr(web, "live_read", lambda _: pytest.fail("network escaped"))

    def child(_task: str, i: int) -> list[Any]:
        if not i:
            return tool_call_chunks("fetch_url", '{"url":"https://a.com"}')
        return [text_chunk("found it")]

    client: Any = Router(
        [tool_call_chunks("delegate", '{"task":"read"}'), [text_chunk("done")]], child
    )
    run = evals.run_task(
        evals.Task("t", "q"), REF, client, cassettes=tmp_path, mode="offline"
    )
    starts = [e for e in run.trace if e["event"] == "start"]
    assert len(starts) == 2
    assert starts[1]["parent"] in run.workers
    assert run.calls == 2
    assert run.failed == 0
    assert run.misses == 0


def test_distinct_query_variants_dont_close_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def read(url: str) -> str:
        if "restricted" in url:
            raise web.FetchError("blocked", url, status=403)
        return "article"

    monkeypatch.setattr(web, "read", read)
    box = web_toolbox()
    for path in ("restricted?a=1", "restricted?a=2"):
        box.call("fetch_url", json.dumps({"url": f"https://a.com/{path}"}))
    assert box.call("fetch_url", '{"url":"https://a.com/open"}') == "article"


def test_permanent_route_failure_and_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []
    clock = [0.0]
    monkeypatch.setattr(web, "_now", lambda: clock[0])

    def read(url: str) -> str:
        attempts.append(url)
        raise web.WebError("route unavailable")

    monkeypatch.setattr(web, "read", read)
    box = web_toolbox()
    box.call("fetch_url", '{"url":"https://a.com"}')
    box.call("find_in_page", '{"url":"https://a.com","query":"term"}')
    assert len(attempts) == 1
    clock[0] += 121
    box.call("fetch_url", '{"url":"https://a.com"}')
    assert len(attempts) == 2


def test_server_outage_spans_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def unavailable(query: str, *, count: int) -> list[web.Result]:
        assert count == web.DEFAULT_RESULTS
        called.append(query)
        raise web.FetchError("server_error", "https://backend.example", status=502)

    monkeypatch.setattr(web, "search", unavailable)
    box = web_toolbox()
    for query in ["alpha", "beta", "gamma"]:
        box.call("web_search", json.dumps({"query": query}))
    assert called == ["alpha", "beta"]
