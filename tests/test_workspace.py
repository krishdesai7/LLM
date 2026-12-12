"""End-to-end research state checks with no network access."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from conftest import REF, FakeClient, text_chunk, tool_call_chunks

from llm import ledger, web
from llm.chat import ChatSession, TurnState
from llm.gui.store import ChatStore, Settings
from llm.tools import web_toolbox
from llm.trace import Trace

if TYPE_CHECKING:
    from pathlib import Path


def test_projection_and_recall() -> None:
    notes = ledger.Ledger()
    notes.apply({"items": [f"item{i}" + "z" * 60 for i in range(300)]})
    notes.apply(
        {"item": "late", "finding": "a" * 600 + "exception", "evidence": "disputed"}
    )
    assert len(notes.render()) <= ledger.NOTES_CHARS
    assert "disputed" in notes.render()
    assert "exception" in notes.inspect("W301")
    notes.apply({"item": "W301", "status": "done"})
    assert notes.status_of("late") == "done"


def test_recall_after_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ChatStore(tmp_path)
    chat = store.create(Settings("fake/fake-1"))
    monkeypatch.setattr(web, "read", lambda _url: "old notice")
    client = FakeClient(
        [tool_call_chunks("fetch_url", '{"url":"https://a.com"}'), [text_chunk("ok")]]
    )
    session = ChatSession(REF, client, tools=web_toolbox())
    turn = TurnState()
    from llm.chat import Message

    store.append_message(chat, Message("user", "go", turn=turn))
    session.trace = Trace(lambda event: store.append_trace(chat, event))
    list(session.stream("go", turn=turn))
    messages = store.load(chat).messages
    notes = ledger.Ledger.from_messages(messages)
    key = next(iter(notes.sources))
    assert "old notice" in notes.inspect(key)
    notes.apply({"item": "A", "support": key, "quote": "old notice"})
    with pytest.raises(ValueError, match="quote"):
        notes.apply({"item": "A", "support": key, "quote": "new notice"})
    messages.append(Message("user", "next", turn=TurnState(fresh=True)))
    assert not ledger.Ledger.from_messages(messages).sources


def test_review_only_once() -> None:
    client = FakeClient(
        [
            tool_call_chunks("record", json.dumps({"items": ["A", "B"]})),
            [text_chunk("premature")],
            [text_chunk("remaining gaps")],
        ]
    )
    session = ChatSession(REF, client, tools=web_toolbox(), depth="research")
    assert session.send("go") == "remaining gaps"
    assert "premature" not in str(session.messages)
    assert session.last_events["review"] == 1


def test_partial_on_generation_failure() -> None:
    client = FakeClient(
        [tool_call_chunks("record", '{"item":"A","finding":"useful fact"}')]
    )
    session = ChatSession(REF, client, tools=web_toolbox(), tool_budget=1)
    client.completions.rounds.append([])
    session.send("go")
    assert session.last_turn.outcome != "complete"
    assert "useful fact" in session.messages[-1].content
    assert "partial research" in session.messages[-1].content


def test_citation_links_and_leads() -> None:
    from llm import evidence
    from llm.chat import ToolCall

    row = evidence.capture(
        ToolCall("1", "fetch_url", '{"url":"https://a.example/a(b)"}'), "v1", None
    )
    assert row
    assert (
        evidence.resolve(f"[{row.id}]", {row.id: row})
        == f"[{row.id}](https://a.example/a%28b%29)"
    )
    assert "unverified" in evidence.resolve("[S0123456789abcdef]", {})
    assert evidence.resolve("[Summary]", {}) == "[Summary]"


def test_missing_snippet_never_shifts_attribution() -> None:
    parser = web._DuckDuckGoParser()
    parser.feed(
        '<a class="result-link" href="https://a.com">A</a>'
        '<a class="result-link" href="https://b.com">B</a>'
        '<td class="result-snippet">second</td>'
    )
    assert [r.snippet for r in parser.results()] == ["", "second"]


def test_pressure_keeps_exact_versions_and_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm import evidence
    from llm.gui.runs import ChatRun

    store = ChatStore(tmp_path)
    chat = store.create(Settings("fake/fake-1"))
    versions = iter(["early quote" + " " * 8000, "late correction"])
    monkeypatch.setattr(web, "read", lambda _url: next(versions))
    for version in ("early", "late"):
        client = FakeClient(
            [
                tool_call_chunks("fetch_url", '{"url":"https://a.example"}'),
                [text_chunk(version)],
            ]
        )
        session = ChatSession(
            REF,
            client,
            messages=store.load(chat).messages,
            tools=web_toolbox(),
            history_chars=100,
        )
        run = ChatRun(chat, session, store, version, "page")
        run.start()
        assert run._done.wait(timeout=3)
    saved = store.load(chat).messages
    notes = ledger.Ledger.from_messages(saved)
    first, last = notes.sources
    assert "early quote" in notes.inspect(first)
    assert "late correction" in notes.inspect(last)
    assert notes.sources[first].document != notes.sources[last].document
    assert evidence.resolve(f"[{first}]", notes.sources).endswith("(https://a.example)")
    assert len([m for m in session.payload() if m["role"] == "tool"]) == 1
    notes.apply({"item": "period", "support": first, "status": "done"})
    notes.apply({"item": "W1", "opposes": last})
    assert "disputed" in notes.render()
    assert notes.gaps == ["W1"]
    assert first in notes.inspect("W1")
    assert last in notes.inspect("W1")


def test_idempotent_append_and_unfinished_worker(tmp_path: Path) -> None:
    from llm.chat import Message, ToolCall

    store = ChatStore(tmp_path)
    chat = store.create(Settings("fake/fake-1"))
    store.append_message(chat, Message("user", "go", turn=TurnState()))
    call = ToolCall("d", "delegate", '{"item":"A","task":"check A"}')
    request = Message("assistant", "", [call])
    store.append_message(chat, request)
    store.append_message(chat, request)
    saved = store.load(chat).messages
    assert len(saved) == 3
    assert "unknown" in saved[-1].content
    assert ledger.Ledger.from_messages(saved).status_of("A") == "in_progress"


def test_scoped_identity_and_explicit_consolidation() -> None:
    notes = ledger.Ledger()
    notes.apply(
        {"item": "name", "qualifier": "2025", "alias": "old", "finding": "early"}
    )
    notes.apply({"item": "name", "qualifier": "2026", "finding": "late"})
    assert notes.identity("old") == "W1"
    assert notes.identity("name (2026)") == "W2"
    with pytest.raises(ValueError, match="alias"):
        notes.apply({"item": "W2", "alias": "old"})
    notes.apply({"item": "W2", "merge_from": "W1"})
    assert "early" in notes.inspect("W2")
    assert "late" in notes.inspect("W2")
    assert "early" in notes.inspect("W1")
    notes.apply({"item": "exception", "split_from": "W2"})
    assert notes.status_of("W2") == "in_progress"
    assert "W2" in notes.inspect("W3")
