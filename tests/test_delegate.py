"""Sub-agents: one branch of a task, researched in a fresh context."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from conftest import (
    REF,
    FakeChunk,
    FakeStream,
    FakeUsage,
    text_chunk,
    tool_call_chunks,
)

from llm import delegate, depth, evals
from llm.chat import ChatSession
from llm.delegate import SUBAGENT_PROMPT
from llm.ledger import Ledger
from llm.tools import Tool, ToolBox, web_toolbox

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: A phrase only the sub-agent's system prompt contains.
CHILD_MARK = SUBAGENT_PROMPT.split(".")[0]


class Router:
    """A fake client that answers the parent by script and each sub-agent by task."""

    def __init__(
        self,
        parent_rounds: list[list[Any]],
        child: Callable[[str, int], list[Any]],
    ) -> None:
        self.parent_rounds = parent_rounds
        self.child = child
        self.parent_requests: list[dict[str, Any]] = []
        self.child_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> FakeStream:
        messages = kwargs["messages"]
        if CHILD_MARK in messages[0]["content"]:
            task = messages[1]["content"]
            with self._lock:
                round_no = sum(
                    r["messages"][1]["content"] == task for r in self.child_requests
                )
                self.child_requests.append(kwargs)
            return FakeStream(self.child(task, round_no))
        with self._lock:
            index = min(len(self.parent_requests), len(self.parent_rounds) - 1)
            self.parent_requests.append(kwargs)
        return FakeStream(self.parent_rounds[index])


def _delegations(*tasks: tuple[str, str | None]) -> list[Any]:
    """One parent reply delegating each ``(task, item)``."""
    chunks: list[Any] = []
    for index, (task, item) in enumerate(tasks):
        args = {"task": task} | ({"item": item} if item else {})
        chunks += tool_call_chunks(
            "delegate", json.dumps(args), call_id=f"d{index}", index=index
        )
    return chunks


def _report(
    text: str = "Summary of what I found.\nStatus: done",
) -> Callable[[str, int], list[Any]]:
    def reply(_task: str, _round: int) -> list[Any]:
        return [text_chunk(text), FakeChunk(usage=FakeUsage(5, 5))]

    return reply


def _stub_box() -> ToolBox:
    return ToolBox([Tool("web_search", "s", {"type": "object"}, lambda **_: "results")])


def _session(router: Router, **kwargs: Any) -> ChatSession:
    kwargs.setdefault("tools", _stub_box())
    return ChatSession(ref=REF, client=router, **kwargs)


def _one_delegation(child: Callable[[str, int], list[Any]] | None = None) -> Router:
    return Router(
        [_delegations(("Find X's vegetarian dishes.", "X")), [text_chunk("Final.")]],
        child or _report(),
    )


def _tool_results(session: ChatSession) -> dict[str, str]:
    return {
        m.tool_call_id or "": m.content for m in session.messages if m.role == "tool"
    }


def test_delegate_is_offered_alongside_the_tools() -> None:
    router = _one_delegation()
    list(_session(router).stream("go"))
    names = [t["function"]["name"] for t in router.parent_requests[0]["tools"]]
    assert names == ["web_search", "delegate"]


def test_delegate_can_be_turned_off() -> None:
    router = Router([[text_chunk("hi")]], _report())
    list(_session(router, max_delegates=0).stream("go"))
    names = [t["function"]["name"] for t in router.parent_requests[0]["tools"]]
    assert "delegate" not in names


def test_a_sub_agent_starts_from_a_fresh_context() -> None:
    router = _one_delegation()
    list(_session(router, system="answer in one word").stream("go"))
    request = router.child_requests[0]
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["messages"][1]["content"] == "Find X's vegetarian dishes."
    assert "answer in one word" not in request["messages"][0]["content"]
    names = [t["function"]["name"] for t in request["tools"]]
    assert "delegate" not in names
    assert "web_search" in names


def test_the_report_comes_back_as_the_tool_result() -> None:
    session = _session(_one_delegation())
    list(session.stream("go"))
    result = _tool_results(session)["d0"]
    assert result.startswith("Sub-agent report on 'X' [status: done]")
    assert "Summary of what I found." in result
    assert "Status: done" not in result


def test_the_outcome_lands_in_the_notes() -> None:
    session = _session(_one_delegation())
    list(session.stream("go"))
    ledger = Ledger.from_messages(session.messages)
    assert ledger.status_of("X") == "done"
    assert "Summary of what I found." in ledger.render()


def test_a_report_without_a_status_is_in_progress() -> None:
    session = _session(_one_delegation(_report("Found part of it.")))
    list(session.stream("go"))
    assert "[status: in_progress]" in _tool_results(session)["d0"]


def test_sub_agents_in_one_reply_run_at_the_same_time() -> None:
    both_in = threading.Barrier(2)

    def child(task: str, round_no: int) -> list[Any]:
        if round_no == 0:
            both_in.wait(timeout=5)  # breaks unless both are running at once
        return [text_chunk(f"Did {task}.\nStatus: done")]

    router = Router(
        [_delegations(("task A", "A"), ("task B", "B")), [text_chunk("Final.")]], child
    )
    session = _session(router)
    list(session.stream("go"))
    results = _tool_results(session)
    assert "Did task A." in results["d0"]
    assert "Did task B." in results["d1"]


def test_sub_agents_per_turn_are_capped() -> None:
    router = Router(
        [_delegations(("task A", None), ("task B", None)), [text_chunk("Final.")]],
        _report(),
    )
    session = _session(router, max_delegates=1)
    list(session.stream("go"))
    results = _tool_results(session)
    assert results["d0"].startswith("Sub-agent report")
    assert "not run" in results["d1"]
    assert len(router.child_requests) == 1


def test_a_sub_agents_tool_use_is_shown_with_its_label() -> None:
    def child(_task: str, round_no: int) -> list[Any]:
        if round_no == 0:
            return tool_call_chunks("web_search", '{"query": "x menu"}')
        return [text_chunk("Done.\nStatus: done")]

    session = _session(_one_delegation(child))
    deltas = list(session.stream("go"))
    shown = [d.text for d in deltas if d.kind == "tool_call"]
    assert any(text.startswith("[X] web_search(") for text in shown)


def test_usage_and_events_are_added_to_the_parent() -> None:
    session = _session(_one_delegation())
    notices = [d.text for d in session.stream("go") if d.kind == "notice"]
    assert session.last_usage is not None
    assert session.last_usage.total >= 10
    assert session.last_events["delegated"] == 1
    assert "1 sub-agent run" in notices[-1]


def test_a_failing_sub_agent_reports_an_error() -> None:
    def child(_task: str, _round: int) -> list[Any]:
        raise RuntimeError("provider exploded")

    session = _session(_one_delegation(child))
    list(session.stream("go"))
    result = _tool_results(session)["d0"]
    assert result.startswith("Error: the sub-agent failed")
    assert "provider exploded" in result


def test_a_delegation_without_a_task_shows_how_to_call_it() -> None:
    router = Router(
        [
            tool_call_chunks("delegate", '{"item": "X"}', call_id="d0"),
            [text_chunk("ok")],
        ],
        _report(),
    )
    session = _session(router)
    list(session.stream("go"))
    result = _tool_results(session)["d0"]
    assert result.startswith("Error:")
    assert '"task" (string, required)' in result


def test_stopping_the_turn_does_not_wait_for_sub_agents() -> None:
    release = threading.Event()

    def child(_task: str, _round: int) -> list[Any]:
        release.wait(timeout=5)
        return [text_chunk("late.\nStatus: done")]

    stream = _session(_one_delegation(child)).stream("go")
    for delta in stream:
        if delta.kind == "tool_call":
            break
    started = time.monotonic()
    stream.close()
    assert time.monotonic() - started < 1
    release.set()


def test_a_research_sub_agent_has_its_own_limits_and_no_depth_line(
    make_session: Any,
) -> None:
    parent = make_session(tools=web_toolbox())
    depth.apply(parent, "research")
    child = delegate.spawn(parent)
    assert (child.depth, child.soft_budget, child.tool_budget) == (None, 12, 20)
    assert child.tools is not None
    assert "record" not in child.tools
    prompt = child.system_prompt()
    assert depth.DEPTHS["research"].guidance not in prompt
    assert "record tool" not in prompt
    assert "12" in prompt
    assert "20" in prompt


def test_refused_and_bad_delegate_deltas_carry_label_prefix() -> None:
    first_round = [
        *tool_call_chunks("delegate", '{"task": ""}', call_id="bad", index=0),
        *tool_call_chunks(
            "delegate",
            json.dumps({"task": "first", "item": "Alpha"}),
            call_id="d0",
            index=1,
        ),
        *tool_call_chunks(
            "delegate",
            json.dumps({"task": "second", "item": "Beta"}),
            call_id="d1",
            index=2,
        ),
    ]
    router = Router([first_round, [text_chunk("done")]], _report("Found alpha."))
    session = _session(router, max_delegates=1)
    result_deltas = [d.text for d in session.stream("go") if d.kind == "tool_result"]
    assert any(t.startswith("[delegate] Error:") for t in result_deltas)
    assert any(t.startswith("[Beta] Error: not run.") for t in result_deltas)
    assert any(t.startswith("[Alpha] Sub-agent report") for t in result_deltas)


def test_stopped_worker_does_not_disqualify_root(tmp_path: Path) -> None:
    client: Any = _one_delegation(
        lambda _task, _round: tool_call_chunks("web_search", '{"query":"x"}')
    )
    run = evals.run_task(
        evals.Task("worker", "p"),
        REF,
        client,
        mode="offline",
        cassettes=tmp_path,
        budget=3,
    )
    assert run.calls <= 3
    assert run.answered
    assert run.answer == "Final."
    assert run.outcome == "complete"
    assert list(run.workers.values()) == ["stopped"]


def test_child_activity_has_distinct_ids_and_parent() -> None:
    def child(_task: str, i: int) -> list[Any]:
        if i == 0:
            return tool_call_chunks("web_search", '{"query":"child"}', "d0")
        return [text_chunk("ok")]

    session = _session(_one_delegation(child))
    deltas = list(session.stream("go"))
    parent, worker = [d for d in deltas if d.kind == "tool_call"]
    assert worker.parent_call_id == parent.call_id
    assert worker.call_id != parent.call_id
    assert [d.call_id for d in deltas if d.kind == "tool_result"] == [
        worker.call_id,
        parent.call_id,
    ]
    assert list(session.last_turn.workers) == [parent.call_id]


def test_nonterminal_status_is_not_a_disposition() -> None:
    session = _session(_one_delegation(_report("Status: done\nI couldn't verify it.")))
    session.send("go")
    assert "[status: in_progress]" in _tool_results(session)["d0"]


def test_silent_worker_has_deadline() -> None:
    release = threading.Event()

    def child(_task: str, _round: int) -> list[Any]:
        release.wait(timeout=3)
        return [text_chunk("late")]

    session = _session(_one_delegation(child), worker_seconds=0.05)
    try:
        assert session.send("go") == "Final."
        assert list(session.last_turn.workers.values()) == ["cancelled"]
        assert session.last_events["reserved"] > 0
    finally:
        release.set()


def test_worker_evidence_survives_failure(monkeypatch: Any) -> None:
    from llm import web

    monkeypatch.setattr(web, "read", lambda _url: "dated source v1")

    def child(_task: str, round_no: int) -> list[Any]:
        if round_no == 0:
            return tool_call_chunks("fetch_url", '{"url":"https://a.example"}')
        raise RuntimeError("lost stream")

    session = _session(_one_delegation(child), tools=web_toolbox())
    session.send("limit the comparison to 2025")
    notes = Ledger.from_messages(session.messages)
    key = next(iter(notes.sources))
    assert "dated source v1" in notes.inspect(key)
    assert list(session.last_turn.workers.values()) == ["failed"]


def test_matched_read_schedules(monkeypatch: Any) -> None:
    """Scripted E5. Identical two-document obligation and global ceilings."""
    from llm import web

    def fetch(name: str, index: int = 0) -> list[Any]:
        return tool_call_chunks(
            "fetch_url",
            json.dumps({"url": f"https://{name}.example"}),
            call_id=name,
            index=index,
        )

    def child(task: str, round_no: int) -> list[Any]:
        if round_no == 0:
            return fetch(json.loads(task)["branch"])
        return [text_chunk("Checked.\nStatus: done")]

    lock = threading.Lock()
    for mode in ("serial", "parallel", "worker"):
        active = peak = 0

        def read(url: str) -> str:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(active, peak)
            time.sleep(0.04)
            with lock:
                active -= 1
            return f"observed {url}"

        monkeypatch.setattr(web, "read", read)
        calls = (
            _delegations(("read A", "a"), ("read B", "b"))
            if mode == "worker"
            else fetch("a") + fetch("b", 1)
        )
        router = Router([calls, [text_chunk("Final.")]], child)
        session = _session(
            router,
            tools=web_toolbox(),
            parallel_reads=mode == "parallel",
            tool_budget=7,
            max_rounds=6,
        )
        start = time.monotonic()
        assert session.send("two sources") == "Final."
        duration = time.monotonic() - start
        requests = len(router.parent_requests) + len(router.child_requests)
        assert {row.text for row in session.last_turn.snapshots.values()} == {
            "observed https://a.example",
            "observed https://b.example",
        }
        assert requests == (6 if mode == "worker" else 2)
        assert session.last_events["calls"] == (4 if mode == "worker" else 2)
        assert peak == (1 if mode == "serial" else 2)
        import sys

        sys.stdout.write(
            f"{mode} {duration * 1000:.1f} ms {requests} requests peak {peak}\n"
        )


def test_worker_rejects_foreign_snapshot_and_duplicate_owner() -> None:
    router = Router(
        [_delegations(("first", "A"), ("second", "a")), [text_chunk("limits")]],
        _report("Claim [S0123456789abcdef]\nStatus: done"),
    )
    session = _session(router, tools=web_toolbox())
    session.send("only public material")
    assert len(router.child_requests) == 1
    task = json.loads(router.child_requests[0]["messages"][1]["content"])
    assert task["objective"] == ["only public material"]
    assert "in_progress" in _tool_results(session)["d0"]
    assert "already assigned" in _tool_results(session)["d1"]
    assert Ledger.from_messages(session.messages).status_of("A") == "in_progress"
