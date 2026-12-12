"""Sub-agents: handing one branch of a research task to a fresh context.

A long research turn piles every branch into one context: the thread, then
each place it names, each menu, each review page. With ``delegate`` the model
hands a branch to a sub-agent instead. That is a fresh session on the same
model, with the same web tools and an empty history, which researches the one
task and replies with a short report. The parent sees only the report, so
its context grows by a paragraph per branch rather than by every page the
branch read. Branches delegated in the same reply run at the same time.

Sub-agents share their parent's page cache and its memory of failed calls and
blocking sites, so nothing is fetched or tried twice for nothing. They can't
delegate further.
"""

from __future__ import annotations

import queue
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from . import ledger, reddit, repair
from .tools import Tool

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from .chat import ChatSession, Delta, ToolCall

__all__ = [
    "DELEGATE",
    "DELEGATE_BUDGET",
    "DELEGATE_SOFT_BUDGET",
    "MAX_PARALLEL",
    "SUBAGENT_PROMPT",
    "is_delegate",
    "run_all",
]

#: Tool calls each sub-agent may make.
DELEGATE_BUDGET: Final[int] = 20
#: Calls after which a sub-agent is told it very likely has enough.
DELEGATE_SOFT_BUDGET: Final[int] = 12
#: Sub-agents running at once. Providers cap concurrent requests per key, and
#: a sub-agent is a stream of requests of its own.
MAX_PARALLEL: Final[int] = 4
#: Longest report passed back; the prompt asks for far less.
REPORT_CHARS: Final[int] = 6_000

SUBAGENT_PROMPT: Final[str] = (
    "You are a sub-agent: another agent handed you one part of a bigger "
    "research task, and it will see only your final reply, none of your tool "
    "calls. Research the task you are given thoroughly with your tools, but "
    "stay within its scope. Your final reply is a report for that agent: "
    "start with a one- or two-sentence summary, then the specifics, each "
    "with the URL it came from, then anything you could not verify. Keep it "
    "under about 300 words. End with a line saying 'Status: done' if you "
    "answered the task, 'Status: dead_end' if no route found the answer, or "
    "'Status: in_progress' if you ran out of tool calls partway."
)

#: Added to the parent's preamble while delegating is on.
GUIDANCE: Final[str] = (
    "For a question with many independent items that each need several "
    "calls (each restaurant's menu and reviews, say), hand items to delegate. "
    "Each runs as a sub-agent with a fresh context, several at once, and "
    "reports back with its sources; with an item named, the outcome goes "
    "straight into your notes. A sub-agent sees nothing of this conversation, "
    "so give it a self-contained task with what you already know (the name, "
    "the city, a URL). You can start up to {max} per turn. Do quick items "
    "yourself."
)

DELEGATE: Final[Tool] = Tool(
    name=ledger.DELEGATE,
    description=(
        "Hand one part of a research task to a sub-agent: a fresh copy of you "
        "with the same web tools and an empty context, which researches it and "
        "replies with a short report and its sources. Several delegate calls "
        "in one reply run at the same time. The sub-agent sees nothing of this "
        "conversation, so the task must stand on its own."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": (
                    "What to find out, with everything needed to do it, e.g. "
                    "'Find which pastas on Via Carota's current dinner menu "
                    "(West Village, NYC; viacarota.com) are vegetarian.'"
                ),
            },
            "item": {
                "type": "string",
                "description": (
                    "The item in your notes this is about; the outcome is "
                    "recorded there."
                ),
            },
        },
        "required": ["task"],
    },
    # Run by the session itself (see run_all), never through a ToolBox.
    run=lambda **_: "",
)

_STATUS_LINE = re.compile(
    r"^[\W_]*status[\W_]*:?[\s*_]*(?P<status>[a-z][a-z _-]*?)[\s*_.]*$",
    re.IGNORECASE | re.MULTILINE,
)


def is_delegate(call: ToolCall) -> bool:
    return repair.canonical_name(call.name, (DELEGATE.name,)) is not None


def run_all(
    parent: ChatSession,
    calls: list[ToolCall],
    answer: Callable[[ToolCall, str], None],
) -> Generator[Delta]:
    """Run each delegate call in ``calls``, passing each result to ``answer``.

    Streams the sub-agents' tool use as it happens, labelled with their item
    or task, and one ``tool_result`` as each finishes. Closing the stream
    tells the sub-agents to stop at their next step, without waiting for them.
    """
    from .chat import Delta, Outcome  # imports this module

    jobs: list[tuple[ToolCall, str, str | None, str]] = []
    for call in calls:
        problem, task, item, label = _parse(call)
        if problem:
            answer(call, problem)
            yield Delta(
                kind="tool_result",
                text=f"[{label}] {_head(problem)}",
                call_id=call.local_id,
            )
        elif parent.delegates_used >= parent.max_delegates:
            refused = (
                f"Error: not run. This turn has used all {parent.max_delegates} "
                "of its sub-agents; do the rest yourself."
            )
            answer(call, refused)
            yield Delta(
                kind="tool_result",
                text=f"[{label}] {_head(refused)}",
                call_id=call.local_id,
            )
        else:
            parent.delegates_used += 1
            jobs.append((call, task, item, label))
    if not jobs:
        return
    updates: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop = threading.Event()
    pool = ThreadPoolExecutor(
        max_workers=min(MAX_PARALLEL, len(jobs)), thread_name_prefix="subagent"
    )
    try:
        for job in jobs:
            parent.last_turn.workers[job[0].local_id] = Outcome.INTERRUPTED
            pool.submit(_work, parent, job, updates, stop)
        remaining = len(jobs)
        while remaining:
            kind, payload = updates.get()
            if kind == "delta":
                yield payload
                continue
            call, label, output, child = payload
            parent.last_turn.workers[call.local_id] = child.last_turn.outcome
            _merge(parent, child)
            answer(call, output)
            remaining -= 1
            yield Delta(
                kind="tool_result",
                text=f"[{label}] {_head(output)}",
                call_id=call.local_id,
            )
    finally:
        stop.set()
        for job in jobs:
            key = job[0].local_id
            if parent.last_turn.workers.get(key) == Outcome.INTERRUPTED:
                parent.last_turn.workers[key] = Outcome.CANCELLED
        pool.shutdown(wait=False, cancel_futures=True)


def _parse(call: ToolCall) -> tuple[str, str, str | None, str]:
    """``(error, task, item, label)``: an error message, or the task to run."""
    try:
        args, _ = repair.parse_arguments(call.arguments)
    except ValueError as exc:
        return (
            f"Error: arguments were not valid JSON ({exc}).\n{DELEGATE.usage()}",
            "",
            None,
            "delegate",
        )
    raw_item = args.get("item")
    item = raw_item.strip() if isinstance(raw_item, str) and raw_item.strip() else None
    raw_task = args.get("task")
    task = raw_task.strip() if isinstance(raw_task, str) else ""
    label = _clip_label(item or task or "delegate")
    if not task:
        return (
            f"Error: delegate needs a task to hand over.\n{DELEGATE.usage()}",
            "",
            item,
            label,
        )
    return "", task, item, label


def _work(
    parent: ChatSession,
    job: tuple[ToolCall, str, str | None, str],
    updates: queue.Queue[tuple[str, Any]],
    stop: threading.Event,
) -> None:
    """Run one sub-agent to the end, posting its progress to ``updates``."""
    from .chat import Delta

    call, task, item, label = job
    child = spawn(parent)
    try:
        with reddit.cancel_on(stop), closing(child.stream(task)) as stream:
            for delta in stream:
                if stop.is_set():
                    return
                # The sub-agent's own tally is merged into the parent's instead.
                if delta.kind in ("tool_call", "tool_result") or (
                    delta.kind == "notice" and not delta.text.startswith("harness:")
                ):
                    updates.put(
                        (
                            "delta",
                            Delta(
                                delta.kind,
                                f"[{label}] {delta.text}",
                                call_id=delta.call_id,
                                parent_call_id=call.local_id,
                            ),
                        )
                    )
    # ruff: ignore[blind-except] - a sub-agent must always report back
    except Exception as exc:
        output = f"Error: the sub-agent failed: {type(exc).__name__}: {exc}"
        if child.last_draft:
            output += f"\nPartial draft (unverified): {child.last_draft[:REPORT_CHARS]}"
        updates.put(("done", (call, label, output, child)))
        return
    updates.put(("done", (call, label, _report(child, item), child)))


def spawn(parent: ChatSession) -> ChatSession:
    """A fresh session for one sub-agent: same model and tools, empty history."""
    tools = (
        parent.tools.child(exclude=(ledger.RECORD,))
        if parent.tools is not None
        else None
    )
    return replace(
        parent,
        system=SUBAGENT_PROMPT,
        messages=[],
        tools=tools,
        depth=None,
        soft_budget=DELEGATE_SOFT_BUDGET,
        tool_budget=parent.delegate_budget,
        max_delegates=0,
        delegates_used=0,
        last_usage=None,
        last_events=Counter(),
    )


def _report(child: ChatSession, item: str | None) -> str:
    from .chat import Outcome

    last = child.messages[-1] if child.messages else None
    answer = last.content if last is not None and last.role == "assistant" else ""
    status, body = _split_status(answer)
    if child.last_turn.outcome != Outcome.COMPLETE:
        status = "in_progress"
        body = f"Incomplete report ({child.last_turn.outcome}). {body}".strip()
    if len(body) > REPORT_CHARS:
        body = body[: REPORT_CHARS - 1].rstrip() + "…"
    calls = sum(message.role == "tool" for message in child.messages)
    return ledger.report(item, status, calls, body or "(The sub-agent gave no report.)")


def _split_status(answer: str) -> tuple[str, str]:
    """The status a report ends with, and the report without that line."""
    for match in reversed(list(_STATUS_LINE.finditer(answer))):
        try:
            status = ledger.normalize_status(match.group("status"))
        except ValueError:
            continue
        body = answer[: match.start()] + answer[match.end() :]
        return status, body.strip()
    return "in_progress", answer.strip()


def _merge(parent: ChatSession, child: ChatSession) -> None:
    """Count the sub-agent's tokens and interventions as the parent's own."""
    if child.last_usage is not None:
        parent.last_usage = (
            child.last_usage
            if parent.last_usage is None
            else parent.last_usage + child.last_usage
        )
    parent.last_events.update(child.last_events)
    parent.last_events["delegated"] += 1


def _clip_label(name: str) -> str:
    return name if len(name) <= 40 else f"{name[:39]}…"


def _head(output: str) -> str:
    return output.split("\n", 1)[0]
