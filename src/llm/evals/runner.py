"""Loading a suite, running its tasks, scoring and reporting the runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal
from uuid import uuid4

from rich.table import Table

from .. import depth as depths
from ..chat import ChatSession, Outcome
from ..ledger import Ledger, paired_calls
from ..tools import web_toolbox
from ..trace import Trace, digest
from .cassette import Cassette, Mode, SuiteError

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Sequence

    from openai import OpenAI

    from ..registry import ModelRef


#: The built-in suite.
SUITE: Final[Path] = Path(__file__).with_name("research.toml")

#: Events that mean the harness had to step in for the model.
INTERVENTIONS: Final[tuple[str, ...]] = (
    "recovered",
    "corrected",
    "repaired",
    "refused",
    "stalled",
    "searching",
)


@dataclass(frozen=True, slots=True)
class Check:
    """One thing an answer should (or shouldn't) say: any pattern will do."""

    name: str
    patterns: list[str]

    def matches(self, text: str) -> bool:
        return any(re.search(p, text, re.IGNORECASE) for p in self.patterns)


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    prompt: str
    expect: list[Check] = field(default_factory=list)
    forbid: list[Check] = field(default_factory=list)
    notes: str = ""


@dataclass(frozen=True, slots=True)
class Score:
    met: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float | None:
        """The share of checks met, or None for a task without checks."""
        total = len(self.met) + len(self.missed)
        return len(self.met) / total if total else None


@dataclass(slots=True)
class Run:
    """One model's attempt at one task."""

    task: str
    model: str
    #: The research depth the run used: quick, normal or research
    depth: str = depths.DEFAULT
    #: The tool-call limits the run had; an explicit budget overrides the depth's
    soft_limit: int = 0
    hard_limit: int = 0
    answer: str = ""
    outcome: Outcome = Outcome.INTERRUPTED
    workers: dict[str, Outcome] = field(default_factory=dict)
    draft: str = ""
    score: Score = field(default_factory=Score)
    answered: bool = False
    calls: int = 0
    failed: int = 0
    tokens: int = 0
    seconds: float = 0.0
    events: dict[str, int] = field(default_factory=dict)
    items: int = 0
    finished_items: int = 0
    error: str = ""
    transcript: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)
    fixture: str = ""
    environment: str = ""
    misses: int = 0
    simulated_seconds: float = 0.0
    task_hash: str = ""
    observations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def interventions(self) -> int:
        return sum(self.events.get(key, 0) for key in INTERVENTIONS)

    def as_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["coverage"] = self.score.coverage
        return record


# -- the suite ------------------------------------------------------------------


def load_suite(path: Path | None = None) -> list[Task]:
    """The tasks in ``path``, or in the built-in suite."""
    path = path or SUITE
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"could not read the suite at {path}: {exc}"
        raise SuiteError(msg) from exc
    raw_tasks = data.get("task", [])
    if not isinstance(raw_tasks, list):
        msg = f"`task` in {path} must be a list of [[task]] tables"
        raise SuiteError(msg)
    tasks = [_task(raw, path) for raw in raw_tasks]
    if not tasks:
        msg = f"{path} has no [[task]] entries"
        raise SuiteError(msg)
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            msg = f"duplicate task id {task.id!r} in {path}"
            raise SuiteError(msg)
        seen.add(task.id)
    return tasks


def _validate_task_id(task_id: str, source: Path | None = None) -> str:
    if (
        not task_id
        or task_id in {".", ".."}
        or any(sep in task_id for sep in ("/", "\\", "\0"))
    ):
        where = f" in {source}" if source else ""
        msg = f"invalid task id {task_id!r}{where}"
        raise SuiteError(msg)
    return task_id


def _task(raw: Any, path: Path) -> Task:
    if not isinstance(raw, dict):
        msg = f"every [[task]] in {path} must be a table"
        raise SuiteError(msg)
    raw_id, raw_prompt = raw.get("id"), raw.get("prompt")
    if (
        not isinstance(raw_id, str)
        or not isinstance(raw_prompt, str)
        or not raw_id
        or not raw_prompt.strip()
    ):
        msg = f"every [[task]] in {path} needs a string id and prompt"
        raise SuiteError(msg)
    task_id = _validate_task_id(raw_id, path)
    expect = raw.get("expect", [])
    forbid = raw.get("forbid", [])
    notes = raw.get("notes", "")
    if not isinstance(expect, list) or not isinstance(forbid, list):
        msg = f"`expect` and `forbid` in task {task_id!r} ({path}) must be lists"
        raise SuiteError(msg)
    if not isinstance(notes, str):
        msg = f"`notes` in task {task_id!r} ({path}) must be a string"
        raise SuiteError(msg)
    return Task(
        id=task_id,
        prompt=raw_prompt,
        expect=[_check(c, task_id, path) for c in expect],
        forbid=[_check(c, task_id, path) for c in forbid],
        notes=" ".join(notes.split()),
    )


def _check(raw: Any, task: str, path: Path) -> Check:
    patterns = raw.get("any") if isinstance(raw, dict) else None
    raw_name = raw.get("name") if isinstance(raw, dict) else None
    if (
        not isinstance(patterns, list)
        or not patterns
        or not all(isinstance(p, str) for p in patterns)
        or not isinstance(raw_name, str)
        or not raw_name.strip()
    ):
        msg = f"each check in task {task!r} ({path}) needs a string name and list `any`"
        raise SuiteError(msg)
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            msg = f"bad pattern {pattern!r} in task {task!r}: {exc}"
            raise SuiteError(msg) from exc
    return Check(raw_name, list(patterns))


# -- scoring --------------------------------------------------------------------


def score(task: Task, answer: str) -> Score:
    matched = [(check.name, check.matches(answer)) for check in task.expect]
    met = [name for name, hit in matched if hit]
    missed = [name for name, hit in matched if not hit]
    wrong = [check.name for check in task.forbid if check.matches(answer)]
    return Score(met=met, missed=missed, wrong=wrong)


# -- running --------------------------------------------------------------------


def _limits(
    session: ChatSession, depth: depths.DepthName, budget: int | None, delegates: bool
) -> None:
    depths.apply(session, depth)
    if budget is not None:  # explicit budget sets hard limit, with half as soft
        if budget < 0:
            msg = f"budget must be non-negative, got {budget}"
            raise SuiteError(msg)
        session.tool_budget = budget
        session.soft_budget = min(budget, max(1, budget // 2))
    if not delegates:
        session.max_delegates = 0


def run_task(
    task: Task,
    ref: ModelRef,
    client: OpenAI,
    *,
    cassettes: Path,
    mode: Mode = "auto",
    depth: depths.DepthName = depths.DEFAULT,
    budget: int | None = None,
    delegates: bool = True,
    parallel_reads: bool = False,
    review: Literal["current", "neutral", "hard"] = "current",
    effort: str | None = None,
    max_tokens: int | None = None,
    max_rounds: int | None = None,
) -> Run:
    """Run ``task`` once on ``ref``, with the web recorded under ``cassettes``.

    Never raises for the model's sake: an API error ends the run, and is
    recorded on it.
    """
    session = ChatSession(ref=ref, client=client, tools=web_toolbox())
    trace: list[dict[str, Any]] = []
    session.trace = Trace(trace.append)
    session.review = review
    session.parallel_reads = parallel_reads
    session.max_rounds = max_rounds
    if effort:
        session.params["reasoning_effort"] = effort
    if max_tokens:
        session.params["max_tokens"] = max_tokens
    _limits(session, depth, budget, delegates)
    task_id = _validate_task_id(task.id)
    cassette_path = cassettes / f"{task_id}.json"
    if not cassette_path.resolve().is_relative_to(cassettes.resolve()):
        msg = f"invalid task id {task.id!r}"
        raise SuiteError(msg)
    started = time.monotonic()
    error = ""
    with Cassette(cassette_path, mode=mode) as cassette:
        try:
            for _ in session.stream(task.prompt):
                pass
        # ruff: ignore[blind-except] - one failed run mustn't end the eval
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    events: Counter[str] = session.last_events
    last = session.messages[-1] if session.messages else None
    answered = (
        not error
        and session.last_turn.outcome == Outcome.COMPLETE
        and last is not None
        and last.role == "assistant"
        and not last.tool_calls
        and bool(last.content.strip())
    )
    answer = last.content if answered and last is not None else ""
    notes = Ledger.from_messages(session.messages)
    finished = sum(
        notes.status_of(name) in {"done", "dead_end"} for name in notes.names()
    )
    return Run(
        task=task.id,
        model=ref.spec,
        depth=depth,
        soft_limit=session.soft_budget,
        hard_limit=session.tool_budget,
        answer=answer,
        outcome=session.last_turn.outcome,
        workers=session.last_turn.workers,
        draft=session.last_draft,
        score=score(task, answer)
        if answered
        else Score(missed=[check.name for check in task.expect]),
        answered=answered,
        calls=events["calls"],
        failed=events["failed"],
        tokens=session.last_usage.total if session.last_usage else 0,
        seconds=round(time.monotonic() - started, 1),
        events={
            key: n for key, n in events.items() if n and key not in {"calls", "failed"}
        },
        items=len(notes.names()),
        finished_items=finished,
        error=error,
        transcript=session.transcript(),
        trace=trace,
        fixture=cassette.fingerprint,
        environment=mode,
        misses=cassette.misses,
        simulated_seconds=cassette.simulated_seconds,
        task_hash=digest(asdict(task)),
        observations=[
            {
                "call": call.local_id,
                "name": call.name,
                "arguments": call.arguments,
                "result": session.messages[i].content,
            }
            for i, call in paired_calls(session.messages)
        ],
    )


# -- where things go ---------------------------------------------------------------


def _state() -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / "llm" / "evals"


def cassette_dir(suite: Path) -> Path:
    """Where a suite's recordings live: one file per task."""
    return _state() / "cassettes" / f"{suite.stem}-{_suite_hash(suite)[:12]}"


def results_dir() -> Path:
    return _state() / "runs"


def _suite_hash(suite: Path) -> str:
    return hashlib.sha256(suite.read_bytes()).hexdigest()


def save(runs: Sequence[Run], suite: Path, *, destination: Path | None = None) -> Path:
    """Write ``runs`` (answers and transcripts included) to a new results file."""
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    path = destination or results_dir() / f"{stamp}-{suite.stem}-{uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "suite": str(suite),
        "version": 1,
        "suite_hash": _suite_hash(suite),
        "created": stamp,
        "runs": [r.as_dict() for r in runs],
    }
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


# -- reporting ----------------------------------------------------------------------


def report(runs: Sequence[Run]) -> tuple[Table, Table]:
    """Two tables: every run, then each model's totals."""
    return _detail_table(runs), _totals_table(runs)


def _detail_table(runs: Sequence[Run]) -> Table:
    detail = Table(title="Runs", title_justify="left")
    for column in (
        "model",
        "task",
        "cover",
        "wrong",
        "calls",
        "failed",
        "helped",
        "agents",
        "notes",
        "tokens",
        "secs",
        "error",
    ):
        right = column not in {"model", "task", "error"}
        detail.add_column(column, justify="right" if right else "left")
    for run in runs:
        detail.add_row(
            run.model,
            run.task,
            _coverage(run),
            str(len(run.score.wrong)) if run.score.wrong else "",
            str(run.calls),
            str(run.failed),
            str(run.interventions),
            str(run.events.get("delegated", "")),
            f"{run.finished_items}/{run.items}" if run.items else "",
            f"{run.tokens:,}",
            f"{run.seconds:g}",
            _clip_error(run.error),
        )
    return detail


def _totals_table(runs: Sequence[Run]) -> Table:
    totals = Table(title="By model", title_justify="left")
    for column in (
        "model",
        "pattern hits",
        "if answered",
        "answered",
        "wrong",
        "calls",
        "failed %",
        "helped",
        "agents",
        "tokens",
        "secs",
    ):
        totals.add_column(column, justify="left" if column == "model" else "right")
    for model in dict.fromkeys(run.model for run in runs):
        mine = [run for run in runs if run.model == model]
        scored = [c for run in mine if (c := run.score.coverage) is not None]
        completed = [
            c for run in mine if run.answered and (c := run.score.coverage) is not None
        ]
        calls = sum(run.calls for run in mine)
        totals.add_row(
            model,
            f"{sum(scored) / len(scored):.0%}" if scored else "—",
            f"{sum(completed) / len(completed):.0%}" if completed else "—",
            f"{sum(run.answered for run in mine)}/{len(mine)}",
            str(sum(len(run.score.wrong) for run in mine)),
            str(calls),
            f"{sum(run.failed for run in mine) / calls:.0%}" if calls else "—",
            str(sum(run.interventions for run in mine)),
            str(sum(run.events.get("delegated", 0) for run in mine)),
            f"{sum(run.tokens for run in mine):,}",
            f"{sum(run.seconds for run in mine):g}",
        )
    return totals


def _clip_error(error: str, limit: int = 60) -> str:
    flat = " ".join(error.split())
    return flat if len(flat) <= limit else f"{flat[: limit - 1]}…"


def _coverage(run: Run) -> str:
    if run.error and not run.answered:
        return "error"
    if not run.answered:
        return run.outcome
    coverage = run.score.coverage
    return "—" if coverage is None else f"{coverage:.0%}"
