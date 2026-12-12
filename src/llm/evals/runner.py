"""Loading a suite, running its tasks, scoring and reporting the runs."""

from __future__ import annotations

import json
import os
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from rich.table import Table

from .. import depth as depths
from ..chat import ChatSession
from ..ledger import Ledger
from ..registry import LLMError
from ..tools import web_toolbox
from .cassette import Cassette, Mode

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


class SuiteError(LLMError):
    """A suite file is missing, unreadable, or malformed."""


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
    tasks = [_task(raw, path) for raw in data.get("task", [])]
    if not tasks:
        msg = f"{path} has no [[task]] entries"
        raise SuiteError(msg)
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
    if not isinstance(raw, dict) or not raw.get("id") or not raw.get("prompt"):
        msg = f"every [[task]] in {path} needs an id and a prompt"
        raise SuiteError(msg)
    task_id = _validate_task_id(str(raw["id"]), path)
    return Task(
        id=task_id,
        prompt=" ".join(str(raw["prompt"]).split()),
        expect=[_check(c, raw["id"], path) for c in raw.get("expect", [])],
        forbid=[_check(c, raw["id"], path) for c in raw.get("forbid", [])],
        notes=" ".join(str(raw.get("notes", "")).split()),
    )


def _check(raw: Any, task: str, path: Path) -> Check:
    patterns = raw.get("any") if isinstance(raw, dict) else None
    if not isinstance(patterns, list) or not patterns or not raw.get("name"):
        msg = f"each check in task {task!r} ({path}) needs a name and a list `any`"
        raise SuiteError(msg)
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            msg = f"bad pattern {pattern!r} in task {task!r}: {exc}"
            raise SuiteError(msg) from exc
    return Check(str(raw["name"]), [str(p) for p in patterns])


# -- scoring --------------------------------------------------------------------


def score(task: Task, answer: str) -> Score:
    met = [check.name for check in task.expect if check.matches(answer)]
    missed = [check.name for check in task.expect if check.name not in met]
    wrong = [check.name for check in task.forbid if check.matches(answer)]
    return Score(met=met, missed=missed, wrong=wrong)


# -- running --------------------------------------------------------------------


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
) -> Run:
    """Run ``task`` once on ``ref``, with the web recorded under ``cassettes``.

    Never raises for the model's sake: an API error ends the run, and is
    recorded on it.
    """
    session = ChatSession(ref=ref, client=client, tools=web_toolbox())
    depths.apply(session, depth)
    if budget:  # an explicit budget sets the hard limit, with half as the soft one
        session.tool_budget = budget
        session.soft_budget = max(1, budget // 2)
    if not delegates:
        session.max_delegates = 0
    task_id = _validate_task_id(task.id)
    cassette_path = cassettes / f"{task_id}.json"
    if not cassette_path.resolve().is_relative_to(cassettes.resolve()):
        msg = f"invalid task id {task.id!r}"
        raise SuiteError(msg)
    started = time.monotonic()
    error = ""
    with Cassette(cassette_path, mode=mode):
        try:
            for _ in session.stream(task.prompt):
                pass
        # ruff: ignore[blind-except] - one failed run mustn't end the eval
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    events: Counter[str] = session.last_events
    last = session.messages[-1] if session.messages else None
    answered = (
        not events.get("stopped")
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
        score=score(task, answer),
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
    )


# -- where things go ---------------------------------------------------------------


def _state() -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / "llm" / "evals"


def cassette_dir(suite: Path) -> Path:
    """Where a suite's recordings live: one file per task."""
    return _state() / "cassettes" / suite.stem


def results_dir() -> Path:
    return _state() / "runs"


def save(runs: Sequence[Run], suite: Path) -> Path:
    """Write ``runs`` (answers and transcripts included) to a new results file."""
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir() / f"{stamp}-{suite.stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "suite": str(suite),
        "created": stamp,
        "runs": [r.as_dict() for r in runs],
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


# -- reporting ----------------------------------------------------------------------


def report(runs: Sequence[Run]) -> tuple[Table, Table]:
    """Two tables: every run, then each model's totals."""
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
    ):
        right = column not in {"model", "task"}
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
        )
    totals = Table(title="By model", title_justify="left")
    for column in (
        "model",
        "coverage",
        "answered",
        "wrong",
        "calls",
        "failed %",
        "helped",
        "tokens",
        "secs",
    ):
        totals.add_column(column, justify="left" if column == "model" else "right")
    for model in dict.fromkeys(run.model for run in runs):
        mine = [run for run in runs if run.model == model]
        scored = [c for run in mine if (c := run.score.coverage) is not None]
        calls = sum(run.calls for run in mine)
        totals.add_row(
            model,
            f"{sum(scored) / len(scored):.0%}" if scored else "—",
            f"{sum(run.answered for run in mine)}/{len(mine)}",
            str(sum(len(run.score.wrong) for run in mine)),
            str(calls),
            f"{sum(run.failed for run in mine) / calls:.0%}" if calls else "—",
            str(sum(run.interventions for run in mine)),
            f"{sum(run.tokens for run in mine):,}",
            f"{sum(run.seconds for run in mine):g}",
        )
    return detail, totals


def _coverage(run: Run) -> str:
    if run.error and not run.answered:
        return "error"
    if not run.answered:
        return "no answer"
    coverage = run.score.coverage
    return "—" if coverage is None else f"{coverage:.0%}"
