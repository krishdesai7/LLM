"""A research eval: fixed tasks, a recorded web, and numbers to compare by.

Each task is a research prompt with checks on the final answer: patterns
(regular expressions, any of which will do) for each fact a good answer
states, and optionally patterns for claims that would be wrong. A task can
have no checks at all, for questions whose right answer can't be pinned down
in advance; it is then judged on how the run went.

What a run measures, besides the answer: tool calls made and failed, each way
the harness stepped in (calls recovered from text, arguments repaired,
repeats refused, no-progress warnings), sub-agents started, items in the
model's notes and how many it finished, tokens, and time. Every page and
search goes through a per-task :class:`~llm.evals.cassette.Cassette`, so
models compared on a task see the same web.
"""

from .cassette import Cassette, Mode
from .runner import (
    SUITE,
    Check,
    Run,
    Score,
    SuiteError,
    Task,
    cassette_dir,
    load_suite,
    report,
    results_dir,
    run_task,
    save,
    score,
)

__all__: list[str] = [
    "SUITE",
    "Cassette",
    "Check",
    "Mode",
    "Run",
    "Score",
    "SuiteError",
    "Task",
    "cassette_dir",
    "load_suite",
    "report",
    "results_dir",
    "run_task",
    "save",
    "score",
]
