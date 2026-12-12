"""The research eval: fixed tasks, a recorded web, and the numbers per run."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from conftest import REF, FakeChunk, FakeClient, FakeUsage, text_chunk, tool_call_chunks
from typer.testing import CliRunner

from llm import evals, web
from llm.cli import app
from llm.evals import Check, Task
from llm.evals.cassette import Cassette

if TYPE_CHECKING:
    from pathlib import Path


# -- the suite ------------------------------------------------------------------


def test_the_built_in_suite_loads() -> None:
    tasks = evals.load_suite()
    ids = [task.id for task in tasks]
    assert len(ids) >= 6
    assert len(set(ids)) == len(ids)
    assert all(task.prompt for task in tasks)


def test_every_pattern_in_the_suite_compiles() -> None:
    for task in evals.load_suite():
        for check in (*task.expect, *task.forbid):
            for pattern in check.patterns:
                re.compile(pattern)


def test_a_suite_can_come_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "mine.toml"
    path.write_text(
        '[[task]]\nid = "t"\nprompt = "p"\n[[task.expect]]\nname = "n"\nany = ["x"]\n',
        encoding="utf-8",
    )
    (task,) = evals.load_suite(path)
    assert task.expect == [Check("n", ["x"])]


def test_a_bad_suite_says_what_is_wrong(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[[task]]\nid = "t"\n', encoding="utf-8")
    with pytest.raises(evals.SuiteError, match="prompt"):
        evals.load_suite(path)


@pytest.mark.parametrize("bad_id", ["../escape", "sub/task", "..", "."])
def test_unsafe_task_ids_are_rejected(tmp_path: Path, bad_id: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(f'[[task]]\nid = "{bad_id}"\nprompt = "p"\n', encoding="utf-8")
    with pytest.raises(evals.SuiteError, match="invalid task id"):
        evals.load_suite(path)
    with pytest.raises(evals.SuiteError, match="invalid task id"):
        evals.run_task(
            Task(id=bad_id, prompt="p"), REF, _scripted(), cassettes=tmp_path
        )


# -- scoring --------------------------------------------------------------------

TASK = Task(
    id="t",
    prompt="p",
    expect=[Check("teapot", [r"\b418\b"]), Check("tea rfc", [r"RFC\s*7168"])],
    forbid=[Check("wrong code", [r"\b419\b"])],
)


def test_coverage_counts_the_checks_an_answer_meets() -> None:
    score = evals.score(TASK, "It's 418, I'm a teapot.")
    assert score.met == ["teapot"]
    assert score.missed == ["tea rfc"]
    assert score.coverage == pytest.approx(0.5)


def test_patterns_ignore_case() -> None:
    assert evals.score(TASK, "see rfc 7168").met == ["tea rfc"]


def test_forbidden_claims_are_flagged() -> None:
    assert evals.score(TASK, "It's 419.").wrong == ["wrong code"]


def test_a_task_without_checks_has_no_coverage() -> None:
    assert evals.score(Task(id="t", prompt="p"), "anything").coverage is None


# -- the recorded web -------------------------------------------------------------


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Fake network behind the cassette: records what reached it."""
    seen: dict[str, list[str]] = {"read": [], "search": []}

    def read(url: str) -> str:
        seen["read"].append(url)
        if "blocked" in url:
            raise web.FetchError("blocked", url, status=403, detail="a bot check")
        return f"page at {url}"

    def search(query: str, *, count: int = 5) -> list[web.Result]:
        seen["search"].append(query)
        return [web.Result("A title", "https://a.com", "snippet")][:count]

    monkeypatch.setattr(web, "live_read", read)
    monkeypatch.setattr(web, "live_search", search)
    return seen


def test_a_recording_is_replayed_without_the_network(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    path = tmp_path / "t.json"
    with Cassette(path, mode="record"):
        web.read("https://a.com/menu")
        web.search("via carota", count=3)
    with Cassette(path, mode="offline"):
        assert web.read("https://a.com/menu") == "page at https://a.com/menu"
        assert web.search("Via  Carota", count=3)[0].title == "A title"
    assert live["read"] == ["https://a.com/menu"]
    assert live["search"] == ["via carota"]


def test_errors_are_replayed_as_the_same_error(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    path = tmp_path / "t.json"
    with Cassette(path, mode="record"), pytest.raises(web.FetchError):
        web.read("https://blocked.com/")
    with Cassette(path, mode="offline"), pytest.raises(web.FetchError) as info:
        web.read("https://blocked.com/")
    assert info.value.kind == "blocked"
    assert info.value.status == 403
    assert len(live["read"]) == 1


def test_offline_runs_refuse_what_was_not_recorded(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    with (
        Cassette(tmp_path / "t.json", mode="offline"),
        pytest.raises(web.FetchError) as info,
    ):
        web.read("https://new.com/")
    assert "not in the recording" in str(info.value)
    assert live["read"] == []


def test_the_default_mode_records_what_is_new(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    path = tmp_path / "t.json"
    with Cassette(path, mode="record"):
        web.read("https://a.com/")
    with Cassette(path):
        web.read("https://a.com/")
        web.read("https://b.com/")
    assert live["read"] == ["https://a.com/", "https://b.com/"]
    recorded = json.loads(path.read_text(encoding="utf-8"))
    assert set(recorded["read"]) == {"https://a.com", "https://b.com"}


def test_the_network_is_back_after_the_recording(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    with Cassette(tmp_path / "t.json", mode="offline"):
        pass
    web.read("https://a.com/")
    assert live["read"] == ["https://a.com/"]


# -- running a task ---------------------------------------------------------------


def _scripted(*rounds: list[Any]) -> Any:
    """A fake client, typed loosely so it can stand in for the SDK's."""
    return FakeClient(list(rounds))


def test_a_run_reports_answer_score_and_activity(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    client = _scripted(
        tool_call_chunks(
            "fetch_url", '{"url": "https://www.rfc-editor.org/rfc/rfc2324"}'
        ),
        [
            text_chunk("418 I'm a teapot; tea came in RFC 7168."),
            FakeChunk(usage=FakeUsage(9, 4)),
        ],
    )
    run = evals.run_task(
        TASK,
        REF,
        client,
        cassettes=tmp_path,
        mode="record",
    )
    assert run.answer.startswith("418")
    assert run.score.coverage == pytest.approx(1.0)
    assert run.calls == 1
    assert run.failed == 0
    assert run.tokens == 13
    assert run.answered
    assert live["read"] == ["https://www.rfc-editor.org/rfc/rfc2324"]
    assert (tmp_path / "t.json").exists()


@pytest.mark.usefixtures("live")
def test_a_run_counts_failures_and_notes(tmp_path: Path) -> None:
    client = _scripted(
        tool_call_chunks("fetch_url", '{"url": "https://blocked.com/"}'),
        tool_call_chunks("record", '{"item": "Lilia", "status": "dead_end"}'),
        [text_chunk("Could not check Lilia.")],
    )
    run = evals.run_task(
        Task(id="r", prompt="p"),
        REF,
        client,
        cassettes=tmp_path,
        mode="record",
    )
    assert run.calls == 2
    assert run.failed == 1
    assert run.items == 1
    assert run.finished_items == 1


@pytest.mark.usefixtures("live")
def test_a_run_that_ends_without_an_answer_says_so(tmp_path: Path) -> None:
    client = _scripted(tool_call_chunks("web_search", '{"query": "x"}'))
    run = evals.run_task(
        Task(id="x", prompt="p"),
        REF,
        client,
        cassettes=tmp_path,
        mode="record",
        budget=1,
    )
    assert not run.answered


@pytest.mark.usefixtures("live")
def test_a_model_error_is_recorded_not_raised(tmp_path: Path) -> None:
    def create(**_kwargs: Any) -> Any:
        raise RuntimeError("quota exceeded")

    broken: Any = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    run = evals.run_task(TASK, REF, broken, cassettes=tmp_path)
    assert "quota exceeded" in run.error
    assert not run.answered


# -- the command ------------------------------------------------------------------


@pytest.mark.usefixtures("live")
def test_the_command_runs_each_model_on_each_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    seen: list[tuple[str, str]] = []

    def fake_run(task: Task, ref: Any, _client: Any, **_kwargs: Any) -> evals.Run:
        seen.append((ref.spec, task.id))
        return evals.Run(
            task=task.id, model=ref.spec, answer="418", score=evals.score(task, "418")
        )

    monkeypatch.setattr(evals, "run_task", fake_run)
    monkeypatch.setattr(
        "llm.registry.Registry.open", lambda _self, spec, **_kw: (_ref(spec), None)
    )
    result = CliRunner().invoke(
        app, ["eval", "-m", "fake/a", "-m", "fake/b", "--task", "teapot"]
    )
    assert result.exit_code == 0, result.output
    assert seen == [("fake/a", "teapot"), ("fake/b", "teapot")]
    saved = list((tmp_path / "llm" / "evals" / "runs").glob("*.json"))
    assert len(saved) == 1
    assert {r["model"] for r in json.loads(saved[0].read_text())["runs"]} == {
        "fake/a",
        "fake/b",
    }


def _ref(spec: str) -> Any:
    from llm.registry import ModelRef

    return ModelRef(REF.provider, spec.split("/", 1)[1])


@pytest.mark.usefixtures("live")
def test_a_fresh_recording_replaces_the_old_one(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    with Cassette(path, mode="record"):
        web.read("https://a.com/")
    with Cassette(path, mode="record"):
        pass
    assert json.loads(path.read_text(encoding="utf-8"))["read"] == {}


def _system_prompt(client: Any) -> str:
    return client.completions.calls[0]["messages"][0]["content"]


@pytest.mark.usefixtures("live")
def test_a_run_uses_the_depth_it_is_given(tmp_path: Path) -> None:
    client = _scripted([text_chunk("418")])
    run = evals.run_task(
        TASK, REF, client, cassettes=tmp_path, mode="record", depth="quick"
    )
    assert run.depth == "quick"
    assert "within 6 tool calls (at most 12" in _system_prompt(client)
    assert run.as_dict()["depth"] == "quick"


@pytest.mark.usefixtures("live")
def test_runs_default_to_normal(tmp_path: Path) -> None:
    client = _scripted([text_chunk("418")])
    run = evals.run_task(TASK, REF, client, cassettes=tmp_path, mode="record")
    assert run.depth == "normal"
    assert "within 15 tool calls (at most 30" in _system_prompt(client)


@pytest.mark.parametrize(("budget", "soft"), [(9, 4), (1, 1)])
@pytest.mark.usefixtures("live")
def test_an_explicit_budget_sets_the_hard_limit_and_half_as_soft(
    tmp_path: Path, budget: int, soft: int
) -> None:
    client = _scripted([text_chunk("418")])
    evals.run_task(TASK, REF, client, cassettes=tmp_path, mode="record", budget=budget)
    assert f"within {soft} tool calls (at most {budget}" in _system_prompt(client)


@pytest.mark.usefixtures("live")
def test_a_run_records_the_limits_it_actually_had(tmp_path: Path) -> None:
    client = _scripted([text_chunk("418")])
    run = evals.run_task(
        TASK, REF, client, cassettes=tmp_path, mode="record", budget=20
    )
    assert (run.depth, run.soft_limit, run.hard_limit) == ("normal", 10, 20)
    assert run.as_dict()["hard_limit"] == 20


def test_the_command_passes_the_depth_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    depths: list[str] = []

    def fake_run(task: Task, ref: Any, _client: Any, **kwargs: Any) -> evals.Run:
        depths.append(kwargs["depth"])
        return evals.Run(task=task.id, model=ref.spec, depth=kwargs["depth"])

    monkeypatch.setattr(evals, "run_task", fake_run)
    monkeypatch.setattr(
        "llm.registry.Registry.open", lambda _self, spec, **_kw: (_ref(spec), None)
    )
    result = CliRunner().invoke(
        app, ["eval", "-m", "fake/a", "--task", "teapot", "--depth", "research"]
    )
    assert result.exit_code == 0, result.output
    assert depths == ["research"]
    saved = next((tmp_path / "llm" / "evals" / "runs").glob("*.json"))
    assert json.loads(saved.read_text())["runs"][0]["depth"] == "research"


def test_duplicate_task_ids_and_non_list_tasks_raise_suite_error(
    tmp_path: Path,
) -> None:
    dup = tmp_path / "dup.toml"
    dup.write_text(
        '[[task]]\nid = "a"\nprompt = "p1"\n[[task]]\nid = "a"\nprompt = "p2"\n',
        encoding="utf-8",
    )
    with pytest.raises(evals.SuiteError, match="duplicate task id"):
        evals.load_suite(dup)

    bad_type = tmp_path / "bad_type.toml"
    bad_type.write_text('task = "not a list"\n', encoding="utf-8")
    with pytest.raises(evals.SuiteError, match="must be a list"):
        evals.load_suite(bad_type)


def test_score_does_not_drop_missed_checks_sharing_a_name() -> None:
    task = Task(
        id="t",
        prompt="p",
        expect=[Check("dup", ["alpha"]), Check("dup", ["beta"])],
    )
    sc = evals.score(task, "alpha only")
    assert sc.met == ["dup"]
    assert sc.missed == ["dup"]
    assert sc.coverage == pytest.approx(0.5)


@pytest.mark.usefixtures("live")
def test_zero_explicit_budget_overrides_depth_default(tmp_path: Path) -> None:
    client = _scripted([text_chunk("418")])
    run = evals.run_task(TASK, REF, client, cassettes=tmp_path, mode="record", budget=0)
    assert (run.soft_limit, run.hard_limit) == (0, 0)


def test_corrupt_cassette_raises_suite_error_and_urls_normalize(
    tmp_path: Path, live: dict[str, list[str]]
) -> None:
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with (
        pytest.raises(evals.SuiteError, match="could not read cassette"),
        Cassette(corrupt),
    ):
        pass

    norm = tmp_path / "norm.json"
    with Cassette(norm, mode="record"):
        web.read("HTTPS://Example.COM:443/Menu/#top")
    with Cassette(norm, mode="offline"):
        assert (
            web.read("https://example.com/Menu/")
            == "page at HTTPS://Example.COM:443/Menu/#top"
        )
    assert len(live["read"]) == 1


def test_report_shows_errors_and_subagent_totals() -> None:
    from rich.console import Console

    runs = [
        evals.Run(
            task="t1",
            model="fake/a",
            answered=True,
            calls=3,
            events={"delegated": 2},
        ),
        evals.Run(
            task="t2",
            model="fake/a",
            answered=False,
            calls=1,
            events={"delegated": 1},
            error="RuntimeError: rate limited",
        ),
    ]
    detail, totals = evals.report(runs)
    console = Console(width=200, record=True)
    console.print(detail)
    console.print(totals)
    rendered = console.export_text()
    assert "RuntimeError: rate limited" in rendered
    assert "agents" in [col.header for col in totals.columns]
    # Sum of delegated agents for fake/a = 2 + 1 = 3.
    agents_col = next(c for c in totals.columns if c.header == "agents")
    assert list(agents_col._cells) == ["3"]


def test_eval_cli_rejects_non_positive_budget() -> None:
    result = CliRunner().invoke(app, ["eval", "-m", "fake/a", "--budget", "0"])
    assert result.exit_code == 2


def test_research_suite_checks_re_flags_and_package_licenses_accurately() -> None:
    tasks = {task.id: task for task in evals.load_suite()}

    re_task = tasks["re-flags"]
    incomplete_re = evals.score(re_task, "Use re.VERBOSE and re.DOTALL.")
    assert "VERBOSE short name" in incomplete_re.missed
    assert "VERBOSE inline letter" in incomplete_re.missed
    assert "DOTALL short name" in incomplete_re.missed
    assert "DOTALL inline letter" in incomplete_re.missed
    full_re = evals.score(
        re_task,
        "VERBOSE (re.X, inline (?x)) and DOTALL (re.S, inline (?s)).",
    )
    assert full_re.coverage == pytest.approx(1.0)

    pkg_task = tasks["package-licenses"]
    missing_non_mit = evals.score(
        pkg_task,
        "httpx: BSD\nprompt-toolkit: BSD\nrich: MIT\ntyper: MIT\nquestionary: MIT",
    )
    assert missing_non_mit.missed == ["names the non-MIT packages"]

    multiline_with_wrong_bleed = evals.score(
        pkg_task,
        "### httpx\nBSD-3-Clause\n"
        "### prompt-toolkit\nBSD-3-Clause\n"
        "### rich\nMIT\n"
        "### typer\nApache-2.0\n"
        "### questionary\nMIT\n"
        "Not under MIT: httpx, prompt-toolkit.",
    )
    assert "typer is MIT" in multiline_with_wrong_bleed.missed
    assert "httpx is BSD" in multiline_with_wrong_bleed.met
    assert "names the non-MIT packages" in multiline_with_wrong_bleed.met


@pytest.mark.parametrize(
    ("reason", "content", "expected"),
    [
        (None, "418 RFC 7168", "eof"),
        ("length", "418 RFC 7168", "length"),
        ("content_filter", "blocked", "filtered"),
        ("stop", "", "empty"),
        ("stop", "418 RFC 7168", "complete"),
    ],
)
def test_sdk_finish_controls_grading(
    tmp_path: Path, reason: str | None, content: str, expected: str
) -> None:
    from openai.types.chat import ChatCompletionChunk

    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "test",
            "created": 1,
            "model": "test",
            "object": "chat.completion.chunk",
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": reason}
            ],
        }
    )
    run = evals.run_task(
        TASK, REF, _scripted([chunk]), cassettes=tmp_path, mode="offline"
    )
    complete = expected == "complete"
    assert run.answered is complete
    assert run.score.coverage == (1 if complete else 0)
    assert run.outcome == expected
    assert run.draft == ("" if complete else content)


def test_partial_stream_error_cannot_be_graded(tmp_path: Path) -> None:
    class Broken:
        def __iter__(self) -> Any:
            yield text_chunk("418 RFC 7168")
            raise RuntimeError("lost stream")

        def close(self) -> None:
            pass

    client = _scripted()
    client.chat.completions.create = lambda **_: Broken()
    run = evals.run_task(TASK, REF, client, cassettes=tmp_path, mode="offline")
    assert not run.answered
    assert not run.answer
    assert run.score.coverage == 0
    assert run.draft == "418 RFC 7168"
    assert run.outcome == "failed"
    assert "lost stream" in run.error


def test_clipped_batch_cannot_run(tmp_path: Path) -> None:
    from conftest import FakeChoice, FakeDelta

    chunks = [
        text_chunk("draft"),
        *tool_call_chunks("record", '{"item":"x"}'),
        FakeChunk([FakeChoice(FakeDelta(), "length")]),
    ]
    run = evals.run_task(
        TASK, REF, _scripted(chunks), cassettes=tmp_path, mode="offline"
    )
    assert run.calls == run.items == 0
    assert run.draft == "draft"
    assert run.outcome == "length"
