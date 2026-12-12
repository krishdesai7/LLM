from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from conftest import calls_of, text_chunk, tool_call_chunks

from llm import depth, repl
from llm.chat import Message, ToolCall
from llm.tools import Tool, ToolBox, web_toolbox


class _ScriptedPrompt:
    """Stands in for the prompt_toolkit session: replays canned input."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = iter(lines)

    def prompt(self, _message: object) -> str:
        try:
            return next(self._lines)
        except StopIteration:
            raise EOFError from None


@pytest.fixture
def drive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_registry: Any,
) -> Any:
    """Run the REPL over scripted input and return everything it printed."""

    def _drive(lines: list[str], session: Any) -> str:
        monkeypatch.setattr(repl, "_prompt_session", lambda: _ScriptedPrompt(lines))
        repl.run(fake_registry, session)
        return capsys.readouterr().out

    return _drive


def test_a_turn_streams_the_reply(drive: Any, make_session: Any) -> None:
    assert "Hello, world" in drive(["hi"], make_session())


def test_reasoning_is_shown_by_default(drive: Any, make_session: Any) -> None:
    assert "hmm" in drive(["hi"], make_session())


def test_blank_lines_are_ignored(drive: Any, make_session: Any) -> None:
    session = make_session()
    drive(["", "   ", "hi"], session)
    assert len([m for m in session.messages if m.role == "user"]) == 1


def test_system_command_sets_the_prompt(drive: Any, make_session: Any) -> None:
    session = make_session()
    drive(["/system be terse", "hi"], session)
    assert session.system == "be terse"
    assert session.payload()[0]["role"] == "system"


def test_clear_command_drops_history(drive: Any, make_session: Any) -> None:
    session = make_session()
    drive(["hi", "/clear"], session)
    assert session.messages == []


def test_temp_command_sets_a_param(drive: Any, make_session: Any) -> None:
    session = make_session()
    drive(["/temp 0.3"], session)
    assert session.params["temperature"] == pytest.approx(0.3)


def test_bad_temp_is_reported_not_raised(drive: Any, make_session: Any) -> None:
    session = make_session()
    out = drive(["/temp hot"], session)
    assert "usage: /temp" in out
    assert "temperature" not in session.params


def test_unknown_command_is_reported(drive: Any, make_session: Any) -> None:
    assert "unknown command" in drive(["/nope"], make_session())


def test_exit_command_stops_the_loop(drive: Any, make_session: Any) -> None:
    session = make_session()
    drive(["/exit", "hi"], session)
    assert session.messages == []


def test_save_writes_a_transcript(
    drive: Any, make_session: Any, tmp_path: Path
) -> None:
    target = tmp_path / "out.md"
    session = make_session()
    drive(["hi", f"/save {target}"], session)
    assert "Hello, world" in target.read_text(encoding="utf-8")


def test_api_errors_do_not_kill_the_session(
    drive: Any, make_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openai import APIError

    session = make_session()
    request = httpx.Request("POST", "https://fake.test/v1/chat/completions")

    def boom(**_kwargs: Any) -> Any:
        raise APIError("upstream exploded", request=cast("Any", request), body=None)

    monkeypatch.setattr(session.client.completions, "create", boom)
    out = drive(["hi", "/clear"], session)
    assert "upstream exploded" in out
    assert "history cleared" in out


def test_history_file_honours_xdg_state_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert repl.history_file() == tmp_path / "llm" / "history"


def test_history_file_defaults_to_local_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert repl.history_file() == Path.home() / ".local" / "state" / "llm" / "history"


def test_depth_sets_the_limits(drive: Any, make_session: Any) -> None:
    session = make_session()
    out = drive(["/depth research"], session)
    assert (session.depth, session.tool_budget) == ("research", 100)
    assert "aims for 50 tool calls, at most 100" in out


def test_depth_alone_shows_the_current_one(drive: Any, make_session: Any) -> None:
    out = drive(["/depth"], make_session())
    assert "normal depth" in out
    assert "aims for 15" in out


def test_an_unknown_depth_is_a_warning(drive: Any, make_session: Any) -> None:
    session = make_session()
    out = drive(["/depth deep"], session)
    assert "quick, normal or research" in out
    assert session.depth == "normal"


def test_help_lists_depth(drive: Any, make_session: Any) -> None:
    assert "/depth" in drive(["/help"], make_session())


def test_depth_with_web_off_says_when_it_applies(drive: Any, make_session: Any) -> None:
    assert "applies when web is on" in drive(["/depth quick"], make_session())


def test_depth_with_web_on_says_nothing_extra(drive: Any, make_session: Any) -> None:
    out = drive(["/depth quick"], make_session(tools=web_toolbox()))
    assert "applies when web is on" not in out


def test_commands_catch_llm_and_os_errors_without_killing_repl(
    drive: Any, make_session: Any, tmp_path: Path
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a dir", encoding="utf-8")
    session = make_session()
    out = drive(
        ["/model nonexistent", f"/save {blocker / 'out.md'}", "hi"],
        session,
    )
    assert "nonexistent" in out
    assert "Hello, world" in out


def test_system_history_and_banner_disable_markup_and_show_tool_calls(
    drive: Any, make_session: Any
) -> None:
    ping = Tool(
        name="ping",
        description="ping",
        parameters={"type": "object", "properties": {"tag": {"type": "string"}}},
        run=lambda tag: f"result {tag}",
    )
    session = make_session(
        rounds=[
            tool_call_chunks("ping", '{"tag": "[Via Carota]"}'),
            [text_chunk("Seen [1] and [/unknown]")],
        ],
        tools=ToolBox([ping]),
        system="Cite [1] always.",
    )
    session.messages.append(
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall("c0", "fetch_url", '{"url": "https://a.com/[2]"}')],
        )
    )
    out = drive(["hi", "/system", "/history"], session)
    assert "Cite [1] always." in out
    assert "[Via Carota]" in out
    assert "Seen [1] and [/unknown]" in out
    assert "https://a.com/[2]" in out


def test_temp_shows_resets_and_rejects_non_finite(
    drive: Any, make_session: Any
) -> None:
    session = make_session()
    out = drive(
        ["/temp", "/temp 0.4", "/temp", "/temp nan", "/temp inf", "/temp off", "/temp"],
        session,
    )
    assert "temperature: (default)" in out
    assert "temperature: 0.4" in out
    assert "must be a finite number" in out
    assert "temperature" not in session.params


def test_web_toggle_preserves_toolbox_and_clear_resets_it(
    drive: Any, make_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm import web

    monkeypatch.setattr(web, "read", lambda _url: "cached text")
    box = web_toolbox()
    assert box._pages is not None
    assert box._pages.text("https://cached.example/") == "cached text"
    box._memory.blocks["cached.example"] = {"route": (1, 10.0)}
    session = make_session(tools=box)

    drive(["hi", "/web", "hi", "/web", "hi"], session)
    sent = calls_of(session)
    assert "tools" in sent[0]
    assert "tools" not in sent[1]
    assert "tools" in sent[2]
    assert session.tools is box
    assert box._pages.has("https://cached.example/")
    assert box._memory.blocks == {"cached.example": {"route": (1, 10.0)}}

    drive(["/web", "/clear", "/web"], session)
    assert session.tools is box
    assert box._memory.blocks == {}
    assert box._memory.seen == {}


def test_banner_shows_active_depth_when_web_is_on(
    drive: Any, make_session: Any
) -> None:
    session = make_session(tools=web_toolbox())
    depth.apply(session, "research")
    out = drive([], session)
    assert "web access on (research depth)" in out
