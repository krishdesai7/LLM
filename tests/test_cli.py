"""``llm chat`` and ``llm ask`` options."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from conftest import FakeClient, text_chunk, tool_call_chunks
from typer.testing import CliRunner

from llm import cli, web
from llm.cli import app
from llm.registry import ModelRef
from llm.tools import Tool, ToolBox

if TYPE_CHECKING:
    from pathlib import Path

    from llm.chat import ChatSession


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch, fake_registry: Any) -> list[ChatSession]:
    """Sessions ``llm ask`` builds, without running them."""
    sessions: list[ChatSession] = []
    monkeypatch.setenv("FAKE_API_KEY", "test")
    monkeypatch.setattr(cli.Registry, "load", classmethod(lambda _cls: fake_registry))
    monkeypatch.setattr(cli, "_echo_stream", lambda s, _p: sessions.append(s))
    return sessions


def test_ask_takes_a_depth(asked: list[ChatSession]) -> None:
    result = CliRunner().invoke(
        app, ["ask", "--web", "--depth", "quick", "-m", "fake/fake-1", "hi"]
    )
    assert result.exit_code == 0, result.output
    [session] = asked
    assert (session.depth, session.tool_budget) == ("quick", 12)


def test_ask_defaults_to_normal(asked: list[ChatSession]) -> None:
    result = CliRunner().invoke(app, ["ask", "--web", "-m", "fake/fake-1", "hi"])
    assert result.exit_code == 0, result.output
    assert asked[0].depth == "normal"


def test_an_unknown_depth_is_refused(asked: list[ChatSession]) -> None:
    result = CliRunner().invoke(
        app, ["ask", "--depth", "deep", "-m", "fake/fake-1", "hi"]
    )
    assert result.exit_code == 2  # a usage error
    flat = "".join(result.output.replace("│", "").split())  # Rich wraps it in a box
    assert "quick,normalorresearch" in flat
    assert asked == []


@pytest.mark.parametrize(
    "argv",
    [
        ["chat"],
        ["ask", "hello"],
        ["models"],
        ["providers"],
        ["resolve", "fake/fake-1"],
        ["eval", "-m", "fake/fake-1"],
        ["gui", "--no-open"],
    ],
)
def test_bad_config_dies_cleanly_on_stderr_across_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> None:
    monkeypatch.setenv("LLM_CONFIG", str(tmp_path / "missing.toml"))
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "config file not found" in result.stderr
    assert "Traceback" not in result.output


def test_ask_markdown_sends_tool_calls_and_notices_to_stderr(
    monkeypatch: pytest.MonkeyPatch, fake_registry: Any
) -> None:
    monkeypatch.setenv("FAKE_API_KEY", "test")
    monkeypatch.setattr(cli.Registry, "load", classmethod(lambda _cls: fake_registry))
    client = FakeClient(
        [
            tool_call_chunks("ping", json.dumps({"tag": "[1]"})),
            [text_chunk("# Title\n\nAnswer from tool.")],
        ]
    )
    monkeypatch.setattr(
        cli.Registry,
        "open",
        lambda _self, _spec, **_kw: (
            ModelRef(fake_registry.providers["fake"], "fake-1"),
            client,
        ),
    )
    ping_tool = Tool(
        name="ping",
        description="ping",
        parameters={"type": "object", "properties": {"tag": {"type": "string"}}},
        run=lambda tag: f"pong {tag}",
    )
    monkeypatch.setattr(cli.tools, "web_toolbox", lambda: ToolBox([ping_tool]))
    result = CliRunner().invoke(
        app, ["ask", "--web", "--markdown", "-m", "fake/fake-1", "hi"]
    )
    assert result.exit_code == 0, result.output
    assert "tool ping" in result.stderr
    assert "Answer from tool." in result.stdout
    assert "tool ping" not in result.stdout


def test_cli_validates_temperature_port_chars_and_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        CliRunner()
        .invoke(app, ["ask", "-t", "nan", "-m", "fake/fake-1", "hi"])
        .exit_code
        == 2
    )
    assert CliRunner().invoke(app, ["gui", "--port", "0"]).exit_code == 2
    assert CliRunner().invoke(app, ["gui", "--port", "65536"]).exit_code == 2
    assert (
        CliRunner()
        .invoke(app, ["fetch", "https://example.com", "--chars", "0"])
        .exit_code
        == 2
    )
    assert (
        CliRunner()
        .invoke(app, ["fetch", "https://example.com", "--chars", "-5"])
        .exit_code
        == 2
    )
    assert (
        CliRunner()
        .invoke(app, ["fetch", "https://example.com", "--offset", "-1"])
        .exit_code
        == 2
    )

    monkeypatch.setattr(web, "read", lambda _url: "0123456789abcdef")
    ok = CliRunner().invoke(app, ["fetch", "https://example.com", "--chars", "5"])
    assert ok.exit_code == 0, ok.output
    assert ok.stdout.splitlines()[0] == "01234"

    empty_find = CliRunner().invoke(app, ["fetch", "https://example.com", "--find", ""])
    assert empty_find.exit_code == 1
    assert empty_find.stdout == ""
    assert "words to look for" in empty_find.stderr
