"""``llm chat`` and ``llm ask`` options."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from llm import cli
from llm.cli import app

if TYPE_CHECKING:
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
