"""``llm chat`` and ``llm ask`` options."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from conftest import FakeClient, text_chunk, tool_call_chunks
from openai import APIConnectionError
from typer.testing import CliRunner

from llm import catalog, cli, reddit, ui, web
from llm.cli import app
from llm.registry import ModelRef, Provider, Registry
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


def test_chat_and_default_command_invoke_repl(
    monkeypatch: pytest.MonkeyPatch, fake_registry: Any
) -> None:
    seen: list[tuple[ChatSession, bool, bool]] = []
    monkeypatch.setenv("FAKE_API_KEY", "test")
    monkeypatch.setattr(cli.Registry, "load", classmethod(lambda _cls: fake_registry))
    monkeypatch.setattr(
        cli.repl,
        "run",
        lambda _reg, sess, *, markdown, show_reasoning: seen.append(
            (sess, markdown, show_reasoning)
        ),
    )

    res = CliRunner().invoke(
        app,
        [
            "chat",
            "-m",
            "fake/fake-1",
            "-s",
            "be brief",
            "-t",
            "0.25",
            "--markdown",
            "--web",
            "--depth",
            "research",
            "--no-reasoning",
        ],
    )
    assert res.exit_code == 0, res.output
    [(sess, md, show_r)] = seen
    assert sess.system == "be brief"
    assert sess.params == {"temperature": 0.25}
    assert sess.tools is not None
    assert sess.depth == "research"
    assert md is True
    assert show_r is False

    seen.clear()
    monkeypatch.setattr(ui, "pick_model", lambda _r: "fake/fake-1")
    default_res = CliRunner().invoke(app, [])
    assert default_res.exit_code == 0, default_res.output
    assert len(seen) == 1


def test_ask_piped_stdin_empty_prompt_and_stream_error(
    monkeypatch: pytest.MonkeyPatch, fake_registry: Any
) -> None:
    empty = CliRunner().invoke(app, ["ask", "-m", "fake/fake-1"], input="   \n")
    assert empty.exit_code == 2

    captured: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setenv("FAKE_API_KEY", "test")
    monkeypatch.setattr(cli.Registry, "load", classmethod(lambda _cls: fake_registry))

    def fake_echo(session: ChatSession, full: str) -> None:
        captured.append((full, session.params))

    monkeypatch.setattr(cli, "_echo_stream", fake_echo)
    combined = CliRunner().invoke(
        app,
        ["ask", "-m", "fake/fake-1", "-t", "0.5", "review"],
        input="code here",
    )
    assert combined.exit_code == 0, combined.output
    assert captured == [("review\n\ncode here", {"temperature": 0.5})]

    def broken_stream(_s: ChatSession, _p: str) -> None:
        req = httpx.Request("POST", "https://fake.test/v1/chat/completions")
        raise APIConnectionError(request=cast("Any", req))

    monkeypatch.setattr(cli, "_echo_stream", broken_stream)
    failed = CliRunner().invoke(app, ["ask", "-m", "fake/fake-1", "hi"])
    assert failed.exit_code == 1
    assert failed.stdout == ""
    assert failed.stderr != ""


def test_models_providers_and_resolve_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p_ready = Provider("alpha", "ALPHA_KEY", "https://alpha.test/v1", "Alpha")
    p_down = Provider("beta", "BETA_KEY", "https://beta.test/v1", "Beta")
    reg = Registry(
        providers={"alpha": p_ready, "beta": p_down},
        aliases={"fast": "alpha/a-1"},
    )
    monkeypatch.setattr(cli.Registry, "load", classmethod(lambda _cls: reg))
    monkeypatch.setenv("ALPHA_KEY", "ok")
    monkeypatch.delenv("BETA_KEY", raising=False)
    monkeypatch.setenv("LLM_CONFIG", str(tmp_path / "config.toml"))

    monkeypatch.setattr(
        catalog,
        "list_models",
        lambda prov, refresh=False: ["m-refreshed"] if refresh else ["m-cached"],
    )
    listed = CliRunner().invoke(app, ["models", "--refresh"])
    assert listed.exit_code == 0, listed.output
    assert "Alpha" in listed.stdout
    assert "m-refreshed" in listed.stdout

    monkeypatch.setattr(catalog, "list_models", lambda _p, refresh=False: [])
    no_list = CliRunner().invoke(app, ["models", "alpha"])
    assert no_list.exit_code == 0, no_list.output
    assert "no model list available" in no_list.stdout

    unknown_prov = CliRunner().invoke(app, ["models", "nope"])
    assert unknown_prov.exit_code == 1
    assert "nope" in unknown_prov.stderr

    monkeypatch.delenv("ALPHA_KEY", raising=False)
    no_keys = CliRunner().invoke(app, ["models"])
    assert no_keys.exit_code == 1
    assert "No provider API keys found" in no_keys.stderr

    prov_res = CliRunner().invoke(app, ["providers"])
    assert prov_res.exit_code == 0, prov_res.output
    assert "aliases" in prov_res.stdout
    assert "fast" in prov_res.stdout

    monkeypatch.setenv("ALPHA_KEY", "ok")
    resolved = CliRunner().invoke(app, ["resolve", "fast"])
    assert resolved.exit_code == 0, resolved.output
    assert "alpha (Alpha)" in resolved.stdout
    assert "a-1" in resolved.stdout
    assert "ALPHA_KEY (set)" in resolved.stdout

    unresolved = CliRunner().invoke(app, ["resolve", "beta/b-1"])
    assert unresolved.exit_code == 0, unresolved.output
    assert "missing" in unresolved.stdout

    bad_resolve = CliRunner().invoke(app, ["resolve", "unknown-id-xyz"])
    assert bad_resolve.exit_code == 1
    assert "cannot tell which provider" in bad_resolve.stderr


def test_web_fetch_init_and_clear_cache_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ui, "search_status", lambda: "searching via DuckDuckGo")
    monkeypatch.setattr(reddit, "status", lambda: "Reddit feeds only")
    status_res = CliRunner().invoke(app, ["web"])
    assert status_res.exit_code == 0, status_res.output
    assert "searching via DuckDuckGo" in status_res.stdout
    assert "Reddit feeds only" in status_res.stdout

    monkeypatch.setattr(
        web,
        "search",
        lambda q: [web.Result("Title", "https://example.com", f"snippet {q}")],
    )
    query_res = CliRunner().invoke(app, ["web", "python", "3.15"])
    assert query_res.exit_code == 0, query_res.output
    assert "Title" in query_res.stdout

    def bad_search(_q: str) -> Any:
        raise web.WebError("search failed")

    monkeypatch.setattr(web, "search", bad_search)
    web_err = CliRunner().invoke(app, ["web", "fail"])
    assert web_err.exit_code == 1
    assert "search failed" in web_err.stderr

    monkeypatch.setattr(web, "read", lambda _u: "first line\nsecond match\nthird line")
    found = CliRunner().invoke(app, ["fetch", "https://example.com", "--find", "match"])
    assert found.exit_code == 0, found.output
    assert "second match" in found.stdout

    offset_res = CliRunner().invoke(
        app, ["fetch", "https://example.com", "--offset", "11", "--chars", "12"]
    )
    assert offset_res.exit_code == 0, offset_res.output
    assert "second match" in offset_res.stdout

    cfg = tmp_path / "cfg" / "config.toml"
    monkeypatch.setenv("LLM_CONFIG", str(cfg))
    init_res = CliRunner().invoke(app, ["init"])
    assert init_res.exit_code == 0, init_res.output
    assert cfg.is_file()

    dup_init = CliRunner().invoke(app, ["init"])
    assert dup_init.exit_code == 1
    assert "already exists" in dup_init.output

    monkeypatch.setattr(catalog, "clear_cache", lambda: 3)
    cleared = CliRunner().invoke(app, ["clear-cache"])
    assert cleared.exit_code == 0, cleared.output
    assert "removed 3 cached list(s)" in cleared.stdout
