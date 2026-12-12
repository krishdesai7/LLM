"""The interactive chat loop."""

from __future__ import annotations

import math
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from openai import OpenAIError
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.markdown import Markdown
from rich.markup import escape

from . import depth, tools, ui
from .registry import LLMError

if TYPE_CHECKING:
    from collections.abc import Callable

    from prompt_toolkit.key_binding import KeyPressEvent

    from .chat import ChatSession, Delta
    from .registry import Registry
    from .tools import ToolBox

__all__ = ["history_file", "run"]

_PROMPT_STYLE = Style.from_dict({"prompt": "ansicyan bold"})


def history_file() -> Path:
    """Where typed input is remembered across sessions (XDG state, not cache)."""
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / "llm" / "history"


@dataclass(slots=True)
class _Loop:
    registry: Registry
    session: ChatSession
    markdown: bool
    show_reasoning: bool
    web_tools: ToolBox | None = None
    running: bool = True


def run(
    registry: Registry,
    session: ChatSession,
    *,
    markdown: bool = False,
    show_reasoning: bool = True,
) -> None:
    """Read prompts until EOF, streaming each reply."""
    loop = _Loop(registry, session, markdown, show_reasoning, web_tools=session.tools)
    prompt = _prompt_session()
    _banner(loop)

    while loop.running:
        try:
            line = prompt.prompt([("class:prompt", "> ")]).strip()
        except EOFError, KeyboardInterrupt:
            break
        if not line:
            continue
        if line.startswith("/"):
            _run_command(loop, line)
            continue
        _turn(loop, line)

    ui.console.print("[meta]bye[/meta]")


# -- turns ------------------------------------------------------------------


def _turn(loop: _Loop, prompt: str) -> None:
    session = loop.session
    ui.console.print(f"[model]{session.ref.spec}[/model]", style="meta")
    try:
        if loop.markdown:
            _turn_buffered(loop, prompt)
        else:
            _turn_streamed(loop, prompt)
    except KeyboardInterrupt:
        ui.console.print("\n[warn]interrupted[/warn]")
    except (OpenAIError, LLMError) as exc:
        ui.console.print(f"[err]{type(exc).__name__}:[/err] {escape(str(exc))}")
        return
    _footer(loop)


def _turn_streamed(loop: _Loop, prompt: str) -> None:
    thinking = False
    with closing(loop.session.stream(prompt)) as stream:
        for delta in stream:
            if delta.kind == "reasoning":
                if not loop.show_reasoning:
                    continue
                thinking = True
                _write(delta.text, style="reasoning")
                continue
            if thinking:
                thinking = False
                _write("\n\n")
            if delta.kind == "text":
                _write(delta.text)
            else:
                _report(delta)
    ui.console.print("\n")


def _write(text: str, *, style: str | None = None) -> None:
    """Emit a streamed fragment without rich re-wrapping or re-styling it."""
    ui.console.print(
        text, end="", style=style, soft_wrap=True, markup=False, highlight=False
    )


def _report(delta: Delta) -> None:
    """Show tool activity on its own line, out of band from the answer."""
    match delta.kind:
        case "tool_call":
            ui.console.print(
                f"\n[tool]tool[/tool] {escape(delta.text)}", highlight=False
            )
        case "tool_result":
            ui.console.print(
                f"[meta]  ↳ {escape(delta.text)}[/meta]\n", highlight=False
            )
        case _:
            ui.console.print(f"[warn]{escape(delta.text)}[/warn]")


def _turn_buffered(loop: _Loop, prompt: str) -> None:
    parts: list[str] = []
    with ui.console.status("thinking…"), closing(loop.session.stream(prompt)) as stream:
        for delta in stream:
            if delta.kind == "text":
                parts.append(delta.text)
            elif delta.kind != "reasoning":
                _report(delta)
    ui.console.print(Markdown("".join(parts).strip()))
    ui.console.print()


def _footer(loop: _Loop) -> None:
    usage = loop.session.last_usage
    if usage is not None and usage.total:
        ui.console.print(f"[meta]{usage}[/meta]")


# -- commands ---------------------------------------------------------------


def _cmd_help(_loop: _Loop, _arg: str) -> None:
    ui.console.print(_HELP)


def _cmd_exit(loop: _Loop, _arg: str) -> None:
    loop.running = False


def _cmd_model(loop: _Loop, arg: str) -> None:
    spec = arg.strip() or ui.pick_model(loop.registry)
    if not spec:
        return
    ref, client = loop.registry.open(spec)
    loop.session.switch(ref, client)
    ui.console.print(f"[meta]switched to[/meta] [model]{escape(ref.spec)}[/model]")


def _cmd_system(loop: _Loop, arg: str) -> None:
    text = arg.strip()
    if not text:
        current = loop.session.system or "(none)"
        ui.console.print("[meta]system prompt:[/meta] ", end="")
        ui.console.print(current, markup=False, highlight=False)
        return
    loop.session.system = text
    ui.console.print("[meta]system prompt set[/meta]")


def _cmd_clear(loop: _Loop, _arg: str) -> None:
    loop.session.clear()
    if loop.web_tools is not None and loop.session.tools is None:
        loop.web_tools.reset()
    ui.console.print("[meta]history cleared[/meta]")


def _cmd_history(loop: _Loop, _arg: str) -> None:
    for message in loop.session.messages:
        if message.content:
            ui.console.print(f"[meta]{message.role}:[/meta] ", end="")
            ui.console.print(message.content, markup=False, highlight=False)
        else:
            ui.console.print(f"[meta]{message.role}:[/meta]")
        for call in message.tool_calls:
            ui.console.print("[tool]  tool[/tool] ", end="")
            ui.console.print(call.summary(), markup=False, highlight=False)


def _cmd_save(loop: _Loop, arg: str) -> None:
    path = Path(arg.strip() or "conversation.md").expanduser()
    path.write_text(loop.session.transcript(), encoding="utf-8")
    ui.console.print(f"[meta]saved to[/meta] {escape(str(path))}")


def _cmd_markdown(loop: _Loop, _arg: str) -> None:
    loop.markdown = not loop.markdown
    state = "on (buffered)" if loop.markdown else "off (streaming)"
    ui.console.print(f"[meta]markdown rendering {state}[/meta]")


def _cmd_temp(loop: _Loop, arg: str) -> None:
    if loop.session.ref.fixed_sampling:
        ui.console.print("[meta]temperature: fixed at 1 by the provider[/meta]")
        return
    raw = arg.strip()
    if not raw:
        current = loop.session.params.get("temperature")
        shown = "(default)" if current is None else str(current)
        ui.console.print(f"[meta]temperature:[/meta] {shown}")
        return
    if raw.lower() in {"off", "none", "unset", "default"}:
        loop.session.params.pop("temperature", None)
        ui.console.print("[meta]temperature reset to default[/meta]")
        return
    try:
        value = float(raw)
    except ValueError:
        ui.console.print("[warn]usage: /temp [0.7 | off][/warn]")
        return
    if not math.isfinite(value):
        ui.console.print("[warn]temperature must be a finite number[/warn]")
        return
    loop.session.params["temperature"] = value
    ui.console.print(f"[meta]temperature = {value}[/meta]")


def _cmd_providers(loop: _Loop, _arg: str) -> None:
    ui.console.print(ui.providers_table(loop.registry))


def _cmd_web(loop: _Loop, _arg: str) -> None:
    """Toggle the web tools for this conversation."""
    if loop.session.tools is not None:
        loop.web_tools = loop.session.tools
        loop.session.tools = None
        ui.console.print("[meta]web access off[/meta]")
        return
    loop.session.tools = loop.web_tools or tools.web_toolbox()
    loop.web_tools = loop.session.tools
    ui.console.print(f"[meta]{_web_on_status(loop.session)}[/meta]")


def _web_on_status(session: ChatSession) -> str:
    level = session.depth or depth.DEFAULT
    return f"web access on ({level} depth) — {ui.search_status()}"


def _cmd_depth(loop: _Loop, arg: str) -> None:
    """Show or set the research depth: how much tool use a turn may take."""
    if arg.strip():
        try:
            depth.apply(loop.session, depth.parse(arg))
        except ValueError as exc:
            ui.console.print(f"[warn]{exc}[/warn]")
            return
    note = "" if loop.session.tools else " (applies when web is on)"
    ui.console.print(f"[meta]{_describe_depth(loop.session.depth)}{note}[/meta]")


def _describe_depth(name: depth.DepthName | None) -> str:
    level = depth.DEPTHS[name or depth.DEFAULT]
    return (
        f"{level.name} depth — aims for {level.soft} tool calls, at most {level.hard}"
    )


_COMMANDS: dict[str, Callable[[_Loop, str], None]] = {
    "help": _cmd_help,
    "?": _cmd_help,
    "exit": _cmd_exit,
    "quit": _cmd_exit,
    "model": _cmd_model,
    "m": _cmd_model,
    "system": _cmd_system,
    "clear": _cmd_clear,
    "new": _cmd_clear,
    "history": _cmd_history,
    "save": _cmd_save,
    "markdown": _cmd_markdown,
    "temp": _cmd_temp,
    "providers": _cmd_providers,
    "web": _cmd_web,
    "depth": _cmd_depth,
}

_HELP = """[bold]commands[/bold]
  [prompt]/model[/prompt] [meta][spec][/meta]   switch model  ([meta]/m[/meta])
  [prompt]/system[/prompt] [meta][text][/meta]  show or set the system prompt
  [prompt]/clear[/prompt]           forget the conversation so far  ([meta]/new[/meta])
  [prompt]/history[/prompt]         replay the conversation
  [prompt]/save[/prompt] [meta][path][/meta]    write the transcript as markdown
  [prompt]/web[/prompt]             toggle web search + page fetching
  [prompt]/depth[/prompt] [meta][level][/meta]  quick, normal or research depth
  [prompt]/markdown[/prompt]        toggle rendered markdown vs. live streaming
  [prompt]/temp[/prompt] [meta][N|off][/meta]    show, set or unset sampling temperature
  [prompt]/providers[/prompt]       which providers have keys
  [prompt]/help[/prompt]            this help  ([meta]/?[/meta])
  [prompt]/exit[/prompt]            quit  ([meta]/quit[/meta] or [meta]ctrl-d[/meta])

[meta]enter sends · alt+enter (or esc then enter) inserts a newline[/meta]"""


def _run_command(loop: _Loop, line: str) -> None:
    name, _, arg = line[1:].partition(" ")
    handler = _COMMANDS.get(name.lower())
    if handler is None:
        ui.console.print(f"[warn]unknown command /{escape(name)}[/warn] — try /help")
        return
    try:
        handler(loop, arg)
    except (LLMError, OSError) as exc:
        ui.console.print(f"[err]{escape(str(exc))}[/err]")


# -- input ------------------------------------------------------------------


def _prompt_session() -> PromptSession[str]:
    bindings = KeyBindings()

    @bindings.add("enter")
    def _submit(event: KeyPressEvent) -> None:
        event.current_buffer.validate_and_handle()

    @bindings.add("escape", "enter")
    def _newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    history = None
    try:
        path = history_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        history = FileHistory(str(path))
    except OSError:
        pass

    return PromptSession(
        history=history,
        multiline=True,
        key_bindings=bindings,
        style=_PROMPT_STYLE,
    )


def _banner(loop: _Loop) -> None:
    session = loop.session
    ui.console.print(
        f"[model]{escape(session.ref.spec)}[/model] "
        f"[meta]via {escape(session.ref.provider.base_url)}[/meta]"
    )
    if session.system:
        ui.console.print("[meta]system:[/meta] ", end="")
        ui.console.print(session.system, markup=False, highlight=False)
    if session.tools:
        ui.console.print(f"[meta]{_web_on_status(session)}[/meta]")
    ui.console.print("[meta]/help for commands · ctrl-d to quit[/meta]\n")
