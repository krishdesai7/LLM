"""``llm`` command line: pick a model, everything else is inferred."""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from openai import OpenAIError
from rich.markup import escape

from . import catalog, depth, reddit, repl, tools, ui
from . import web as webmod
from .chat import ChatSession
from .registry import LLMError, Registry, config_path

if TYPE_CHECKING:
    from pathlib import Path

    from openai import OpenAI

    from . import evals
    from .chat import Delta
    from .registry import ModelRef

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
    help="Chat with any OpenAI-compatible model. Name the model; "
    "the API key and base URL are inferred.",
)

ModelOpt = Annotated[
    str | None,
    typer.Option(
        "--model",
        "-m",
        help="Alias, 'provider/model', or a known model id. Omit to pick one.",
    ),
]
SystemOpt = Annotated[str | None, typer.Option("--system", "-s", help="System prompt.")]
TempOpt = Annotated[
    float | None, typer.Option("--temperature", "-t", help="Sampling temperature.")
]
MarkdownOpt = Annotated[
    bool,
    typer.Option(
        "--markdown/--stream",
        help="Render the reply as markdown once complete, instead of streaming.",
    ),
]
WebOpt = Annotated[
    bool,
    typer.Option(
        "--web/--no-web",
        help="Let the model search the web and fetch pages via tool calls.",
    ),
]

DepthOpt = Annotated[
    str,
    typer.Option(
        "--depth",
        help="Research depth with --web: quick, normal or research.",
    ),
]


@app.callback()
def main_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat)


@app.command()
def chat(
    model: ModelOpt = None,
    system: SystemOpt = None,
    temperature: TempOpt = None,
    markdown: MarkdownOpt = False,
    web: WebOpt = False,
    depth_name: DepthOpt = depth.DEFAULT,
    no_reasoning: Annotated[
        bool, typer.Option("--no-reasoning", help="Hide streamed reasoning traces.")
    ] = False,
) -> None:
    """Start an interactive chat session."""
    params = _params(temperature)
    level = _parse_depth(depth_name)
    registry = _load_registry()
    ref, client = _open(registry, model)
    session = ChatSession(
        ref=ref,
        client=client,
        system=system,
        params=params,
        tools=tools.web_toolbox() if web else None,
    )
    depth.apply(session, level)
    repl.run(registry, session, markdown=markdown, show_reasoning=not no_reasoning)


@app.command()
def ask(
    prompt: Annotated[list[str] | None, typer.Argument(help="The prompt.")] = None,
    model: ModelOpt = None,
    system: SystemOpt = None,
    temperature: TempOpt = None,
    markdown: MarkdownOpt = False,
    web: WebOpt = False,
    depth_name: DepthOpt = depth.DEFAULT,
) -> None:
    """One-shot prompt. Reads stdin when piped, so `cat x | llm ask` works."""
    params = _params(temperature)
    level = _parse_depth(depth_name)
    text = " ".join(prompt or []).strip()
    piped = "" if sys.stdin.isatty() else sys.stdin.read().strip()
    full = "\n\n".join(part for part in (text, piped) if part)
    if not full:
        raise typer.BadParameter("no prompt given")

    registry = _load_registry()
    ref, client = _open(registry, model, interactive=False)
    session = ChatSession(
        ref=ref,
        client=client,
        system=system,
        params=params,
        tools=tools.web_toolbox() if web else None,
    )
    depth.apply(session, level)
    try:
        if markdown:
            _echo_markdown(session, full)
        else:
            _echo_stream(session, full)
    except (OpenAIError, LLMError) as exc:
        _die(exc)


def _parse_depth(name: str) -> depth.DepthName:
    try:
        return depth.parse(name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--depth") from exc


def _emit_activity(delta: Delta) -> None:
    if delta.kind == "tool_call":
        ui.stderr.print(f"[tool]tool[/tool] {escape(delta.text)}", highlight=False)
    elif delta.kind == "notice":
        ui.stderr.print(f"[warn]{escape(delta.text)}[/warn]", highlight=False)


def _echo_stream(session: ChatSession, prompt: str) -> None:
    """Stream an answer to stdout, reporting tool use on stderr."""
    for delta in session.stream(prompt):
        if delta.kind == "text":
            ui.console.print(
                delta.text, end="", soft_wrap=True, markup=False, highlight=False
            )
        else:
            _emit_activity(delta)
    ui.console.print()


def _echo_markdown(session: ChatSession, prompt: str) -> None:
    """Collect an answer, reporting tool use on stderr, then render markdown."""
    from rich.markdown import Markdown

    parts: list[str] = []
    for delta in session.stream(prompt):
        if delta.kind == "text":
            parts.append(delta.text)
        else:
            _emit_activity(delta)
    ui.console.print(Markdown("".join(parts)))


@app.command()
def gui(
    model: ModelOpt = None,
    port: Annotated[
        int, typer.Option("--port", min=1, max=65535, help="Port on 127.0.0.1.")
    ] = 8765,
    no_open: Annotated[
        bool, typer.Option("--no-open", help="Print the link; don't open a browser.")
    ] = False,
) -> None:
    """Chat in the browser: past chats, collapsible thinking, rendered markdown."""
    from .gui import launch

    registry = _load_registry()
    try:
        launch.serve(registry, model=model, port=port, open_browser=not no_open)
    except LLMError as exc:
        _die(exc)


@app.command()
def models(
    provider: Annotated[
        str | None, typer.Argument(help="Provider name. Omit for every ready one.")
    ] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Bypass the 24h cache.")
    ] = False,
) -> None:
    """List the models each provider currently serves."""
    registry = _load_registry()
    try:
        targets = (
            [registry.provider(provider)] if provider else registry.ready_providers()
        )
    except LLMError as exc:
        _die(exc)

    if not targets:
        ui.stderr.print("[warn]No provider API keys found.[/warn] Try: llm providers")
        raise typer.Exit(1)

    for target in targets:
        found = catalog.list_models(target, refresh=refresh)
        ui.console.print(f"\n[model]{target.title}[/model] [meta]{target.name}/[/meta]")
        if not found:
            ui.console.print("  [meta]no model list available[/meta]")
        for model_id in found:
            ui.console.print(f"  {model_id}", markup=False, highlight=False)


@app.command()
def providers() -> None:
    """Show every provider, its env var, base URL, and whether the key is set."""
    registry = _load_registry()
    ui.console.print(ui.providers_table(registry))
    if registry.aliases:
        ui.console.print("\n[bold]aliases[/bold]")
        for name, target in sorted(registry.aliases.items()):
            ui.console.print(f"  [model]{escape(name)}[/model] → {escape(target)}")
    ui.console.print(f"\n[meta]config: {escape(str(config_path()))}[/meta]")


@app.command()
def resolve(
    spec: Annotated[str, typer.Argument(help="Model spec to resolve.")],
) -> None:
    """Explain how a model spec maps to a provider, key, and base URL."""
    registry = _load_registry()
    try:
        ref = registry.resolve(spec)
    except LLMError as exc:
        _die(exc)
    ready = "set" if ref.provider.is_ready() else "[err]missing[/err]"
    ui.console.print(f"[model]{spec}[/model] →")
    ui.console.print(f"  provider  {ref.provider.name} ({ref.provider.title})")
    ui.console.print(f"  model     {ref.model_id}")
    ui.console.print(f"  base_url  {ref.provider.base_url}")
    ui.console.print(f"  api_key   {ref.provider.env_var} ({ready})")


@app.command("web")
def web_command(
    query: Annotated[
        list[str] | None, typer.Argument(help="Search query. Omit to list backends.")
    ] = None,
) -> None:
    """Show the search backends, or run a query through the active one."""
    if not query:
        ui.console.print(ui.search_table())
        ui.console.print(f"\n[meta]{ui.search_status()}[/meta]")
        ui.console.print(f"[meta]{reddit.status()}[/meta]")
        ui.console.print(
            "[meta]override with LLM_SEARCH_BACKEND=<name>[/meta]",
        )
        return
    try:
        results = webmod.search(" ".join(query))
    except webmod.WebError as exc:
        _die(exc)
    ui.console.print(webmod.render(results), highlight=False)


@app.command()
def fetch(
    url: Annotated[str, typer.Argument(help="A public http(s) URL.")],
    chars: Annotated[
        int | None,
        typer.Option(
            "--chars",
            min=1,
            help="Characters per part (default: as much as the model gets).",
            show_default=False,
        ),
    ] = None,
    offset: Annotated[
        int, typer.Option("--offset", min=0, help="Character to start reading from.")
    ] = 0,
    find: Annotated[
        str | None,
        typer.Option(
            "--find", help="Show passages matching this, as find_in_page does."
        ),
    ] = None,
) -> None:
    """Print a page as the model would see it. Useful for checking extraction."""
    try:
        text = webmod.read(url)
        shown = (
            webmod.find_passages(text, find)
            if find is not None
            else webmod.window(
                text, offset, webmod.page_chars(url) if chars is None else chars
            )
        )
        ui.console.print(shown, highlight=False, markup=False)
    except webmod.WebError as exc:
        _die(exc)


@app.command(name="eval")
def eval_(
    models: Annotated[
        list[str],
        typer.Option("--model", "-m", help="A model to evaluate (repeat for more)."),
    ],
    suite: Annotated[
        str | None,
        typer.Argument(help="A suite file. Default: the built-in research suite."),
    ] = None,
    only: Annotated[
        list[str] | None,
        typer.Option("--task", help="Run only this task (repeat for more)."),
    ] = None,
    runs: Annotated[int, typer.Option("--runs", min=1, help="Runs per task.")] = 1,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only recorded pages and searches.")
    ] = False,
    record: Annotated[
        bool, typer.Option("--record", help="Record every page and search afresh.")
    ] = False,
    no_delegate: Annotated[
        bool, typer.Option("--no-delegate", help="Run without sub-agents.")
    ] = False,
    budget: Annotated[
        int | None, typer.Option("--budget", min=1, help="Tool calls per task.")
    ] = None,
    depth_name: Annotated[
        str,
        typer.Option(
            "--depth",
            help="Research depth: quick, normal or research. Default normal.",
        ),
    ] = depth.DEFAULT,
) -> None:
    """Run research tasks on each model and compare how they went.

    The web is recorded per task, so every model reads the same pages; the
    first run of a task records them. Results, answers and transcripts
    included, are saved as JSON.
    """
    from pathlib import Path

    from . import evals

    mode = _eval_mode(offline=offline, record=record)
    level = _parse_depth(depth_name)
    path = Path(suite).expanduser() if suite else evals.SUITE
    tasks = _eval_tasks(path, only)
    registry = _load_registry()
    cassettes = evals.cassette_dir(path)
    replay_mode: evals.Mode = "offline" if mode == "offline" else "auto"
    done: list[evals.Run] = []
    for index, model in enumerate(models):
        ref, client = _open_spec(registry, model)
        done.extend(
            _run_model_eval(
                ref,
                client,
                tasks,
                cassettes=cassettes,
                mode=replay_mode,
                record_first=mode == "record" and index == 0,
                runs=runs,
                level=level,
                budget=budget,
                delegates=not no_delegate,
            )
        )
    detail, totals = evals.report(done)
    ui.console.print(detail)
    ui.console.print(totals)
    ui.console.print(f"[meta]saved {evals.save(done, path)}[/meta]")


def _eval_mode(*, offline: bool, record: bool) -> evals.Mode:
    if offline and record:
        raise typer.BadParameter("--offline and --record don't mix")
    if offline:
        return "offline"
    return "record" if record else "auto"


def _eval_tasks(path: Path, only: list[str] | None) -> list[evals.Task]:
    from . import evals

    try:
        tasks = evals.load_suite(path)
    except LLMError as exc:
        _die(exc)
    if not only:
        return tasks
    unknown = sorted(set(only) - {task.id for task in tasks})
    if unknown:
        known = ", ".join(task.id for task in tasks)
        raise typer.BadParameter(f"no task {', '.join(unknown)}; the suite has {known}")
    return [task for task in tasks if task.id in only]


def _run_model_eval(
    ref: ModelRef,
    client: OpenAI,
    tasks: list[evals.Task],
    *,
    cassettes: Path,
    mode: evals.Mode,
    record_first: bool,
    runs: int,
    level: depth.DepthName,
    budget: int | None,
    delegates: bool,
) -> list[evals.Run]:
    results: list[evals.Run] = []
    for task in tasks:
        for attempt in range(runs):
            attempt_mode: evals.Mode = (
                "record" if record_first and attempt == 0 else mode
            )
            results.append(
                _run_eval_attempt(
                    task,
                    ref,
                    client,
                    cassettes=cassettes,
                    mode=attempt_mode,
                    level=level,
                    budget=budget,
                    delegates=delegates,
                    attempt=attempt,
                    runs=runs,
                )
            )
    return results


def _run_eval_attempt(
    task: evals.Task,
    ref: ModelRef,
    client: OpenAI,
    *,
    cassettes: Path,
    mode: evals.Mode,
    level: depth.DepthName,
    budget: int | None,
    delegates: bool,
    attempt: int,
    runs: int,
) -> evals.Run:
    from . import evals

    progress = f" ({attempt + 1}/{runs})" if runs > 1 else ""
    ui.stderr.print(f"[meta]{escape(ref.spec)} · {escape(task.id)}{progress}…[/meta]")
    try:
        run = evals.run_task(
            task,
            ref,
            client,
            cassettes=cassettes,
            mode=mode,
            depth=level,
            budget=budget,
            delegates=delegates,
        )
    except (LLMError, OSError) as exc:
        _die(exc)
    if run.error:
        ui.stderr.print(f"[warn]  {escape(run.error)}[/warn]")
    return run


@app.command()
def init() -> None:
    """Write a starter config file with alias and provider examples."""
    path = config_path()
    if path.exists():
        ui.console.print(f"[warn]already exists:[/warn] {path}")
        raise typer.Exit(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_CONFIG_TEMPLATE, encoding="utf-8")
    ui.console.print(f"[meta]wrote[/meta] {path}")


@app.command("clear-cache")
def clear_cache() -> None:
    """Drop the cached model lists."""
    ui.console.print(f"[meta]removed {catalog.clear_cache()} cached list(s)[/meta]")


# -- helpers ----------------------------------------------------------------


def _load_registry() -> Registry:
    try:
        return Registry.load()
    except LLMError as exc:
        _die(exc)


def _open_spec(registry: Registry, spec: str) -> tuple[ModelRef, OpenAI]:
    try:
        return registry.open(spec)
    except LLMError as exc:
        _die(exc)


def _open(
    registry: Registry, model: str | None, *, interactive: bool = True
) -> tuple[ModelRef, OpenAI]:
    spec = model or registry.default_model
    if not spec and interactive:
        spec = ui.pick_model(registry)
    if not spec:
        ui.stderr.print(
            "[err]no model selected.[/err] Pass --model, or set default_model in "
            f"{escape(str(config_path()))}"
        )
        raise typer.Exit(1)
    return _open_spec(registry, spec)


def _params(temperature: float | None) -> dict[str, float]:
    if temperature is None:
        return {}
    if not math.isfinite(temperature):
        raise typer.BadParameter(
            "temperature must be a finite number", param_hint="--temperature"
        )
    return {"temperature": temperature}


def _die(exc: Exception) -> NoReturn:
    ui.stderr.print(f"[err]{escape(str(exc))}[/err]")
    raise typer.Exit(1) from exc


_CONFIG_TEMPLATE = """\
# llm config — https://platform.openai.com/docs/libraries
#
# Aliases are the names you see in the picker; the right-hand side is
# "provider/model-id". A bare model id whose prefix is recognised (gpt-,
# claude-, kimi-, deepseek-, grok-, glm-, gemini-, ...) needs no alias.
#
# Run `llm models <provider>` to see the ids a provider actually serves today,
# then paste them below.

# default_model = "moonshot/kimi-k2"

[aliases]
# kimi = "moonshot/kimi-k2"
# r1 = "deepseek/deepseek-reasoner"

# Any OpenAI-compatible endpoint can be added or overridden here.
# [providers.myserver]
# env_var = "MYSERVER_API_KEY"
# base_url = "https://llm.internal.example.com/v1"
# label = "Internal"
# headers = { "X-Title" = "llm-cli" }
"""
