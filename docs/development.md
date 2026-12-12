# Development

## Checks

```shell
uv format
uv run ruff check
uv run pyrefly check
uv check
uv run complexipy src
node --test tests/test_gui_app.test.mjs
uv run pytest
```

`uv run pytest` also runs `node --test` and the headless Playwright WebKit E2E suite; to include opt-in real macOS Safari smoke tests (`safaridriver`), run `uv run pytest -m safari`. Ty (which runs as part of `uv check`) and `complexipy` are advisory: their findings don't block a change. Pyrefly runs in strict mode (see `[tool.pyrefly]` in `pyproject.toml`). `complexipy` reports cognitive complexity per function.

The GUI's browser libraries are vendored, with no build step. For their versions, hashes and update procedure, see [`src/llm/gui/static/vendor/README.md`](../src/llm/gui/static/vendor/README.md).

## Library use

The CLI is a thin shell over two pieces you can use directly:

```python
from llm import ChatSession, Registry

registry = Registry.load()
ref, client = registry.open("kimi-k3")  # a plain openai.OpenAI client

session = ChatSession(ref=ref, client=client, system="be terse")
for delta in session.stream("hello"):
    if delta.kind == "text":
        print(delta.text, end="")
```

`ChatSession` keeps the message list, tracks token usage, runs the tool loop, and tags every streamed fragment by kind:

- `text`
- `reasoning`
- `tool_call`
- `tool_result`
- `notice`

Match tool calls and results using `Delta.call_id` (stored as `ToolCall.local_id`). Worker calls carry their delegate's ID in `parent_call_id`. The provider's `ToolCall.id` only identifies a request within its assistant batch. A notice with `replacement` set replaces the current streamed answer segment, including when the replacement is an empty string.

After exhausting the stream, check `session.last_turn.outcome` for completion and `session.last_turn.workers` for individual worker outcomes. The counters in `last_events` include worker activity. A nonempty answer requires an explicit `stop` finish reason. A tool batch requires `tool_calls`. Streams without terminal metadata are treated as incomplete, even if text arrived. `session.last_draft` preserves text from an interrupted round.

Reasoning and tool chatter never leak into the answer. A tool is just a schema plus a callable, so writing your own takes a few lines:

```python
from datetime import UTC, datetime

from llm.tools import Tool, ToolBox, web_toolbox

clock = Tool(
    name="now",
    description="The current time, ISO-8601, UTC.",
    parameters={"type": "object", "properties": {}},
    run=lambda: datetime.now(UTC).isoformat(),
)
session.tools = ToolBox([*web_toolbox().tools, clock])
```

`ToolBox.call` never raises. A failing tool returns its error as text, so the model can recover instead of the turn dying.

For how the web tool loop behaves, see [web-access.md](web-access.md). For the GUI's cost meter, see [cost-tracking.md](cost-tracking.md).
