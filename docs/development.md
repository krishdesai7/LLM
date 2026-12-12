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

## Run traces

The GUI appends version 1 records with `type: "trace"` to the chat JSONL file. Conversation loading skips these records. Eval results embed the events in each run's `trace` and retain the parent's arguments and results in `observations`. Treat the files as private conversation data. For a compact GUI timeline, run

```shell
jq -c 'select(.type == "trace") | {run, parent, event, at, round, call, tool, decision, reason, outcome}' chat.jsonl
```

Group by `run`. A worker start's `parent` points to the delegating action's local call ID. Times in `at` are elapsed seconds from the shared trace origin.

- `start` records UTC time, code and lock hashes, SDK version, model, objective hash, reasoning replay mode and budgets.
- Pair `request` and `completion` by round. Inspect the transient control, ordered role and message hashes, shortening markers, schema hash and selected generation settings. A completion records provider identifiers, time to first chunk, duration, finish reason and token usage when reported. Missing usage is unknown.
- Match `action` to a tool call by local ID. Compare argument and result hashes, elapsed time, admission and policy decision. Admission counts against the turn limit even when a cache or cooldown saves a network request.
- `end` records the outcome, counters, worker outcomes and final message and draft hashes. A process crash can leave the timeline open.

- `snapshot` records the actual observed tool output, including worker passages. The root turn owns these records. Use the worker field to locate the delegating action. Research-depth `progress` events count distinct document hashes and identify open or disputed items.

These events reconstruct observable control flow. Hashes allow comparison against retained messages but cannot restore discarded drafts, unseen parts of a document or a byte-identical provider request. For experiments keep the suite, code revision and matching recordings. Eval results are checkpointed after each attempt. Check recording misses and distinguish simulated retrieval time from elapsed replay time before comparing runs.
