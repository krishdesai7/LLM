# Research Depth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user pick a research depth (Quick / Normal / Research) that sets a soft and a hard tool-call limit, show the model a running count, nudge it at the soft limit, and nudge it after a run of searches with no page read.

**Architecture:** A new `src/llm/depth.py` holds the depth table and one `apply(session, name)` that sets `ChatSession`'s budget fields. The loop in `chat.py` adds the count, the soft-limit nudge and the hard-limit note to tool results. `ToolBox` in `tools.py` counts searches since the last read and adds its own note, as it already does for the "No progress" check. GUI, REPL, CLI and evals each choose a depth name and call `depth.apply`.

**Tech Stack:** Python 3.15 via uv, pytest, Typer CLI, Litestar GUI backend, vanilla JS front end.

**Spec:** `docs/superpowers/specs/2026-12-11-research-depth-design.md`

## Global Constraints

- Depth table, exactly: Quick soft 6 / hard 12 / 0 sub-agents; Normal soft 15 / hard 30 / 3; Research soft 50 / hard 100 / 8. Default `"normal"`.
- Sub-agents: hard 20 (`DELEGATE_BUDGET`), soft 12, no depth line in their prompt.
- Search streak limit: 8 (`SEARCH_STREAK`), repeating every further 8.
- Notes go into tool results, never as extra user messages. Every tool call still gets an answer.
- Depth names are the strings `"quick"`, `"normal"`, `"research"` everywhere: files, API, CLI, REPL.
- Before finishing each task, run the checks from `docs/development.md`: `uv format`, `uv run ruff check`, `uv run pyrefly check`, `uv check` (ty advisory), `uv run pytest`. `pyrefly`/`uv check` already report errors in `tests/conftest.py` and `tests/test_gui_app.py:546,554`; don't add new ones.
- **Don't commit.** The user commits their own work. End each task with the checks passing.

## Review Focus

1. **Chats saved before this change, or with an unknown depth string, must open as Normal, not crash.** Test in Task 6.
2. **A depth chosen while Web is off must apply once Web is turned on.** Test in Task 6.
3. **One round of parallel calls can cross the soft limit and the hard limit at once.** The nudge must appear once, the final note must appear, and calls past the hard limit must be answered without running. Test in Task 2.
4. **A repeated search answered from memory, or several searches in one round,** must count as the spec says: repeats are neutral, and each parallel search counts. Test in Task 3.
5. **A sub-agent of a Research chat must not be told to use sub-agents,** and must be told its own 12/20 limits. Test in Task 1.

---

### Task 1: Depth table, session budget fields, system prompt

**Files:**

- Create: `src/llm/depth.py`
- Modify: `src/llm/chat.py` (fields at ~226-245, `WEB_PREAMBLE` ~78-117, `system_prompt` ~273-285, remove `TOOL_BUDGET`'s role as the default)
- Modify: `src/llm/delegate.py` (`spawn` ~234-247, add `DELEGATE_SOFT_BUDGET`)
- Test: `tests/test_depth.py` (new), `tests/test_chat.py:169-175`, `tests/test_delegate.py`

**Interfaces:**

- Produces, in `src/llm/depth.py`:
    - `type DepthName = Literal["quick", "normal", "research"]`
    - `@dataclass(frozen=True, slots=True) class Depth: name: DepthName; soft: int; hard: int; delegates: int; guidance: str`
    - `DEPTHS: Final[dict[DepthName, Depth]]`, `DEFAULT: Final[DepthName] = "normal"`
    - `def parse(name: str | None) -> DepthName` returns `DEFAULT` for `None`. Raises `ValueError("unknown depth 'x'; choose quick, normal or research")` for anything else not in `DEPTHS`, case-insensitive.
    - `def apply(session: ChatSession, name: DepthName) -> None` sets `session.depth`, `soft_budget`, `tool_budget`, `max_delegates`. Import `ChatSession` only under `TYPE_CHECKING`, since `chat.py` imports this module.
- Produces, on `ChatSession`: `depth: DepthName | None = "normal"` (`None` for a sub-agent), `soft_budget: int = 15`, with `tool_budget` defaulting to 30 and `max_delegates` to 3 (Normal's values, read from `DEPTHS`).
- Produces, in `delegate.py`: `DELEGATE_SOFT_BUDGET: Final[int] = 12`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_depth.py
def test_the_table_matches_the_spec() -> None:
    assert [(d.name, d.soft, d.hard, d.delegates) for d in depth.DEPTHS.values()] == [
        ("quick", 6, 12, 0), ("normal", 15, 30, 3), ("research", 50, 100, 8)]

def test_parse_defaults_and_rejects() -> None:
    assert depth.parse(None) == "normal"
    assert depth.parse("Research") == "research"
    with pytest.raises(ValueError, match="quick, normal or research"):
        depth.parse("deep")

def test_apply_sets_every_budget(make_session) -> None:
    session = make_session()
    depth.apply(session, "quick")
    assert (session.depth, session.soft_budget, session.tool_budget, session.max_delegates) == ("quick", 6, 12, 0)
    assert not session.delegating   # Quick offers no delegate tool even with tools on

def test_a_new_session_is_normal(make_session) -> None:
    s = make_session()
    assert (s.depth, s.soft_budget, s.tool_budget, s.max_delegates) == ("normal", 15, 30, 3)

def test_the_prompt_states_both_limits_and_the_depth_line(make_session) -> None:
    session = make_session(tools=web_toolbox())
    depth.apply(session, "research")
    prompt = session.system_prompt()
    assert "50" in prompt and "100" in prompt
    assert depth.DEPTHS["research"].guidance in prompt
```

In `tests/test_delegate.py` (Review Focus 5):

```python
def test_a_research_sub_agent_has_its_own_limits_and_no_depth_line(make_session) -> None:
    parent = make_session(tools=web_toolbox())
    depth.apply(parent, "research")
    child = delegate.spawn(parent)
    assert (child.depth, child.soft_budget, child.tool_budget) == (None, 12, 20)
    prompt = child.system_prompt()
    assert depth.DEPTHS["research"].guidance not in prompt
    assert "12" in prompt and "20" in prompt
```

Update `tests/test_chat.py::test_web_guidance_scales_effort_and_names_the_budget` to build with `tool_budget=25, soft_budget=10` and assert `"10"` and `"25"` appear, replacing `"up to 25"`.

- [ ] **Step 2: Run, confirm failure**

Run: `uv run pytest tests/test_depth.py tests/test_delegate.py tests/test_chat.py -q`
Expected: FAIL (`No module named 'llm.depth'`, then the missing attributes).

- [ ] **Step 3: Implement**

`depth.py` as in Interfaces. The guidance strings follow the spec. Quick: answer from a search or two, and a page if needed. Normal: check what matters, then answer. Research: be thorough, cover every part, and hand independent items to sub-agents.

In `WEB_PREAMBLE`, replace "you can make up to {budget} per turn" with wording that takes `{soft}` and `{hard}`, e.g. "aim to finish within {soft} tool calls; at most {hard} can run this turn". `system_prompt()` formats it from `soft_budget`/`tool_budget`, and adds `DEPTHS[self.depth].guidance` as its own paragraph when `self.depth is not None`.

In `spawn`, add `soft_budget=DELEGATE_SOFT_BUDGET, depth=None` to the `replace(...)`.

Keep `TOOL_BUDGET` in `chat.py` only if something still imports it (the evals runner does until Task 5). If kept, set it to Normal's hard limit and add a comment saying it's the default.

- [ ] **Step 4: Run, confirm pass**

Run: `uv run pytest -q`
Expected: all pass. `tests/test_tool_loop.py::test_the_default_budget_leaves_room_for_research` asserts `TOOL_BUDGET >= 30` and still holds.

- [ ] **Step 5: Run the checks** (see Global Constraints).

---

### Task 2: Running count, soft-limit nudge, hard-limit note

**Files:**

- Modify: `src/llm/chat.py` (`_run_tools` ~497-531, `_budget_note` ~539-549, remove `BUDGET_WARNING` ~42-43)
- Modify: `README.md:178`, `docs/web-access.md:18-20,71`
- Test: `tests/test_tool_loop.py:110-165`

**Interfaces:**

- Consumes: `ChatSession.soft_budget`, `tool_budget` (Task 1).
- Produces: `def _count_note(self, made: int) -> str` on `ChatSession`, and `SOFT_NUDGE: Final[LiteralString]` in `chat.py`.

Behaviour, once per round, appended to the last tool result in the same `notes` list as `REMINDER`. `made` is the number of calls run so far this turn, including this round.

- If `made < tool_budget`, add the count note. Below the soft limit: `[{made} calls made · aim to answer by {soft}]`. At or past it: `[{made} calls made · past the soft limit of {soft}; tools stop at {hard}]`.
- If this round took `made` from below `soft_budget` to at or above it, add `SOFT_NUDGE` too. It says, in the style of the existing notes: you very likely have enough to answer; answer now from what you have, unless something essential to the question is still missing, and if so, get only that.
- If `made >= tool_budget`, add the existing final note (`_budget_note(0)`'s text) and no count note.
- `REMINDER` every `REMIND_EVERY` calls stays as it is.

- [ ] **Step 1: Write the failing tests** (in `tests/test_tool_loop.py`; use `_searches(n)` and `_echo_box()` as the existing budget tests do)

```python
def test_every_round_shows_the_count(make_session) -> None:
    session = make_session(rounds=_searches(2), tools=_echo_box(), soft_budget=5, tool_budget=10)
    list(session.stream("go"))
    results = [m.content for m in session.messages if m.role == "tool"]
    assert "[1 calls made · aim to answer by 5]" in results[0]
    assert "[2 calls made · aim to answer by 5]" in results[1]

def test_crossing_the_soft_limit_nudges_once(make_session) -> None:
    session = make_session(rounds=_searches(4), tools=_echo_box(), soft_budget=2, tool_budget=10)
    list(session.stream("go"))
    results = [m.content for m in session.messages if m.role == "tool"]
    assert sum(chat.SOFT_NUDGE in r for r in results) == 1
    assert chat.SOFT_NUDGE in results[1]
    assert "past the soft limit of 2; tools stop at 10" in results[2]

def test_one_round_can_cross_both_limits(make_session) -> None:   # Review Focus 3
    # one round of 5 parallel calls with soft 2, hard 3
    ...build a round with 5 tool calls (see test_calls_past_the_budget_are_answered_but_not_run)...
    session = make_session(rounds=rounds, tools=_echo_box(received), soft_budget=2, tool_budget=3)
    list(session.stream("go"))
    results = [m.content for m in session.messages if m.role == "tool"]
    assert len(received) == 3
    assert sum(chat.SOFT_NUDGE in r for r in results) == 1
    assert "no more tools can run" in results[-1]
    assert "calls made" not in results[-1]
```

Replace `test_results_warn_as_the_budget_runs_low`: with the count on every round there's no separate warning. Delete it. `test_the_last_tool_result_says_the_budget_is_spent` stays and must still pass.

- [ ] **Step 2: Run, confirm failure**

Run: `uv run pytest tests/test_tool_loop.py -q`
Expected: the three new tests fail.

- [ ] **Step 3: Implement** the behaviour above in `_run_tools`. Drop `BUDGET_WARNING` and the `left > 0` branch of `_budget_note`.

- [ ] **Step 4: Update the docs.**
    - `docs/web-access.md`: rewrite "Turn budget" to describe depth (the table), the count, the soft nudge and the hard limit. Update line 71's sub-agent numbers: per-depth counts, and 12 soft / 20 hard each.
    - `README.md:178`: one line saying a turn's limits come from its depth, with a link to `docs/web-access.md#turn-budget`. Rename the heading if you change it, and keep the link in step.

- [ ] **Step 5: Run, confirm pass, then run the checks.**

Run: `uv run pytest -q`
Expected: all pass.

---

### Task 3: Searching-without-reading check in `ToolBox`

**Files:**

- Modify: `src/llm/tools.py` (constants ~50, `ToolBox.__init__` ~155-162, `start_turn` ~192-195, `call` ~197-220)
- Modify: `src/llm/chat.py` `_EVENTS` (~704-711)
- Modify: `src/llm/evals/runner.py` `INTERVENTIONS`, if it lists `stalled` (check, and add `searching` alongside)
- Test: `tests/test_tools.py`, `tests/test_tool_loop.py`

**Interfaces:**

- Produces: `SEARCH_STREAK: Final[int] = 8` in `tools.py`, the event key `"searching"`, and `_EVENTS["searching"] = ("searching-without-reading note", "searching-without-reading notes")`.

Rules, inside `ToolBox.call`, per box (a `child()` box starts at 0, which already gives each agent its own count):

- Work out the canonical name with `repair.canonical_name(name, self._tools)`, as `_dispatch` does.
- A call answered from memory adds to `events["refused"]` inside `_dispatch`. Compare `events["refused"]` before and after the dispatch. If it went up, leave the streak alone.
- Otherwise, `web_search` adds 1, whether it failed or not. A successful `fetch_url`, `find_in_page` or `record` resets the streak to 0. Anything else leaves it alone.
- When the streak reaches a multiple of `SEARCH_STREAK`, add `events["searching"]` and append a note to the output. The note says, in the style of the "No progress" note: you've run {n} searches without reading a page; read the most promising result you already have, or answer from what you've found and say what you couldn't find.
- `start_turn()` resets the streak to 0.
- The failure check runs as before. If both notes apply to one call, append both.

- [ ] **Step 1: Write the failing tests** (in `tests/test_tools.py`; build a box with stub `web_search`, `fetch_url` and `record` tools in the style of `_box`)

```python
def test_eight_searches_without_a_read_get_a_note() -> None:
    box = _reading_box()
    outputs = [box.call("web_search", json.dumps({"query": f"q{i}"})) for i in range(8)]
    assert "without reading a page" not in outputs[6]
    assert "8 searches without reading a page" in outputs[7]
    assert box.events["searching"] == 1

def test_a_read_resets_the_streak() -> None:
    box = _reading_box()
    for i in range(7): box.call("web_search", json.dumps({"query": f"q{i}"}))
    box.call("fetch_url", json.dumps({"url": "https://a.example"}))
    out = [box.call("web_search", json.dumps({"query": f"r{i}"})) for i in range(7)]
    assert not any("without reading" in o for o in out)

def test_a_repeat_answered_from_memory_is_neutral() -> None:   # Review Focus 4
    box = _reading_box()
    for i in range(7): box.call("web_search", json.dumps({"query": f"q{i}"}))
    out = box.call("web_search", json.dumps({"query": "q0"}))   # same args: from memory
    assert "without reading" not in out
    assert "without reading" in box.call("web_search", json.dumps({"query": "new"}))

def test_a_child_box_counts_on_its_own() -> None:
    box = _reading_box()
    for i in range(7): box.call("web_search", json.dumps({"query": f"q{i}"}))
    child = box.child()
    assert "without reading" not in child.call("web_search", json.dumps({"query": "c"}))
```

In `tests/test_tool_loop.py`, add a test that eight searches made as one round of parallel calls give exactly one note, on the eighth result (Review Focus 4), and that the end-of-turn notice mentions `searching-without-reading note`.

- [ ] **Step 2: Run, confirm failure.** Run: `uv run pytest tests/test_tools.py tests/test_tool_loop.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement** the rules above.

- [ ] **Step 4: Run, confirm pass, then run the checks.**

---

### Task 4: `--depth` on the CLI, `/depth` in the REPL

**Files:**

- Modify: `src/llm/cli.py` (`WebOpt` ~50, `chat` ~62-85, `ask` ~88-125)
- Modify: `src/llm/repl.py` (`_cmd_web` ~212, `_COMMANDS` ~222-238, `_HELP` ~242-250)
- Modify: `README.md` (where `--web` is documented for `chat`/`ask`, and where REPL commands are listed)
- Test: `tests/test_repl.py`, plus a CLI test in whichever file already covers `chat`/`ask` options (look for `CliRunner`)

**Interfaces:**

- Consumes: `depth.parse`, `depth.apply`, `depth.DEPTHS` (Task 1).
- Produces: `DepthOpt = Annotated[str, typer.Option("--depth", help="Research depth with --web: quick, normal or research.")]`, default `"normal"`, and `_cmd_depth(loop: _Loop, arg: str) -> None`.

- [ ] **Step 1: Write the failing tests**
    - REPL: `/depth research` sets `session.depth == "research"` and `session.tool_budget == 100`, and prints the limits. `/depth` alone prints the current depth and `"aims for 15"`. `/depth deep` prints the `ValueError` message as a warning and leaves the depth unchanged. `/help` lists `/depth`.
    - CLI: `llm ask --web --depth quick` builds a session with `tool_budget == 12`. Patch `ChatSession` creation or `_echo_stream` the way existing CLI tests isolate the network. `--depth deep` exits with a `BadParameter` mentioning `quick, normal or research`.

- [ ] **Step 2: Run, confirm failure.** Run: `uv run pytest tests/test_repl.py -q` (and the CLI test file).

- [ ] **Step 3: Implement.**
    - `chat` and `ask` call `depth.apply(session, depth.parse(value))` after building the session. Turn `ValueError` into `typer.BadParameter`.
    - `_cmd_depth` takes an empty argument to mean "show the current depth".
    - `/depth` output: `research depth — aims for 50 tool calls, at most 100`.
    - Depth is kept when `/web` is toggled, since it lives on the session.

- [ ] **Step 4: Update the README, run, confirm pass, then run the checks.**

---

### Task 5: `--depth` in evals

**Files:**

- Modify: `src/llm/evals/runner.py` (`Run` ~84-106, `run_task` ~170-200)
- Modify: `src/llm/cli.py` eval command (~285-345)
- Modify: `README.md:272` options table
- Test: `tests/test_evals.py`

**Interfaces:**

- Consumes: `depth.parse`, `depth.apply`.
- Produces:
    - `run_task(..., depth: DepthName = "normal", budget: int | None = None, delegates: bool = True) -> Run`
    - `Run.depth: str = "normal"`, included in `as_dict()` and in what `save` writes.

Rules:

- Apply the depth first.
- An explicit `budget` then sets `tool_budget = budget` and `soft_budget = max(1, budget // 2)`.
- `delegates=False` sets `max_delegates = 0`.
- Drop the `TOOL_BUDGET` import. If nothing else imports it now, remove the constant from `chat.py` and update `tests/test_tool_loop.py::test_the_default_budget_leaves_room_for_research` to assert on `depth.DEPTHS["normal"].hard >= 30`.

- [ ] **Step 1: Write the failing tests:**
    - `run_task` with `depth="quick"` runs a session with hard limit 12 (inspect it through the fake client, or patch `ChatSession`), and the result has `Run.depth == "quick"`.
    - `budget=9` gives hard 9 / soft 4.
    - `budget=1` gives soft 1.
    - The saved JSON contains `"depth": "quick"`.

- [ ] **Step 2: Run, confirm failure.** Run: `uv run pytest tests/test_evals.py -q`.

- [ ] **Step 3: Implement**, including `--depth` on the eval command (same option text as Task 4, plus "default normal").

- [ ] **Step 4: Update `README.md`'s eval options table, run, confirm pass, then run the checks.**

---

### Task 6: GUI backend: stored depth, API, session building

**Files:**

- Modify: `src/llm/gui/store.py` (`Settings` ~44-50, `_settings_to_dict` ~189-196, `_settings_from_dict` ~263-275)
- Modify: `src/llm/gui/app.py` (`SettingsBody` ~45-49, `_settings_of` ~363-367, `app_state` ~155-165)
- Modify: `src/llm/gui/sessions.py` (`build_session`, `apply_settings`)
- Test: `tests/test_gui_store.py`, `tests/test_gui_app.py`, `tests/test_gui_sessions.py`

**Interfaces:**

- Consumes: `depth.parse`, `depth.apply`, `depth.DEPTHS`.
- Produces:
    - `Settings.depth: str = "normal"` and `SettingsBody.depth: str = "normal"`.
    - `/api/state` gains `"depths": [{"name": "quick", "soft": 6, "hard": 12}, ...]`, in table order, for the front end's tooltip.

Rules:

- `_settings_from_dict` reads `record.get("depth")`. A missing or unknown value becomes `"normal"`, with no error, so old files still load.
- `_settings_of` raises `ClientException` on an unknown depth, with `depth.parse`'s message.
- Both `build_session` and `apply_settings` call `depth.apply(session, settings.depth)`, whether web is on or off.

- [ ] **Step 1: Write the failing tests**
    - Store: depth round-trips through `create`/`set_settings`. A settings line without `depth` loads as `"normal"`, and so does one with `"depth": "deep"` (Review Focus 1).
    - App: `POST`ing settings with `depth: "research"` stores it, and `depth: "deep"` gets a 400 mentioning `quick, normal or research`. `/api/state` lists the three depths with their soft and hard limits.
    - Sessions: `build_session` on a stored chat with depth `"quick"` gives `tool_budget == 12`. Then `apply_settings` with web off and depth `"research"`, followed by `apply_settings` with web on and depth `"research"`, gives `tool_budget == 100` and `session.tools` set (Review Focus 2).

- [ ] **Step 2: Run, confirm failure.** Run: `uv run pytest tests/test_gui_store.py tests/test_gui_app.py tests/test_gui_sessions.py -q`.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run, confirm pass, then run the checks.**

---

### Task 7: GUI depth chip

**Files:**

- Modify: `src/llm/gui/static/index.html` (header tools, ~28)
- Modify: `src/llm/gui/static/app.js` (`els` ~25, `state.draft` ~54, header update ~595-605, `toggleWeb` ~673, settings dialog save ~727, listeners ~780)
- Modify: `src/llm/gui/static/*.css` only if the chip needs anything beyond the existing `.chip`

**Interfaces:**

- Consumes: settings `depth` and `/api/state` `depths` (Task 6).

Behaviour:

- Add `<button type="button" class="chip" id="depth-toggle">` right after `#web-toggle`.
- It's hidden while Web is off.
- Its label is `Depth: Normal` (capitalised name).
- Clicking cycles quick → normal → research → quick through `changeSettings({ ...currentSettings(), depth: next })`, with errors shown via `flash` like `toggleWeb`.
- The tooltip comes from `state.info.depths`: `Normal: aims for 15 tool calls, at most 30`.
- `state.draft` gets `depth: "normal"`, and the settings dialog's `next` object carries `depth: currentSettings().depth` so saving the dialog doesn't reset it.

- [ ] **Step 1: Implement**, then `node --check src/llm/gui/static/app.js`. Expected: no output.

- [ ] **Step 2: Check it in Chrome.**
    - Start `uv run llm gui --port 8799 --no-open` in the background and open the printed link with the Chrome tools.
    - The chip is hidden with Web off and shows `Depth: Normal` with Web on.
    - Clicking cycles through the three depths, with the tooltip matching each.
    - Reloading keeps the chosen depth.
    - Saving the Settings dialog keeps it.
    - Stop the server afterwards.

- [ ] **Step 3: Run the checks.**

---

## Self-review notes

- **Spec coverage:**
    - depth table → Task 1
    - prompt and sub-agent limits → Task 1
    - count, soft nudge, hard limit → Task 2
    - searching check, events → Task 3
    - REPL and CLI → Task 4
    - evals → Task 5
    - GUI storage and API → Task 6
    - GUI chip → Task 7
    - docs → Tasks 2, 4 and 5
- **The spec leaves note wording to the builder.** The count format is pinned because the spec gives it.
- **Today's run as an eval task** is listed in the spec as optional, so it isn't planned here. Offer it after Task 3.
