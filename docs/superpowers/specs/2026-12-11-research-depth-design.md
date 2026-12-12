# Research depth: tool budgets that fit the question

Status: draft for review · 2026-12-11

## Why

A turn with web tools can make up to 60 tool calls (`TOOL_BUDGET` in `src/llm/chat.py`), and nothing pushes the model to stop before the last 5. Questions differ a lot in how much searching they need. A quick lookup should take a few calls, and a deep research question may need dozens. One fixed limit is too loose for the first kind and too tight for the second.

What prompted this: asked for r/LocalLLaMA's views on Kimi K3, kimi-k2.6 had enough to answer after about 15 calls (the K3 thread in full, plus a summary page quoting the subreddit's comments). It then made about 25 more, re-searching for the exact URLs behind those quotes, until it was stopped by hand. None of those calls failed. They just kept returning the same pages, so the existing "No progress" check (3 failures in a row, in `src/llm/tools.py`) never fired.

The user picks the depth, the same way enterprise chat apps let them choose a quick answer or a research mode. The model still decides when it has enough. The depth only sets how far it may go, and when it gets told to wrap up.

## Goals

- A per-chat **depth**: Quick, Normal (default) or Research. It sets how many tool calls the model is expected to need and the most it may make.
- **A soft limit, then a hard limit.** At the soft limit, the model is told it very likely has enough and should answer unless something essential is missing. At the hard limit, tools switch off and it must answer. That second part is today's behaviour at `TOOL_BUDGET`.
- **A visible count.** The model can always see how many calls it has made and where the soft limit is, so it can plan around the limit rather than being stopped without warning.
- **A check for searching without reading.** After a run of searches with no page read in between, the model is told to read the most promising result or answer, at any depth.
- The same control in the GUI, the terminal REPL and the CLI. The evals runner can choose a depth too.

## Non-goals

- The model choosing its own depth, or asking to go deeper. The user decided against this: they pick the depth themselves.
- Budgets by cost or tokens. Call counts come first. A cost budget can come later, since the GUI already tracks spending.
- Tuning the numbers properly. The figures below are starting points, to be tuned with the evals runner afterwards.
- Changes to what the web tools themselves do.

## Anti-goals (failure even if it works)

- **A turn that ends without an answer.** Every limit ends in a reply written from what was found, which says what couldn't be verified. Never a silent stop.
- **Nudges so early or so frequent that the model answers before it has looked.** A Research question shouldn't turn into a Quick one.
- **A control that sends the wrong signal:** depth shown while Web is off, or a depth setting that seems to do nothing.

## Approaches considered

- **A. Depth only sets the hard limit.** This is the smallest change: the existing "N of 60 left" warning and final round do the rest. Rejected, because the model gets no push until it has nearly run out. Today's run would have spiralled to about call 25 of 30.
- **B. A soft limit, then a hard limit, plus a visible count.** This fixes the general problem. At Normal, the soft limit of 15 would have stepped in close to where today's run had enough (about call 17).
- **C. B, plus a check for calls that turn up nothing new.** This was chosen first, then dropped after a replay of today's 39 calls (`~/.local/share/llm/chats/20261211T200542-843b79.jsonl`). Every reworded search turned up a few unseen but irrelevant URLs, so it always looked like progress. Variations didn't fix it: "any new URL", "at least half new" and "at least 3 new" never fired, and "top result already seen" fired once, at call 7, before anything had been read. No signal that only counts calls can tell when the model has enough. That judgement is what the soft limit is for.
- **B plus a "searching without reading" check.** ← **chosen.** The extra check catches a real bad habit, searching over and over without opening anything, which happened twice today. The replay shows a limit of 6 firing at calls 6, 23 and 39, and a limit of 8 firing at about 8 and 25. It's a weak signal and doesn't claim the model is done, so its wording doesn't say so. The user chose to try it and revisit it if it doesn't help.

## The design

### Depth levels

| Depth            | Soft limit | Hard limit | Sub-agents per turn         |
| ---------------- | ---------- | ---------- | --------------------------- |
| Quick            | 6          | 12         | 0 (`delegate` not offered)  |
| Normal (default) | 15         | 30         | 3                           |
| Research         | 50         | 100        | 8 (today's `MAX_DELEGATES`) |

These live in one place: a small table, keyed by depth name, of soft limit, hard limit and sub-agent count. A new module (`src/llm/depth.py`) or a section of `chat.py` will do. `ChatSession` gets a `soft_budget` next to `tool_budget`, which stays the hard limit. Callers set `tool_budget`, `soft_budget` and `max_delegates` from the chosen depth.

The default moves from 60 to Normal's 30. Existing chats, saved without a depth, open as Normal. Research raises the hard limit to 100, above today's 60.

Sub-agents keep their own separate allowance of `DELEGATE_BUDGET` (20). Give them a soft limit too, of 12 (builder's call on the exact figure), so a sub-agent gets the same nudge.

### What the model is told

- **The system prompt** (`WEB_PREAMBLE`) states the depth's soft and hard limits in place of the single `{budget}`, with a line of guidance for each depth:
    - Quick: answer from a search or two, and a page if needed.
    - Normal: check what matters, then answer.
    - Research: be thorough, cover every part, and use sub-agents for independent items.
- **A running count on every tool round.** One short note is added to the last tool result of each round, where the existing reminder and budget notes go. Before the soft limit: `[12 calls made · aim to answer by 15]`. After it: `[17 calls made · past the soft limit of 15; tools stop at 30]`. This replaces the "N of 60 left" note. The final note at the hard limit stays as it is.
- **The soft-limit nudge**, added once when a round crosses the soft limit: you very likely have enough to answer; answer now from what you have, unless something essential to the question is still missing, and if so, get only that. The exact wording is the builder's call, in the style of the existing notes.
- **The reminder every 8 calls** (`REMIND_EVERY`) and **the failure check** stay as they are.

### Searching without reading

Extend `ToolBox` (in `src/llm/tools.py`), which already tracks failures per turn, with a count of searches since the last read:

- **`web_search`** adds one to the count, whether or not it found anything. A failed search also feeds the existing failure check.
- **A successful `fetch_url`, `find_in_page` or `record`** resets the count to zero. Reading a page, searching inside one and taking notes all mean the model is using what it found.
- **`delegate`** leaves the count alone.
- **A repeated call answered from memory**, like re-reading a shortened result the way `WEB_PREAMBLE` tells the model to, leaves the count alone too. (My call: the model shouldn't be nudged for following its instructions.)

After **8** searches in a row (`SEARCH_STREAK`, the builder may tune it), a note is added to that result: you've run 8 searches without reading a page. Read the most promising result you already have, or answer from what you've found and say what you couldn't find. Each further 8 adds it again. The note counts as an event (`"searching"` or similar) in `events`, so it shows in the end-of-turn notice and the eval reports alongside `stalled` and the others.

Each agent keeps its own count. The parent and each sub-agent count separately, even though they share the page cache and the failure memory.

If this note and the soft-limit nudge fall on the same round, add both: they say different things.

Sub-agents get no depth line in their system prompt. It states their own soft and hard limits instead (12 and 20), so a sub-agent of a Research chat isn't told to use sub-agents it doesn't have. (My call.)

### Where the user picks it

- **GUI:** a chip next to Web that cycles Quick → Normal → Research, shown only while Web is on. The chat's `Settings` (`src/llm/gui/store.py`) gets `depth: "quick" | "normal" | "research"`, defaulting to `"normal"`. It's saved and changed the same way `web` is, so settings changed mid-chat apply from the next message. The header looks like this:

    ```text
    [● Web] [Depth: Normal] [Thinking] [Settings] [◐]
    ```

    The chip's tooltip gives the limits for the current level, e.g. "Normal: aims for 15 tool calls, at most 30".

- **REPL:** `/depth [quick|normal|research]` sets it. With no argument, it shows the current depth and its limits. Add it to `/help`.
- **CLI:** `--depth quick|normal|research` on the commands that already take `--web`.
- **Evals:** `--depth` on the eval command, defaulting to Normal. An explicit `--budget` still sets the hard limit and overrides the depth's, with the soft limit at half of it (builder's call). Eval reports record the depth used.

## Constraints

- Every tool call must still get an answer, since the API rejects unanswered ones. Calls past the hard limit keep getting the existing "not run" answer.
- Notes go into tool results, never as extra user messages. That's how `REMINDER` and the budget notes already work, and it keeps history valid for every provider.
- Run the checks in `docs/development.md`, and update `docs/web-access.md` (and the README's mention of the budget, if it has one) to describe depth.

## What's left to the builder

- The exact wording of the count, the soft-limit nudge, the searching note and the per-depth prompt lines.
- Whether the depth table lives in its own module or in `chat.py`.
- How `ToolBox` tells a call answered from memory apart from a real one. It already logs those as `refused`.
- Whether today's run becomes an eval task, so changes to the check can be measured against the real failure.
- The sub-agent soft limit, and the soft limit used with an explicit `--budget` in evals.
- Tests for each piece, following the patterns in `tests/test_chat.py` and the tool tests.
