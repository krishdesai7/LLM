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
- **A check for searching that goes nowhere.** When several calls in a row turn up nothing new, the soft-limit nudge fires early, at any depth.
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
- **B. A soft limit, then a hard limit, plus a visible count.** This fixes the general problem, but not a spiral that starts well before the soft limit.
- **C. B, plus a check for calls that turn up nothing new.** ← **chosen.** It catches today's failure directly, at any depth, and it extends the existing failure check in `ToolBox` rather than adding a new system.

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

### Calls that turn up nothing new

Extend `ToolBox` (in `src/llm/tools.py`), which already tracks failures per turn, so it also tracks what each call turned up:

- **`web_search` is new** if any result URL hasn't appeared earlier in this turn, either in search results or as a fetched page.
- **`fetch_url` is new** if that URL, at that offset, hasn't been read earlier in this turn. Reading further into a long page counts as progress.
- **A failed call** counts as nothing new, and also feeds the existing failure check.
- **`find_in_page`, `record` and `delegate`** count either way: they don't add to the run, and they don't reset it. Searching a page already read, taking notes and handing off work are part of using what was found.

After **4** calls in a row with nothing new (`NOVELTY_AFTER`, the builder may tune it), a nudge is added to that result. It says what happened and works whether or not the model has found anything yet, since a run of empty searches can come before any useful find: "the last 4 calls turned up nothing you hadn't already seen. If you have enough, answer now. If not, try a genuinely different route, or answer and say what you couldn't find." (My call: the plain soft-limit wording would wrongly say "you very likely have enough" to a model that has found nothing.) Each further 4 adds it again.

The "seen" set belongs to the agent making the calls: the parent and each sub-agent keep their own, even though they share the page cache and the failure memory. A page a sub-agent read is new to the parent if the parent fetches it. (My call: otherwise a parent that delegated could get the nudge on its very first own call.) A new result resets the run. The nudge counts as an event (`"unproductive"` or similar) in `events`, so it shows in the end-of-turn notice and the eval reports alongside `stalled` and the others.

If the model already got the soft-limit nudge this turn, the novelty nudge still fires: they're separate signals. If both would fire on the same round, add one note, not two.

### Where the user picks it

- **GUI:** a chip next to Web that cycles Quick → Normal → Research, shown only while Web is on. The chat's `Settings` (`src/llm/gui/store.py`) gets `depth: "quick" | "normal" | "research"`, defaulting to `"normal"`. It's saved and changed the same way `web` is, so settings changed mid-chat apply from the next message. The header looks like this:

    ```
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

- The exact wording of the count, the soft-limit nudge, the novelty nudge and the per-depth prompt lines.
- Whether the depth table lives in its own module or in `chat.py`.
- How URLs are pulled out of `web_search` output for the novelty check, whether parsed from the formatted result or recorded by the search tool as it formats them. The second is likely cleaner.
- The sub-agent soft limit, and the soft limit used with an explicit `--budget` in evals.
- Tests for each piece, following the patterns in `tests/test_chat.py` and the tool tests.
