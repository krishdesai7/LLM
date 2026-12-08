# Web access: how the tool loop works

How `--web` (and `/web`) behaves in detail. For setup and commands, see the
[README](../README.md#web-access).

Models have no network. What they _can_ do is ask for a tool call in a structured form. The client runs the tool and feeds the output back. The tools are `web_search`, `fetch_url`, `find_in_page` and `record`, plus `delegate` when sub-agents are enabled.

## Reading pages

Long pages come one part at a time: 6,000 characters, or 25,000 for a Reddit thread. Each part is cut at a line break and ends with the offset to read on from. `find_in_page` searches a page for words or a phrase ("vegetarian", "eggplant parm"). It returns the matching passages with their offsets, best matches first, so the model can jump to the part of a long menu or thread it needs. Each conversation keeps the pages it has read for an hour (`PAGE_TTL` in `src/llm/web.py`), so reading on or searching costs no new request.

Pages are requested with a browser's headers (a current Chrome User-Agent, `Accept`, `Accept-Language`), because many small sites turn away anything else. That won't get past serious bot checks, which come back as blocks (see below). APIs and Reddit's feeds still get the descriptive `llm-cli` agent.

### Address guard

`fetch_url` resolves the host and refuses anything that isn't a public address. Loopback, private ranges and link-local addresses (including the cloud metadata endpoint) are blocked, and every redirect hop is checked again. The model picks those URLs, often from a page it just read, so a prompt injected into that page shouldn't be able to aim the fetcher at your network. Responses are capped at 2 MB.

## Turn budget

A turn may make up to 60 tool calls (`TOOL_BUDGET` in `src/llm/chat.py`). That is enough to follow a thread out to each place it names. When 5 calls are left (`BUDGET_WARNING`), tool results start reminding the model to wrap up. Once the budget is spent, the model gets one more round with tools switched off, so the turn still ends in an answer.

## Failures

When a fetch fails, the model is told what kind of failure it was and what to try instead, rather than being handed a raw HTTP error. Bot checks (Cloudflare, DataDome, Akamai and the like) count as blocks even when they arrive with a 200. Pages that only render with JavaScript are reported as such.

The tools also remember what they've run:

- A call that already failed isn't run again, except for one retry after a timeout or server error.
- A repeat of a call that succeeded points back to the earlier result.
- A site that has blocked two requests (`HOST_BLOCK_LIMIT` in `src/llm/tools.py`) isn't fetched again in that conversation.

## Keeping models on track

Models drift over a long run, so the loop works around the usual ways they go wrong:

- **Tool calls written as text.** Sometimes a reply writes its call out instead of making it: as JSON at the end, in a code fence, as `fetch_url({...})`, or as Kimi, DeepSeek or Qwen tool-call tokens leaking through. The call is rewritten in history as a real call and run. If the attempt can't be read, the model is asked once to call the tool properly, so the turn doesn't end on it.
- **Damaged arguments** are repaired: fenced, wrapped in prose, with trailing commas, single-quoted, or JSON inside a string. A tool name like `functions.fetch_url` is matched to `fetch_url`. Errors that can't be repaired show the tool's parameters and an example call. An unknown tool name gets a suggestion of the closest real one.
- **No progress.** After three failed calls in a row, the result says so, lists them, and tells the model to change approach or move on.
- **Fading instructions.** Every eight calls (`REMIND_EVERY`), a tool result restates the few rules that matter most, near the end of the context where the model is looking.

A turn where any of this happened ends with a count, for example `harness: 2 tool calls recovered from text, 1 no-progress warning`, so you can see how much a model leaned on it. `session.last_events` holds the same counts.

## Context size

Old tool results are shortened in what's sent to the model. Counting back from the newest, about 120,000 characters of tool output (`RECENT_TOOL_CHARS`) are sent whole. Older results over 2,000 characters (`ELIDE_OVER`) become a one-line stub naming the call. The saved history keeps everything, and making the same call again returns the full result from memory without a new request.

## Research notes

Research notes are how findings outlive the pages. With `record`, the model first lists the items a question needs covered (every restaurant a thread names, say, several at once). It then records what it finds about each item, where it found it, and the item's status: to do, in progress, done or dead end. The notes are added to the end of every request, after the newest tool result. That keeps them in view on every round and in the final answer, and they carry over to follow-up questions:

```text
[Your research notes, from your record calls: 4 items (1 to do, 1 in progress, 1 done, 1 dead end).
- Via Carota [done]
  - Cacio e pepe and the eggplant are vegetarian. (https://viacarota.com/menu)
- Rubirosa [in progress]
- L'Artusi [dead end]
  - Own site and Yelp both block fetches; no menu found elsewhere.
- Lilia [to do]
Still to do: Rubirosa, Lilia.]
```

Nothing extra is stored. The notes are rebuilt from the `record` calls in the conversation, so they survive reopening a chat in the GUI, `/web` and `/model`, and `/clear` empties them. `/save` puts them at the end of the transcript. Past about 8,000 characters (`NOTES_CHARS` in `src/llm/ledger.py`), finished items show only their latest finding.

## Sub-agents

For many independent items that each need several calls, the model can hand an item to `delegate(task, item?)`. Each delegated task runs as a sub-agent: a fresh session on the same model, with the same tools and an empty history. It researches the one task and replies with a short report that ends in a status. The parent sees only the report, so its context grows by a paragraph per item rather than by every page each item took.

- Delegations in one reply run at the same time, at most four at once (`MAX_PARALLEL` in `src/llm/delegate.py`). Their tool calls show up prefixed with the item (`[Via Carota] fetch_url(…)`).
- Sub-agents share the parent's page cache and its memory of failed calls and blocking sites. They can't delegate further.
- When `item` is named, the report's status and summary go straight into the notes.
- A turn may start 8 sub-agents (`max_delegates` on `ChatSession`; 0 turns delegating off), each with 20 tool calls (`delegate_budget`). Their tokens and harness counts are added to the turn's.
- Stopping a turn tells running sub-agents to stop at their next step.

## Reddit

Reddit turns away scripted requests with a JavaScript challenge, a login wall or a 403, so Reddit links take their own route. With `LLM_REDDIT_URL` pointing at a self-hosted [Redlib](https://github.com/redlib-org/redlib), threads come back in full as a comment tree, 25,000 characters at a time. Without it, or if Redlib is down, they fall back to Reddit's RSS feeds. The feeds allow about one page a minute and carry only some comments.

Redlib gets automatic startup when `LLM_REDDIT_URL` meets all of these conditions:

- It is a loopback address with a port.
- Nothing is answering at that address.
- `redlib` is on your `PATH`.

The first Reddit link of a session then starts Redlib (it's given up to 10 s to come up, `REDLIB_START_WAIT`), and it's stopped when the session ends. If Redlib is already running, say from another session or from a service you've set up, that instance is used instead.

Redlib reads Reddit by presenting itself as Reddit's official app, which is against Reddit's terms. No account is involved, but expect it to break occasionally when Reddit changes something. The README covers [how to tell and how to fix it](../README.md#reddit).

## Thinking models

Thinking models that need their earlier reasoning back get it, as `reasoning_content` on the assistant messages they wrote. How much they get depends on the model, because it's billed as input. Kimi K3, K3.1 Pro and K2.7 Code require it on every assistant message in the conversation. Other Kimi models need it only within the current turn's tool calls. Every other model gets none. The rules are in `reasoning_replay` on each provider in `src/llm/registry.py`.

## Why a client-side loop

Some providers also search on _their_ side: `web_search_options` on OpenAI, sonar models on Perplexity, `:online` on OpenRouter. That is a different mechanism, and each provider spells it differently. This client-side loop works the same way on every provider instead.
