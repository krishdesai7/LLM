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

How much tool use a turn gets depends on its depth, which you pick per chat: the Depth chip next to Web in the GUI, `/depth` in the REPL, or `--depth` on the command line. The table is `DEPTHS` in `src/llm/depth.py`.

| Depth            | Soft limit | Hard limit | Sub-agents per turn |
| ---------------- | ---------- | ---------- | ------------------- |
| Quick            | 6          | 12         | none                |
| Normal (default) | 15         | 30         | 3                   |
| Research         | 50         | 100        | 8                   |

The system prompt states both limits and a line on what the depth asks for. After each tool batch the next request's system message includes a count, such as `[12 calls made · aim to answer by 15]`, so the limits never come as a surprise. The round that reaches the soft limit also tells the model it very likely has enough, and should answer unless something essential is missing (`SOFT_NUDGE` in `src/llm/chat.py`). At the hard limit, the model gets one more round with tools switched off, allowing a final synthesis attempt. A failed or truncated attempt is marked incomplete.

## Failures

When a fetch fails, the model is told what kind of failure it was and what to try instead, rather than being handed a raw HTTP error. Bot checks (Cloudflare, DataDome, Akamai and the like) count as blocks even when they arrive with a 200. Pages that only render with JavaScript are reported as such.

The tools also remember what they've run:

- Concurrent cold reads of the same normalized document share one acquisition. Offsets and find terms share its failure history too. A timeout, server failure or rate limit permits one retry. Other failures suppress that document for two minutes. A longer server delay extends the window.
- Rate limits pause requests to that host and port according to `Retry-After` (30 seconds by default). The harness returns immediately so the model can switch sources.
- Two distinct blocked paths pause new acquisitions from the site for two minutes. A cached page remains readable. Search backend outages also trigger a cooldown across query variations.
- These controls save network work. A refused tool call still consumes a turn budget slot.

## Keeping models on track

Models drift over a long run, so the loop works around the usual ways they go wrong:

- **Tool calls written as text.** Only native tool calls execute. An apparent standalone call can trigger one request to use the native interface. The leaked draft stays out of that request. Quoted examples and complete fenced code can remain in answers.
- **Damaged arguments** are repaired: fenced, wrapped in prose, with trailing commas, single-quoted, or JSON inside a string. A tool name like `functions.fetch_url` is matched to `fetch_url`. Errors that can't be repaired show the tool's parameters and an example call. An unknown tool name gets a suggestion of the closest real one.
- **No progress.** After three failed calls in a row, the next system message tells the model to change approach or move on.
- **Searching without reading.** After 8 searches in a row (`SEARCH_STREAK` in `src/llm/tools.py`) with no page read, page search or note in between, the next system message tells the model to read the most promising result it has or answer. A repeated call answered from memory doesn't count either way. Each sub-agent keeps its own count.
- **Fading instructions.** Every eight calls (`REMIND_EVERY`), the next system message restates the few rules that matter most, near the end of the context where the model is looking.

A turn where any of this happened ends with a count, for example `harness: 1 no-progress warning`, so you can see how much a model leaned on it. `session.last_events` holds the same counts.

## Context size

Old tool results are shortened in what's sent to the model. Counting back from the newest, about 120,000 characters of tool output (`RECENT_TOOL_CHARS`) are sent whole. Older results over 2,000 characters (`ELIDE_OVER`) become a one-line stub naming the call. The saved history keeps everything, and repeating a page read can recover the requested window from cache. Pages expire after an hour and may be evicted earlier.

## Research notes

Research notes are how findings outlive the pages. With `record`, the model first lists the items a question needs covered (every restaurant a thread names, say, several at once). It then records what it finds about each item, where it found it, and the item's status: to do, in progress, done or dead end. The model sees notes alongside the latest tool observation in a JSON envelope. Both fields are labelled untrusted. Harness reminders stay in the system message. This separation reduces ambiguity but cannot guarantee resistance to malicious page instructions. That keeps them in view on every round and in the final answer, and they carry over to follow-up questions:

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
- How many sub-agents a turn may start depends on its depth (`max_delegates` on `ChatSession`; 0 turns delegating off, as Quick does). Each gets a soft limit of 12 tool calls (`DELEGATE_SOFT_BUDGET`) and a hard limit of 20 (`delegate_budget`), and isn't told the chat's depth. Their tokens and harness counts are added to the turn's.
- Stopping a turn tells running sub-agents to stop at their next step.

## Reddit

Reddit turns away scripted requests with a JavaScript challenge, a login wall or a 403, so Reddit links take their own route. With `LLM_REDDIT_URL` pointing at a self-hosted [Redlib](https://github.com/Nachtalb/redlib) (Nachtalb's maintained fork; upstream is currently broken), threads come back in full as a comment tree, 25,000 characters at a time. Without it, or if Redlib is down, they fall back to Reddit's RSS feeds. The feeds allow about one page a minute and carry only some comments.

Redlib gets automatic startup when `LLM_REDDIT_URL` meets all of these conditions:

- It is a loopback address with a port.
- Nothing is answering at that address.
- `redlib` is on your `PATH`.

The first Reddit link of a session then starts Redlib (it's given up to 10 s to come up, `REDLIB_START_WAIT`), and it's stopped when the session ends. If Redlib is already running, say from another session or from a service you've set up, that instance is used instead.

Redlib reads Reddit by presenting itself as Reddit's own apps, which is against Reddit's terms. No account is involved, but expect it to break when Reddit changes something. The README covers [how to tell and how to rebuild it](../README.md#reddit).

### What the model is told

Redlib answers HTTP 404 for every failure, and Reddit refuses a mistyped thread ID with the same "Reddit refused this request" it gives a blocked Redlib. So when a page fails, `_redlib_failure` in `src/llm/reddit.py` passes on the message from Redlib's error page and loads `/r/popular` (`_PROBE_PATH`) as a check:

- If that loads, the link is probably wrong, and the model is told to search for the thread's current URL.
- If it doesn't, Reddit is out of reach. The model gets `GIVE_UP`: stop trying (no other Reddit URLs, public Redlib instances, archives or caches) and tell the user Reddit couldn't be read. The same goes when Redlib won't start and the feed is rate-limited. Before this, models spent a dozen tool calls hunting for public Redlib instances, which are nearly all blocked too.

### When Redlib breaks

Look for the error on Redlib's own page first: run it by hand (see the README) and open a subreddit. Then check the issues of whichever Redlib you run. Record each breakage here, newest first.

**December 2026: upstream dead, Nachtalb's fork works.** Upstream Redlib 0.36 and 0.40 (0.40 is the latest crates.io release, October 2026) got `403 Forbidden` from Reddit on every request, shown as "Failed to parse page JSON data: expected value at line 1 column 1". Upstream's tracking issue is [redlib-org/redlib#446](https://github.com/redlib-org/redlib/issues/446). [Nachtalb/redlib](https://github.com/Nachtalb/redlib) switched to Reddit's GraphQL API, the one its mobile apps use, and gives its TLS handshake a browser's fingerprint with BoringSSL. Built from git (`dev-e3deb34`, release 2026.1210.1) it read r/LocalLLaMA threads in full. The issue thread says the fork is to be merged upstream eventually, and that Reddit plans to require login for its API by about March 2027, which may end anonymous Redlib altogether. The fork takes the same `--address` and `--port` flags, so nothing here had to change. Notes from the switch:

- Redlib joins `--address` and `--port` as `address:port`, so an IPv6 loopback has to be passed as `[::1]`. Bare `::1` made Redlib exit on startup. `_LOCAL_HOSTS` now adds the brackets.
- A Redlib that dies on startup has its last line of output passed on (`_last_words`), so the reason reaches the model and the user.
- `cargo install redlib --locked` printed warnings about yanked crates (`serde 1.0.229`, `pin-project-lite 0.2.17`). They come from Redlib's lockfile and are harmless.

## Thinking models

Thinking models that need their earlier reasoning back get it, as `reasoning_content` on the assistant messages they wrote. How much they get depends on the model, because it's billed as input. Kimi K3, K3.1 Pro and K2.7 Code require it on every assistant message in the conversation. Other Kimi models need it only within the current turn's tool calls. Every other model gets none. The rules are in `reasoning_replay` on each provider in `src/llm/registry.py`.

## Why a client-side loop

Some providers also search on _their_ side: `web_search_options` on OpenAI, sonar models on Perplexity, `:online` on OpenRouter. That is a different mechanism, and each provider spells it differently. This client-side loop works the same way on every provider instead.
