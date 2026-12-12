<!-- markdownlint-disable no-inline-html -->

# llm

A chat CLI for OpenAI-compatible APIs. Name a model and the provider, API key and base URL are worked out from the name.

```shell
uv run llm chat -m kimi-k3 --web
```

That starts a chat with web search and page fetching turned on. Leave out `-m` to choose from a picker:

```shell
$ uv run llm
? Model  (Use arrow keys)
 » kimi   (moonshot/kimi-k2)
   ─────────────────────────
   Moonshot (Kimi)  ·  browse models
   DeepSeek         ·  browse models
   OpenAI           ·  browse models
   ─────────────────────────
   type a model id…

moonshot/kimi-k2 via https://api.moonshot.ai/v1
/help for commands · ctrl-d to quit

> what is the capital of France?
```

## Contents

- [Install](#install)
- [API keys](#api-keys)
- [Commands](#commands)
- [Choosing a model](#choosing-a-model)
- [Chat](#chat)
- [Web access](#web-access)
- [Chat GUI](#chat-gui)
- [Evals](#evals)
- [Config](#config)
- [Files](#files)

## Install

You need [uv](https://docs.astral.sh/uv/) 0.11.30 or later. The project targets Python 3.14 or later, which uv fetches if it's missing.

```shell
git clone <this repo> && cd llm
uv sync
uv run llm providers     # check which keys are visible
```

Every example below runs from the repository with `uv run llm …`.

## API keys

Each provider reads its key from one environment variable. `llm` doesn't read a `.env` file itself, so either export the keys in your shell or load them with a tool like mise or direnv.

```shell
export MOONSHOT_API_KEY=sk-...
export DEEPSEEK_API_KEY=sk-...
export OPENAI_API_KEY=sk-...
```

`llm providers` lists every provider with its variable, its base URL and whether the key is set. The local providers (`ollama`, `lmstudio`) need no key. For the full list, see [Built-in providers](#built-in-providers).

## Commands

```shell
uv run llm                      # pick a model, then chat (same as `llm chat`)
uv run llm chat -m kimi-k3      # skip the picker
uv run llm chat --web           # with web search and page fetching
uv run llm chat -m gpt-5 -s "answer in one sentence" -t 0.2
uv run llm ask "explain b-trees" -m deepseek-chat
cat main.py | uv run llm ask "review this" -m claude-sonnet-5
uv run llm ask --markdown "compare X and Y"   # render markdown when done
uv run llm ask --web "what changed in the latest uv release?"
uv run llm gui                  # chat in the browser
uv run llm init                 # write a starter config
```

| Command             | What it does                                                         |
| ------------------- | -------------------------------------------------------------------- |
| `chat`              | Interactive chat. This is the default when no command is given.      |
| `ask [PROMPT…]`     | One-shot prompt. Piped stdin is appended to the prompt.              |
| `gui`               | Browser chat on `127.0.0.1`. See [Chat GUI](#chat-gui).              |
| `models [PROVIDER]` | List the models each provider serves now (24 h cache).               |
| `providers`         | Providers, env vars, base URLs, key status, aliases and config path. |
| `resolve SPEC`      | Show how a model name maps to a provider, without sending a request. |
| `web [QUERY…]`      | Show the search backends, or run a search.                           |
| `fetch URL`         | Print a page as the model would see it.                              |
| `eval -m MODEL …`   | Run the research eval. See [Evals](#evals).                          |
| `init`              | Write a starter config file. Refuses to overwrite an existing one.   |
| `clear-cache`       | Drop the cached model lists.                                         |

Options:

| Option                    | Commands       | Meaning                                                     |
| ------------------------- | -------------- | ----------------------------------------------------------- |
| `-m, --model SPEC`        | chat, ask, gui | Alias, `provider/model` or known model id. Omit to pick.    |
| `-s, --system TEXT`       | chat, ask      | System prompt, added after the built-in preamble.           |
| `-t, --temperature N`     | chat, ask      | Sampling temperature.                                       |
| `--web / --no-web`        | chat, ask      | Let the model search and fetch pages. Default off.          |
| `--depth LEVEL`           | chat, ask      | Research depth with `--web`: quick, normal or research. Default normal. |
| `--markdown / --stream`   | chat, ask      | Render the reply as markdown once complete. Default stream. |
| `--no-reasoning`          | chat           | Hide streamed reasoning traces.                             |
| `--port N`                | gui            | Port on 127.0.0.1. Default 8765.                            |
| `--no-open`               | gui            | Print the link instead of opening a browser.                |
| `--refresh`               | models         | Bypass the 24 h cache.                                      |
| `--offset N`, `--chars N` | fetch          | Start position, and characters per part.                    |
| `--find TEXT`             | fetch          | Show matching passages, as `find_in_page` does.             |

`ask` without `-m` uses `default_model` from the config, and exits with an error if none is set. For `ask` (both streaming and `--markdown`), tool calls and notices go to stderr, so stdout carries only the answer.

## Choosing a model

A model spec resolves in this order:

1. An alias from your config, for example `kimi` → `moonshot/kimi-k2`.
2. An explicit pair, for example `groq/llama-3.3-70b`.
3. A known id prefix, for example `kimi-k3` → moonshot, `claude-*` → anthropic, `gpt-*`/`chatgpt*`/`o1`/`o3`/`o4` → openai, `deepseek*`, `grok*`, `glm-*`, `gemini-*`, `mistral*`, `sonar*`.

To check a spec without sending a request:

```shell
$ uv run llm resolve kimi-k3
kimi-k3 →
  provider  moonshot (Moonshot (Kimi))
  model     kimi-k3
  base_url  https://api.moonshot.ai/v1
  api_key   MOONSHOT_API_KEY (set)
```

No static model catalog is maintained: the picker lists what each provider returns from `GET /models`, cached for 24 hours. Only provider prefix hints and Moonshot's `reasoning_replay` model-id rules are built into `src/llm/registry.py`.

```shell
uv run llm models                # every provider you have a key for
uv run llm models moonshot       # just one
uv run llm models --refresh      # bypass the cache
```

## Chat

In-chat commands:

| Command                  | Effect                                                                |
| ------------------------ | --------------------------------------------------------------------- |
| `/model [spec]` (`/m`)   | Switch model, keeping the history. With no argument, open the picker. |
| `/system [text]`         | Show or set the system prompt.                                        |
| `/clear` (`/new`)        | Forget the conversation so far, including research notes.             |
| `/history`               | Replay the conversation (including tool calls).                       |
| `/save [path]`           | Write the transcript as markdown.                                     |
| `/web`                   | Toggle web search and page fetching.                                  |
| `/depth [level]`         | Show or set the research depth: quick, normal or research.            |
| `/markdown`              | Toggle rendered markdown or live streaming.                           |
| `/temp [N\|off]`         | Show, set, or unset (`off`/`default`) the sampling temperature.       |
| `/providers`             | Show which providers have keys.                                       |
| `/help` (`/?`)           | Show in-chat help.                                                    |
| `/exit` (`/quit`)        | Quit (<kbd>Ctrl</kbd>+<kbd>D</kbd> also quits).                       |

<kbd>Enter</kbd> sends. <kbd>Alt</kbd>+<kbd>Enter</kbd> (or <kbd>Esc</kbd> then <kbd>Enter</kbd>) inserts a newline. Typed input is remembered across sessions.

Every request starts with a short built-in preamble giving today's date, plus guidance on the search tools when web access is on. A `--system` or `/system` prompt is added after it and doesn't replace it. The text is `PREAMBLE`/`WEB_PREAMBLE` in `src/llm/chat.py`.

## Web access

With `--web` or `/web`, the model can call the tools `web_search`, `fetch_url`, `find_in_page`, `record` (research notes) and `inspect` (saved passages and work items). It can also call `delegate`, which runs sub-agents. Tool calls show as they run:

```text
> what changed in the latest uv release?
tool web_search({"query": "uv release notes latest"})
  ↳ [1] Releases · astral-sh/uv … (2140 chars, 31 lines)
tool fetch_url({"url": "https://github.com/astral-sh/uv/releases"})
  ↳ # Release 0.11.32 … (5980 chars, 112 lines)

The latest release is …
```

What to expect:

- How many tool calls a turn makes depends on its depth: Quick, Normal (the default) or Research. The parent and its workers share the tool allowance. The last model request is reserved for synthesis. See [the turn budget](docs/web-access.md#turn-budget).
- Pages are read 6,000 characters at a time (25,000 for Reddit threads). Responses are capped at 2 MB.
- `fetch_url` refuses non-public addresses (loopback, private ranges, link-local, cloud metadata), including on redirects.
- Two distinct blocked paths pause new fetches from that site for two minutes. Fetching and searching the same page share a retry budget.
- Only native tool calls execute. The turn summary counts interventions such as failed calls and no-progress warnings.

For how the loop, research notes and sub-agents work, see [docs/web-access.md](docs/web-access.md).

### Search backends

Each search backend is configured by one environment variable. The first backend that's configured wins. If none is, a keyless DuckDuckGo fallback is used, so search works out of the box.

| backend    | env var                | notes                          |
| ---------- | ---------------------- | ------------------------------ |
| brave      | `BRAVE_SEARCH_API_KEY` | preferred                      |
| tavily     | `TAVILY_API_KEY`       | built for LLM use              |
| exa        | `EXA_API_KEY`          |                                |
| searxng    | `SEARXNG_URL`          | self-hosted, no key            |
| duckduckgo | —                      | unofficial scrape, best-effort |

To choose a backend explicitly, set `LLM_SEARCH_BACKEND=<name>`, for example `LLM_SEARCH_BACKEND=exa`.

To check what the model will see without spending tokens:

```shell
uv run llm web                                  # active backend and Reddit route, and why
uv run llm web "query"                          # run a search
uv run llm fetch https://…                      # a page, as the model sees it
uv run llm fetch https://… --offset 6000        # the next part
uv run llm fetch https://… --find vegetarian    # what find_in_page returns
```

### Reddit

Reddit blocks scripted requests. Without setup, Reddit links fall back to RSS feeds, which allow about one page a minute and carry only some comments. For threaded comments with more metadata, point `LLM_REDDIT_URL` at a self-hosted Redlib.

Upstream [Redlib](https://github.com/redlib-org/redlib) can't read Reddit as of December 2026, release and `main` alike. Use [Nachtalb's fork](https://github.com/Nachtalb/redlib), which uses Reddit's newer API. The build needs `cmake` (for example, `uv tool install cmake`):

```shell
cargo install --git https://github.com/Nachtalb/redlib --locked
export LLM_REDDIT_URL=http://127.0.0.1:8089    # or http://[::1]:8089
```

You don't need to start Redlib yourself. If `LLM_REDDIT_URL` is a loopback address with a port and `redlib` is on your `PATH`, the first Reddit link of a session starts it, and it's stopped when the session ends. An instance that's already running at that address is used instead. `llm web` shows which route is active.

Redlib works by presenting itself as Reddit's own apps, which is against Reddit's terms. No account is involved, but it breaks when Reddit changes something. You'll know it has broken when Reddit links come back with "Redlib could not load … No other Reddit page loads either", or keep arriving with the "Redlib … is unreachable" note (meaning it failed to start). To check by hand, run `redlib --address '[::1]' --port 8089` and open `http://[::1]:8089/r/popular`. Rebuilding usually fixes it within a few days:

```shell
cargo install --git https://github.com/Nachtalb/redlib --locked --force
pkill redlib    # stop any old copy; the next session starts the new one
```

If that doesn't help, [docs/web-access.md](docs/web-access.md#when-redlib-breaks) records what worked the previous times. Until it's fixed, the model is told to report that Reddit can't be read instead of hunting for another way in.

## Chat GUI

```shell
uv run llm gui                                     # serves http://127.0.0.1:8765 and opens it
uv run llm gui -m kimi-k3 --port 9000 --no-open
```

The GUI uses the same engine as `llm chat` (models, web search, Reddit, the date preamble) in a browser tab:

- **Past chats** are in a sidebar, grouped by day. Click one to read it or continue it.
- **Thinking** appears as a collapsible block with its duration. Click a block to toggle it, or use the _Thinking_ button or <kbd>Alt</kbd>+<kbd>T</kbd> to toggle all of them.
- **Markdown** is rendered as it streams and sanitised before display, because model output can include text from fetched pages. Images and inline styles are stripped.
- **Replies keep running** when you switch to another chat, and the sidebar marks busy chats. _Stop_ cancels a reply. Closing the tab also cancels it, after about 15 seconds. Either way, the text that had already arrived is kept.
- **New objective** starts the next request with fresh model history and research notes. Leave it unchecked for follow-ups. Earlier turns stay in the transcript.
- **Saved observations** shows the exact text returned to the model, including worker reads. Click a reference in the answer to visit its source or expand this panel to check the saved version. An incomplete turn with observations offers **Prepare follow-up**, which fills the composer for review. Sending starts a new budget.
- **Settings** apply per chat. With a provider selected, enter its full local model ID, including any slashes. Use Auto / alias for an alias or a complete provider/model spec. The dialog shows the destination before saving.
- **Temperature** is disabled for direct Moonshot [Kimi K3](https://platform.kimi.ai/docs/guide/kimi-k3-quickstart) and [K3.1 Pro](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart) requests. The client omits fixed sampling parameters even for older chats. The Thinking button changes display only.
- **Cost:** for Moonshot, the header shows the chat's cost so far and the account balance. These figures are inferred from balance readings, so read the limitations in [docs/cost-tracking.md](docs/cost-tracking.md) before relying on them.

Each chat is saved as one append-only JSON Lines file. Cancelled, failed and truncated replies keep their partial text and show a warning even after reload. A crash can lose the current unsaved round. Completed tools survive a partially written batch. Missing outcomes are labelled unknown. A prompt without its closing record is marked interrupted. Older chats have no recorded outcomes.

The GUI listens on `127.0.0.1` only. The link `llm gui` prints carries a random token that changes on each launch. Requests without the token, from another origin, or for another hostname are refused. That protects you from other websites, but not from other processes on your machine.

## Evals

`llm eval` runs a suite of research tasks on each model you name and reports how each run went. Use it to compare models, or harness changes, on numbers rather than impressions:

```shell
uv run llm eval -m kimi-k3 -m openrouter/qwen/… -m openrouter/nvidia/…
uv run llm eval -m kimi-k3 --task teapot --runs 3
uv run llm eval -m kimi-k3 --no-delegate         # without sub-agents
uv run llm eval my-suite.toml -m kimi-k3         # your own tasks
```

Runs use the Normal depth unless you pass `--depth`: at most 30 tool calls and 3 sub-agents. Runs saved before depth existed had 60 calls and 8 sub-agents; `--depth research --budget 60` comes closest to that, though it adds a soft limit at 30. Each saved run records its depth and the limits it actually had.

| Option          | Meaning                                                                  |
| --------------- | ------------------------------------------------------------------------ |
| `-m, --model`   | Model to evaluate. Required; repeat it for more models.                  |
| `SUITE`         | A suite file. Default: `src/llm/evals/research.toml`.                    |
| `--task ID`     | Run only this task. Repeat it for more tasks.                            |
| `--runs N`      | Runs per task. Default 1.                                                |
| `--offline`     | Use only recorded pages and searches.                                    |
| `--record`      | Record every page and search afresh. Can't be combined with `--offline`. |
| `--no-delegate` | Run without sub-agents.                                                  |
| `--depth LEVEL` | Research depth: quick, normal or research. Default normal.               |
| `--budget N`    | Tool calls per task: the hard limit, with half as the soft limit. Overrides the depth's. |

The built-in suite's task ids are `python-releases`, `package-licenses`, `teapot`, `walrus`, `re-flags`, `database-licenses` and `nyc-italian-vegetarian`. Their checks are settled facts that take real agentic work to collect: fanning out over several sources, reading long pages, chasing one fact across two documents. Each check is a list of regular expressions, and a match for any of them in the final answer counts. `forbid` checks flag wrong claims. `nyc-italian-vegetarian`, the r/FoodNYC fan-out this harness was built for, has no checks because its right answer changes over time. Judge that task by how the run went and by reading its answer.

**The web is recorded.** Every page and search goes through a recording for each task. The first run of a task records what it reads. Later runs replay what's recorded and record anything new. That way, models visiting the same pages see the same thing, blocks and errors included, while a model that explores further still can.

Recordings live under a suite name with a 12-character content hash. After upgrading, copy older recordings into the matching directory only if you have checked that the suite and task IDs still describe the same requests. Version 1 files remain readable. New recordings preserve ordered transient failures and recovery. `--offline` freezes web retrieval only. Model requests can still incur charges.

See the [paired Moonshot pilot](docs/research-pilot.md) for a scored synthetic comparison and [run traces](docs/development.md#run-traces) for the event format.

Each run reports

- pattern hits and matches for forbidden patterns. A pattern alone cannot verify attribution or detect negation
- tool calls made and failed, and how often the harness had to step in
- sub-agents, and notes items finished out of the total
- tokens and time

Each model gets pattern hit rates (saved as `coverage`) over all tasks with checks and separately over those it answered. Incomplete replies count as zero coverage on checked tasks. A stopped worker can still lead to a valid parent answer. The saved JSON includes the parent outcome, worker outcomes, any incomplete draft, the graded answer and the transcript. The command prints the file's path.

## Config

`llm init` writes a starter config to `$XDG_CONFIG_HOME/llm/config.toml`, or to `~/.config/llm/config.toml` if `$XDG_CONFIG_HOME` is unset. Set `$LLM_CONFIG` to use another path.

```toml
default_model = "moonshot/kimi-k2"

[aliases]
kimi = "moonshot/kimi-k2"
r1 = "deepseek/deepseek-reasoner"

# any OpenAI-compatible endpoint — new, or overriding a built-in
[providers.internal]
env_var = "INTERNAL_API_KEY"
base_url = "https://llm.internal.example.com/v1"
label = "Internal"
# fallback_key = "local"                  # optional placeholder if no API key is needed
headers = { "X-Title" = "llm-cli" }       # optional extra request headers
# reasoning_replay = [["kimi-", "turn"]]  # optional: "all" or "turn" replay rules
```

Aliases appear at the top of the picker. Custom providers behave exactly like the built-ins, including live model listing.

### Built-in providers

| Provider     | Key variable                    |
| ------------ | ------------------------------- |
| `openai`     | `OPENAI_API_KEY`                |
| `anthropic`  | `ANTHROPIC_API_KEY`             |
| `google`     | `GEMINI_API_KEY`                |
| `moonshot`   | `MOONSHOT_API_KEY`              |
| `deepseek`   | `DEEPSEEK_API_KEY`              |
| `xai`        | `XAI_API_KEY`                   |
| `zai`        | `ZAI_API_KEY`                   |
| `mistral`    | `MISTRAL_API_KEY`               |
| `groq`       | `GROQ_API_KEY`                  |
| `cerebras`   | `CEREBRAS_API_KEY`              |
| `together`   | `TOGETHER_API_KEY`              |
| `fireworks`  | `FIREWORKS_API_KEY`             |
| `deepinfra`  | `DEEPINFRA_API_KEY`             |
| `perplexity` | `PERPLEXITY_API_KEY`            |
| `openrouter` | `OPENROUTER_API_KEY`            |
| `ollama`     | none needed (`localhost:11434`) |
| `lmstudio`   | none needed (`localhost:1234`)  |

`llm providers` shows each provider's base URL.

## Files

| What                | Where (default)                                                                   |
| ------------------- | --------------------------------------------------------------------------------- |
| Config              | `$XDG_CONFIG_HOME/llm/config.toml` (`~/.config/llm/…`), or `$LLM_CONFIG`          |
| Typed-input history | `$XDG_STATE_HOME/llm/history` (`~/.local/state/llm/history`)                      |
| GUI chats           | `$XDG_DATA_HOME/llm/chats/` (`~/.local/share/llm/chats/`)                         |
| Cost meter          | `$XDG_DATA_HOME/llm/chats/meter.json` (`~/.local/share/llm/chats/meter.json`)     |
| Eval recordings     | `$XDG_STATE_HOME/llm/evals/cassettes/<suite>-<hash>/` (`~/.local/state/llm/evals/…`)     |
| Eval results        | `$XDG_STATE_HOME/llm/evals/runs/` (`~/.local/state/llm/evals/runs/`)              |
| Model-list cache    | `$XDG_CACHE_HOME/llm/models/` (`~/.cache/llm/models/`)                            |

## More

- [docs/web-access.md](docs/web-access.md) explains the tool loop, research notes and sub-agents
- [Research recovery and scheduling](docs/research-workspace.md) covers evidence IDs, budgets, and the scripted worker comparison
- [docs/cost-tracking.md](docs/cost-tracking.md): how the GUI's cost meter works, and its limits
- [docs/development.md](docs/development.md): checks to run, and using `llm` as a Python library
