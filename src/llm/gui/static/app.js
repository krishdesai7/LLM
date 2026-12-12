"use strict";

// The chat page. Plain JS, no build step. Talks to the JSON/SSE API in app.py.

// Identifies this page to the server's heartbeat. Kept per tab, so a reload is
// still the same page and its replies are not mistaken for abandoned ones.
const OWNER = (() => {
  try {
    const saved = sessionStorage.getItem("llm-owner");
    if (saved) return saved;
    const fresh = crypto.randomUUID();
    sessionStorage.setItem("llm-owner", fresh);
    return fresh;
  } catch {
    return crypto.randomUUID();
  }
})();
const $ = (id) => document.getElementById(id);

const els = {
  list: $("chat-list"),
  newChat: $("new-chat"),
  model: $("model-label"),
  cost: $("cost"),
  web: $("web-toggle"),
  depth: $("depth-toggle"),
  thinking: $("thinking-toggle"),
  settingsOpen: $("settings-open"),
  theme: $("theme-toggle"),
  flash: $("flash"),
  login: $("login-notice"),
  redlib: $("redlib-notice"),
  box: $("messages"),
  column: $("column"),
  composer: $("composer"),
  prompt: $("prompt"),
  send: $("send"),
  stop: $("stop"),
  dialog: $("settings"),
  form: $("settings-form"),
  provider: $("set-provider"),
  modelInput: $("set-model"),
  modelList: $("set-model-list"),
  system: $("set-system"),
  temperature: $("set-temperature"),
  sampling: $("set-sampling"),
  destination: $("set-destination"),
  save: $("set-save"),
  problem: $("set-problem"),
  cancel: $("set-cancel"),
};

const state = {
  info: null, // /api/state
  reddit: null, // /api/reddit: {state, base, message}
  chats: [], // sidebar summaries
  chat: null, // the open chat: {id, settings, running}; null for an unsaved new chat
  draft: { model: "", system: null, temperature: null, web: false, depth: "normal" }, // settings for a new chat
  turn: null, // Turn receiving live events for the open chat
  abort: null, // AbortController of the stream shown in this page
  sending: false, // a prompt is being sent but its stream hasn't started
  saving: null, // settings request that must finish before sending
  modelListToken: 0,
  modelEdited: false,
  editorToken: 0,
  openToken: 0, // invalidated on every chat switch/new chat so stale GETs cannot clobber the view
  armed: null, // chat id whose delete button has been clicked once
  costUntil: 0, // keep reading the balance until then (ms): billing lands minutes late
  showWork: loadShowWork(), // Thinking on: thinking, tool calls and narration all shown
};

function loadShowWork() {
  try { return localStorage.getItem("showWork") === "1"; } catch { return false; }
}

// Moonshot's balance drops minutes after a reply; keep asking this long after one.
const COST_WATCH_MS = 15 * 60 * 1000;

// -- markdown ---------------------------------------------------------------------

marked.setOptions({ gfm: true, breaks: false });

DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A") {
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  }
});

// Model output may contain text from fetched web pages. Anything that could load
// something remote (images, media, frames) or restyle the page is dropped.
const PURIFY = {
  FORBID_TAGS: ["img", "picture", "source", "video", "audio", "iframe", "form", "input", "button", "style", "link"],
  FORBID_ATTR: ["style", "srcset"],
};

// Fills `node` with the rendered text. Code blocks get a copy button and tables
// a scrolling wrapper; both are added after sanitizing (DOMPurify drops buttons).
function fillMarkdown(node, text) {
  const fragment = DOMPurify.sanitize(marked.parse(text), { ...PURIFY, RETURN_DOM_FRAGMENT: true });
  for (const pre of fragment.querySelectorAll("pre")) {
    const wrap = el("div", "codeblock");
    const copy = el("button", "copy", "Copy");
    copy.type = "button";
    pre.replaceWith(wrap);
    wrap.append(copy, pre);
  }
  for (const table of fragment.querySelectorAll("table")) {
    const wrap = el("div", "table-wrap");
    table.replaceWith(wrap);
    wrap.append(table);
  }
  node.replaceChildren(fragment);
}

async function copyCode(button) {
  const code = button.parentElement.querySelector("pre");
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = "Copied";
  } catch {
    button.textContent = "Couldn’t copy";
  }
  button.classList.add("copied");
  setTimeout(() => { button.textContent = "Copy"; button.classList.remove("copied"); }, 1500);
}

// -- small helpers ----------------------------------------------------------------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

async function request(method, path, body) {
  const response = await fetch(path, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await apiError(response);
  return response;
}

// The server's guard refuses every request once this page's login cookie is gone or stale,
// whatever the request was for, so say that once instead of letting each feature blame itself.
const LOGIN_LOST = "The server refused this page's login";

function loginLost() {
  els.login.textContent =
    "This page has lost its login, so the server refuses everything it asks. " +
    "Open the link that llm gui printed in the terminal again.";
  els.login.hidden = false;
}

async function apiError(response) {
  if (response.status === 403) {
    loginLost();
    return new ApiError(403, LOGIN_LOST);
  }
  let detail = `${response.status} ${response.statusText}`;
  try {
    const data = await response.json();
    if (data.detail) detail = data.detail;
  } catch {
    // keep the status line
  }
  return new ApiError(response.status, detail);
}

const getJSON = async (path) => (await request("GET", path)).json();

function flash(message) {
  els.flash.textContent = message;
  els.flash.hidden = !message;
  if (message) setTimeout(() => { if (els.flash.textContent === message) flash(""); }, 6000);
}

function seconds(value) {
  if (!value || value < 0.005) return "";
  return value < 1 ? "<1s" : `${Math.round(value)}s`;
}

function compact(text, limit = 90) {
  const flat = String(text).split(/\s+/).join(" ");
  return flat.length <= limit ? flat : `${flat.slice(0, limit)}…`;
}

function describeResult(content) {
  const lines = content ? content.split("\n").length : 0;
  return `${content.length} chars, ${lines} lines`;
}

// Keep following the bottom of the chat unless the reader has scrolled up.
function keepingPinned(change) {
  const box = els.box;
  const pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  change();
  if (pinned) box.scrollTop = box.scrollHeight;
}

// -- one assistant turn -------------------------------------------------------------

class Turn {
  constructor(parent) {
    this.root = el("div", "turn");
    // With Thinking off, the one line standing in for this turn's work.
    this.work = el("button", "work");
    this.work.type = "button";
    this.work.hidden = true;
    this.work.addEventListener("click", () => {
      this.root.classList.toggle("open");
      this.updateWork();
    });
    this.root.append(this.work);
    parent.append(this.root);
    this.think = null; // the thinking block still receiving text
    this.answer = null; // the answer segment still receiving text
    this.openCalls = new Map();
    this.calls = 0;
    this.running = true;
  }

  // Text followed by more work was narration ("Let me check…"), not the answer.
  markInterim() {
    for (const answer of this.root.querySelectorAll(".answer:not(.interim)")) answer.classList.add("interim");
  }

  updateWork() {
    const open = this.root.classList.contains("open");
    const steps = this.calls ? `${this.calls} tool call${this.calls === 1 ? "" : "s"}` : "thinking";
    this.work.hidden = !this.calls && !this.root.querySelector("details.think");
    this.work.textContent = open ? `Hide the work · ${steps}` : `${this.running ? "Working" : "Show the work"} · ${steps}`;
    this.work.setAttribute("aria-expanded", String(open));
  }

  handle(event) {
    switch (event.type) {
      case "reasoning": return this.reasoning(event.text, event.at);
      case "text": return this.text(event.text, event.at);
      case "tool_call": return this.toolCall(event.text, event.at, event.call_id);
      case "tool_result": return this.toolResult(event.text, event.call_id);
      case "notice": return this.notice(event.text, event.replacement);
      case "usage":
        return void this.root.append(el("div", "usage", `${event.prompt} in / ${event.completion} out`));
      case "error": return this.error(event.text, event.at);
      case "done": return this.finish(event.at, event);
    }
  }

  reasoning(text, at) {
    this.closeAnswer();
    if (!this.think) {
      this.markInterim();
      const details = el("details", "think");
      details.open = true;
      const summary = el("summary", "", "Thinking…");
      const body = el("div", "body");
      details.append(summary, body);
      this.root.append(details);
      this.think = {
        details,
        summary,
        body,
        started: performance.now(),
        startedAt: typeof at === "number" ? at : null,
      };
      this.updateWork();
    }
    this.think.body.textContent += text;
  }

  closeThinking(at) {
    const think = this.think;
    if (!think) return;
    const took = typeof at === "number" && typeof think.startedAt === "number"
      ? Math.max(0, at - think.startedAt)
      : (performance.now() - think.started) / 1000;
    const dur = seconds(took);
    think.summary.textContent = dur ? `Thinking · ${dur}` : "Thinking";
    think.details.open = state.showWork; // otherwise the answer is what you came for
    this.think = null;
  }

  text(text, at) {
    this.closeThinking(at);
    if (!this.answer) {
      this.answer = { div: el("div", "answer"), text: "", rafId: 0 };
      this.root.append(this.answer.div);
    }
    const answer = this.answer;
    answer.text += text;
    if (!answer.rafId) {
      answer.rafId = requestAnimationFrame(() => {
        answer.rafId = 0;
        keepingPinned(() => fillMarkdown(answer.div, answer.text));
      });
    }
  }

  cancelScheduledRender() {
    if (this.answer?.rafId) {
      cancelAnimationFrame(this.answer.rafId);
      this.answer.rafId = 0;
    }
  }

  closeAnswer() {
    if (!this.answer) return;
    this.cancelScheduledRender();
    fillMarkdown(this.answer.div, this.answer.text);
    this.answer = null;
  }

  notice(text, replacement) {
    if (typeof replacement === "string") {
      this.cancelScheduledRender();
      this.answer?.div.remove();
      this.answer = null;
      if (replacement) this.addAnswer(replacement);
    }
    this.root.append(el("div", "notice", text));
  }

  toolCall(text, at, id) {
    this.closeThinking(at);
    this.closeAnswer();
    this.markInterim();
    const row = el("div", "tool", text);
    this.root.append(row);
    if (id) this.openCalls.set(id, row);
    this.calls += 1;
    this.updateWork();
    return row;
  }

  toolResult(text, id) {
    const row = this.openCalls.get(id);
    if (!row) return;
    this.openCalls.delete(id);
    row.append(el("span", "result", `↳ ${text}`));
  }

  error(text, at) {
    this.closeThinking(at);
    this.closeAnswer();
    this.root.append(el("div", "error", text));
  }

  finish(at, terminal) {
    this.closeThinking(at);
    this.closeAnswer();
    this.running = false;
    this.updateWork();
    const saved = Object.values(terminal?.snapshots || {});
    if (saved.length) {
      const panel = el("details", "evidence");
      panel.append(el("summary", "", `Saved observations · ${saved.length} · ${terminal.used} tool calls`));
      for (const row of saved) {
        const item = el("details");
        const kind = row.tool === "web_search" ? "lead only" : "passage";
        item.append(el("summary", "", `${row.id} · ${kind} · ${row.target}`));
        item.append(el("div", "body", [row.observed, row.destination, row.locator, row.text].join("\n")));
        panel.append(item);
      }
      this.root.append(panel);
    }
    const outcome = terminal?.outcome;
    if (outcome && outcome !== "complete") {
      const labels = {
        cancelled: "Cancelled", failed: "Request failed", interrupted: "Interrupted",
        stopped: "Tool budget exhausted", length: "Output limit reached",
        eof: "Stream ended unexpectedly", filtered: "Filtered by provider",
        refused: "Model refused", empty: "Empty response", invalid: "Invalid response",
      };
      this.root.append(el("div", "outcome error", `${labels[outcome] || outcome} · Reply incomplete`));
      if (saved.length) {
        const resume = el("button", "chip", "Prepare follow-up");
        resume.type = "button";
        resume.title = "Continue the active objective in a new turn with a new budget";
        resume.addEventListener("click", () => {
          if (els.prompt.value.trim()) return els.prompt.focus();
          $("fresh").checked = false;
          els.prompt.value = "Continue the current objective. Inspect saved observations and unresolved work before repeating any requests. Reconcile conflicts and identify remaining gaps.";
          autosize();
          els.prompt.focus();
        });
        this.root.append(resume);
      }
    }
  }

  // For chats loaded from disk.
  addThinking(text, took) {
    this.markInterim();
    const details = el("details", "think");
    details.open = state.showWork;
    details.append(el("summary", "", took ? `Thinking · ${seconds(took)}` : "Thinking"), el("div", "body", text));
    this.root.append(details);
  }

  addAnswer(text) {
    const div = el("div", "answer");
    fillMarkdown(div, text);
    this.root.append(div);
  }
}

function renderMessages(messages) {
  els.column.replaceChildren();
  if (!messages.length) {
    const empty = el("div", "empty");
    empty.append(el("div", "eyebrow", currentSettings().model || "No model chosen"), el("h1", "", "What’s on your mind?"));
    els.column.append(empty);
    return;
  }
  let turn = null;
  let terminal = null;
  function finishTurn() {
    if (!terminal) return;
    turn ??= new Turn(els.column);
    turn.finish(undefined, terminal);
  }
  const calls = new Map(); // provider ID -> local ID within one batch
  for (const message of messages) {
    if (message.role === "user") {
      finishTurn();
      terminal = message.turn;
      if (terminal?.fresh) els.column.append(el("div", "notice", "New objective"));
      els.column.append(el("div", "user", message.content));
      turn = null;
    } else if (message.role === "assistant") {
      calls.clear();
      turn ??= new Turn(els.column);
      if (message.reasoning) turn.addThinking(message.reasoning, message.reasoning_seconds);
      if (message.content) turn.addAnswer(message.content); // streamed before its calls
      for (const call of message.tool_calls) {
        const id = call.local_id || call.id; // Older chats only stored provider IDs.
        calls.set(call.id, id);
        turn.toolCall(`${call.name}(${compact(call.arguments)})`, undefined, id);
      }
      turn.running = false;
      turn.updateWork();
    } else if (message.role === "tool") {
      turn?.toolResult(describeResult(message.content), calls.get(message.tool_call_id));
    }
  }
  finishTurn();
  els.box.scrollTop = els.box.scrollHeight;
}

// -- streaming ----------------------------------------------------------------------

async function readEvents(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let sawDone = false;
  const drain = (blocks) => {
    for (const block of blocks) {
      const data = block
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      const event = JSON.parse(data);
      if (event.type === "done") sawDone = true;
      onEvent(event);
    }
  };
  for (; ;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop();
    drain(blocks);
  }
  buffer += decoder.decode();
  if (buffer.trim()) drain(buffer.split(/\r?\n\r?\n/));
  return sawDone;
}

// Show a reply's events in the open chat. Leaving the chat only detaches this
// reader; the reply carries on server-side.
// `accepted` runs once the server has taken the request; `rejected(error)` runs instead if it
// never did (a 4xx/5xx, or no connection), so the caller can undo what it showed optimistically.
async function follow(path, body, { accepted = null, rejected = null } = {}) {
  const controller = new AbortController();
  state.abort = controller;
  const turn = state.turn;
  let started = false;
  setBusy(true);
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!response.ok) throw await apiError(response);
    started = true;
    if (accepted) accepted();
    const finished = await readEvents(response.body, (event) => keepingPinned(() => turn.handle(event)));
    if (!finished) keepingPinned(() => turn.error("Connection lost. The reply may still be running; reopen this chat to reattach."));
  } catch (error) {
    if (error.name === "AbortError") return null;
    if (error instanceof ApiError && path.endsWith("/attach") && error.status === 404) return error;
    if (!started && rejected) {
      rejected(error);
      return null;
    }
    keepingPinned(() => turn.error(error.message));
  } finally {
    if (state.abort === controller) {
      state.abort = null;
      setBusy(false);
      refreshChats();
      if (currentSettings().web) refreshReddit(); // a Reddit link may have started or lost it
      refreshCost();
      state.costUntil = Date.now() + COST_WATCH_MS;
    }
  }
  return null;
}

function detach() {
  const controller = state.abort;
  state.abort = null;
  if (controller) controller.abort();
  setBusy(false);
}

function setBusy(busy) {
  els.send.hidden = busy;
  els.stop.hidden = !busy;
}

// -- chats --------------------------------------------------------------------------

async function openChat(id) {
  const token = ++state.openToken;
  detach();
  if (state.saving && state.chat?.id === id) {
    await state.saving.catch(() => {}); // Always reload what made it to disk.
    if (state.openToken !== token) return;
  }
  let chat;
  try {
    chat = await getJSON(`/api/chats/${encodeURIComponent(id)}`);
  } catch (error) {
    if (state.openToken !== token) return;
    flash(error.message);
    return refreshChats();
  }
  if (state.openToken !== token) return;
  if ($("fresh")) $("fresh").checked = false;
  state.chat = { id: chat.id, settings: chat.settings, running: chat.running };
  state.draft = { ...state.draft, model: chat.settings.model };
  updateHeader();
  renderSidebar();
  refreshCost();
  state.costUntil = Date.now() + COST_WATCH_MS; // late billing from before a restart

  let messages = chat.messages;
  if (chat.running) {
    // The reply's own events are replayed from the start, so show only what
    // came before the prompt that started it.
    const lastUser = messages.map((m) => m.role).lastIndexOf("user");
    messages = messages.slice(0, lastUser + 1);
    if (lastUser >= 0) messages[lastUser] = { ...messages[lastUser], turn: null };
  }
  renderMessages(messages);
  state.turn = null;
  if (!chat.running) return;

  state.turn = new Turn(els.column);
  const missed = await follow(`/api/chats/${encodeURIComponent(id)}/attach`, { after: 0, owner: OWNER });
  if (missed && state.openToken === token) return openChat(id); // it finished in the meantime: show it from disk
}

function newChat() {
  state.openToken += 1;
  detach();
  state.chat = null;
  state.turn = null;
  renderMessages([]);
  updateHeader();
  els.cost.hidden = true;
  renderSidebar();
  els.prompt.focus();
}

async function createChat(token) {
  const settings = state.draft;
  if (!settings.model) {
    openSettings("Pick a model first.");
    throw new Error("no model");
  }
  const { id } = await (await request("POST", "/api/chats", settings)).json();
  if (state.openToken !== token) return;
  state.chat = { id, settings: { ...settings }, running: false };
}

async function send() {
  const prompt = els.prompt.value.trim();
  // `sending` covers the gap before follow() sets `abort`, so a second Enter can't start a second chat.
  if (!prompt || state.abort || state.sending) return;
  state.sending = true;
  try {
    await sendPrompt(prompt);
  } finally {
    state.sending = false;
  }
}

async function sendPrompt(prompt) {
  const view = state.openToken;
  try {
    if (state.saving) await state.saving;
    if (view !== state.openToken) return;
    const token = ++state.openToken;
    if (!state.chat) await createChat(token);
    if (token !== state.openToken) return;
  } catch (error) {
    if (error.message !== "no model") flash(error.message);
    return;
  }
  if (!els.column.querySelector(".user, .turn")) els.column.replaceChildren();
  const bubble = el("div", "user", prompt);
  els.column.append(bubble);
  const turn = new Turn(els.column);
  state.turn = turn;
  els.box.scrollTop = els.box.scrollHeight;
  await follow(`/api/chats/${encodeURIComponent(state.chat.id)}/reply`, { prompt, owner: OWNER, fresh: Boolean($("fresh")?.checked) }, {
    // The text stays in the box until the server has it, so a refusal loses nothing.
    accepted() {
      if (els.prompt.value.trim() === prompt) els.prompt.value = "";
      if ($("fresh")) $("fresh").checked = false;
      autosize();
    },
    rejected(error) {
      bubble.remove();
      turn.root.remove();
      if (state.turn === turn) state.turn = null;
      flash(error.message);
    },
  });
}

async function stop() {
  if (!state.chat) return;
  try {
    await request("POST", `/api/chats/${encodeURIComponent(state.chat.id)}/stop`);
  } catch (error) {
    // It can't be stopped from here, so at least stop showing it rather than leave Stop dead.
    const turn = state.turn;
    detach();
    const fate = error.status === 403
      ? "The server cancels it within 15 seconds, since this page can no longer check in."
      : "It may still be running on the server.";
    const note = `Couldn't stop this reply (${error.message}), so it is no longer shown here. ${fate}`;
    if (turn) keepingPinned(() => turn.error(note));
    else flash(note);
  }
}

// -- sidebar --------------------------------------------------------------------------

async function refreshChats() {
  try {
    state.chats = await getJSON("/api/chats");
  } catch {
    return;
  }
  renderSidebar();
}

function groupOf(updated) {
  const startOfToday = new Date().setHours(0, 0, 0, 0) / 1000;
  const day = 86400;
  if (updated >= startOfToday) return "Today";
  if (updated >= startOfToday - day) return "Yesterday";
  if (updated >= startOfToday - 7 * day) return "Last 7 days";
  return "Older";
}

function renderSidebar() {
  const groups = new Map();
  for (const chat of state.chats) {
    const name = groupOf(chat.updated);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(chat);
  }
  const nodes = [];
  for (const [name, chats] of groups) {
    nodes.push(el("h4", "", name));
    for (const chat of chats) nodes.push(chatItem(chat));
  }
  els.list.replaceChildren(...nodes);
}

function chatItem(chat) {
  const item = el("div", `chat-item${state.chat?.id === chat.id ? " on" : ""}`);
  const open = el("button", "chat-open");
  open.type = "button";
  open.append(el("span", "title", chat.title));
  if (chat.running) open.append(el("span", "busy", "●"));
  open.addEventListener("click", () => openChat(chat.id));
  const del = el("button", "del", state.armed === chat.id ? "Delete?" : "×");
  del.type = "button";
  del.title = "Delete this chat";
  del.setAttribute("aria-label", state.armed === chat.id ? `Confirm delete ${chat.title}` : `Delete ${chat.title}`);
  if (state.armed === chat.id) del.classList.add("armed");
  del.addEventListener("click", (event) => {
    event.stopPropagation();
    removeChat(chat.id);
  });
  item.append(open, del);
  return item;
}

async function removeChat(id) {
  if (state.armed !== id) {
    state.armed = id;
    renderSidebar();
    setTimeout(() => { if (state.armed === id) { state.armed = null; renderSidebar(); } }, 3000);
    return;
  }
  state.armed = null;
  try {
    await request("DELETE", `/api/chats/${encodeURIComponent(id)}`);
  } catch (error) {
    flash(error.message);
  }
  if (state.chat?.id === id) newChat();
  refreshChats();
}

// -- header and settings ---------------------------------------------------------------

const currentSettings = () => state.chat?.settings ?? state.draft;

function updateHeader() {
  const settings = currentSettings();
  els.model.textContent = settings.model || "Choose a model";
  els.web.textContent = "Web";
  els.web.setAttribute("aria-pressed", String(Boolean(settings.web)));
  els.web.title = [`Web search ${settings.web ? "on" : "off"}`, state.info?.backend, state.reddit?.message].filter(Boolean).join("\n");
  // Depth only matters while the model has tools.
  const depths = state.info?.depths ?? [];
  const depth = depths.find((d) => d.name === settings.depth) ?? depths[1];
  els.depth.hidden = !settings.web || !depth;
  if (depth) {
    if (els.depth.options.length !== depths.length) {
      els.depth.replaceChildren(...depths.map((d) => {
        const option = el("option", "", `Depth: ${capitalised(d.name)}`);
        option.value = d.name;
        option.title = describeDepth(d);
        return option;
      }));
    }
    els.depth.value = depth.name;
    els.depth.title = describeDepth(depth);
  }
  const eyebrow = els.column.querySelector(".empty .eyebrow");
  if (eyebrow) eyebrow.textContent = settings.model || "No model chosen";
  renderRedlibNotice();
}

// Redlib only matters when the model can fetch pages, so the notice shows only
// with web on. Not having Redlib configured at all is a choice, not a problem.
function renderRedlibNotice() {
  const reddit = state.reddit;
  let message = "";
  if (currentSettings().web && reddit?.state === "down") {
    message = `Redlib at ${reddit.base} isn't responding. Reddit links will come from Reddit's feeds, which carry only some of the comments.`;
  } else if (currentSettings().web && reddit?.state === "startable") {
    message = `Redlib at ${reddit.base} isn't running. It will be started on the first Reddit link.`;
  } else if (currentSettings().web && reddit?.state === "error") {
    message = reddit.message;
  }
  els.redlib.textContent = message;
  els.redlib.hidden = !message;
  els.redlib.classList.toggle("bad", reddit?.state === "down" || reddit?.state === "error");
}

async function refreshReddit() {
  try {
    state.reddit = await getJSON("/api/reddit");
  } catch (error) {
    // A lost login has its own notice; it says nothing about Redlib.
    state.reddit = error.status === 403
      ? null
      : { state: "error", base: null, message: `Could not check whether Redlib is running: ${error.message}` };
  }
  updateHeader();
}

async function changeSettings(next) {
  if (state.saving || (state.sending && !state.chat)) throw new Error("Wait for the current change to finish.");
  if (!state.chat) {
    state.draft = next;
    updateHeader();
    return;
  }
  const chat = state.chat;
  const controls = [els.depth, els.web, els.settingsOpen, els.model, els.save];
  for (const control of controls) control.disabled = true;
  state.saving = request("PUT", `/api/chats/${encodeURIComponent(chat.id)}/settings`, next);
  try {
    await state.saving;
  } finally {
    state.saving = null;
    for (const control of controls) control.disabled = false;
  }
  if (chat !== state.chat) return;
  chat.settings = next;
  state.draft = { ...state.draft, model: next.model };
  updateHeader();
  refreshCost(); // a different provider may not report a balance
}

// -- cost ---------------------------------------------------------------------------

// Shown only for chats whose provider reports an account balance (Moonshot).
async function refreshCost() {
  const id = state.chat?.id;
  if (!id) return;
  let cost;
  try {
    cost = await getJSON(`/api/chats/${encodeURIComponent(id)}/cost`);
  } catch {
    return; // keep the last figure
  }
  if (state.chat?.id !== id) return;
  els.cost.hidden = !cost.tracked;
  if (!cost.tracked) return;
  const balance = cost.balance === null ? "balance unavailable" : `balance ${money(cost.balance, cost.currency)}`;
  els.cost.textContent = `This chat ${money(cost.spent, cost.currency)} · ${balance}`;
}

function money(amount, currency) {
  const symbol = currency === "CNY" ? "¥" : "$";
  const sign = amount < 0 ? "-" : "";
  const abs = Math.abs(amount);
  return `${sign}${symbol}${abs.toFixed(abs < 1 ? 4 : 2)}`;
}

const capitalised = (name) => name[0].toUpperCase() + name.slice(1);
const describeDepth = (d) => `${capitalised(d.name)}: aims for ${d.soft} tool calls, at most ${d.hard}`;

async function chooseDepth() {
  try {
    await changeSettings({ ...currentSettings(), depth: els.depth.value });
  } catch (error) {
    flash(error.message);
    updateHeader(); // show the depth that is still in force
  }
}

async function toggleWeb() {
  try {
    await changeSettings({ ...currentSettings(), web: !currentSettings().web });
    if (currentSettings().web) refreshReddit();
  } catch (error) {
    flash(error.message);
  }
}

// Thinking on shows every turn's work with its thinking open; off leaves the
// answers and one "Show the work" line per turn.
function applyShowWork() {
  els.column.classList.toggle("quiet", !state.showWork);
  els.thinking.setAttribute("aria-pressed", String(state.showWork));
}

function toggleAllThinking() {
  state.showWork = !state.showWork;
  try { localStorage.setItem("showWork", state.showWork ? "1" : "0"); } catch { /* storage blocked */ }
  for (const turn of els.column.querySelectorAll(".turn.open")) turn.classList.remove("open");
  for (const block of els.column.querySelectorAll("details.think")) block.open = state.showWork;
  for (const work of els.column.querySelectorAll(".turn > .work")) {
    work.textContent = work.textContent.replace(/^Hide the work/, "Show the work");
    work.setAttribute("aria-expanded", "false");
  }
  applyShowWork();
}

function openSettings(problem) {
  state.editorToken = state.openToken;
  const settings = currentSettings();
  const [head, ...rest] = settings.model.split("/");
  const known = rest.length > 0 && state.info.providers.some((p) => p.name === head);
  const auto = el("option", "", "Auto / alias (no prefix)");
  auto.value = "";
  els.provider.replaceChildren(
    auto,
    ...state.info.providers.map((p) => {
      const option = el("option", "", p.ready ? p.title : `${p.title} (no key)`);
      option.value = p.name;
      return option;
    }),
  );
  if (known) els.provider.value = head;
  else if (!settings.model) els.provider.value = state.info.providers.find((p) => p.ready)?.name ?? "";
  else els.provider.value = "";
  const current = known ? rest.join("/") : settings.model;
  els.system.value = settings.system ?? "";
  els.temperature.value = String(settings.temperature ?? "");
  els.problem.hidden = !problem;
  els.problem.textContent = problem ?? "";
  loadModelOptions(current, { autoFill: !current });
  els.dialog.showModal();
}

function editedModel() {
  const typed = els.modelInput.value.trim();
  return typed && els.provider.value ? `${els.provider.value}/${typed}` : typed;
}

function showDestination() {
  const model = editedModel();
  const profile = state.info.profiles?.[model];
  const fixed = Boolean(profile?.fixed_sampling);
  els.destination.textContent = profile?.spec || model;
  els.temperature.disabled = fixed;
  if (fixed) els.temperature.value = "";
  els.sampling.textContent = fixed ? "· fixed at 1 by this endpoint" : "· blank for the provider default";
  els.modelInput.placeholder = els.provider.value ? "Model ID within provider" : "Alias or model spec";
}

async function loadModelOptions(current = "", { autoFill = false } = {}) {
  const token = ++state.modelListToken;
  const provider = els.provider.value;
  state.modelEdited = false;
  els.modelList.replaceChildren();
  els.modelInput.value = current;
  showDestination();
  if (!provider) return;
  let ids = [];
  try {
    ids = await getJSON(`/api/models/${encodeURIComponent(provider)}`);
  } catch {
    // keep the datalist empty
  }
  if (token !== state.modelListToken || els.provider.value !== provider) return;
  els.modelList.replaceChildren(...ids.map((id) => {
    const option = el("option");
    option.value = id;
    return option;
  }));
  if (autoFill && !state.modelEdited && !els.modelInput.value && ids.length) {
    els.modelInput.value = ids[0];
    showDestination();
  }
}

async function saveSettings(event) {
  event.preventDefault();
  if (state.editorToken !== state.openToken || state.saving) return;
  const editor = state.modelListToken;
  const model = editedModel();
  showDestination();
  const rawTemp = els.temperature.value.trim();
  const temperature = rawTemp === "" ? null : Number(rawTemp);
  if (temperature !== null && !Number.isFinite(temperature)) {
    els.problem.hidden = false;
    els.problem.textContent = "Temperature must be a finite number.";
    return;
  }
  const next = { model, system: els.system.value.trim() || null, temperature, web: currentSettings().web, depth: currentSettings().depth };
  if (!model) {
    els.problem.hidden = false;
    els.problem.textContent = "Enter a model.";
    return;
  }
  try {
    await changeSettings(next);
    if (editor === state.modelListToken) els.dialog.close();
  } catch (error) {
    if (editor !== state.modelListToken) return;
    els.problem.hidden = false;
    els.problem.textContent = error.message;
  }
}

// -- theme ------------------------------------------------------------------------------

// theme.js has already applied the saved or system theme before first paint.
function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* storage blocked */ }
}

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch { /* storage blocked */ }
  if (!saved) document.documentElement.dataset.theme = event.matches ? "dark" : "light";
});

// The composer floats over the bottom of the scroll; pad the scroll by its height
// so the last message can always be scrolled clear of it.
new ResizeObserver(() => {
  els.box.style.setProperty("--composer-h", `${els.composer.offsetHeight}px`);
}).observe(els.composer);

// -- input ------------------------------------------------------------------------------

function autosize() {
  els.prompt.style.height = "auto";
  els.prompt.style.height = `${Math.min(els.prompt.scrollHeight, 200)}px`;
}

els.prompt.addEventListener("input", autosize);
els.prompt.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing) return;
  if (event.shiftKey || event.altKey) return; // a newline
  event.preventDefault();
  send();
});
els.composer.addEventListener("submit", (event) => { event.preventDefault(); send(); });
els.stop.addEventListener("click", stop);
els.newChat.addEventListener("click", newChat);
els.web.addEventListener("click", toggleWeb);
els.depth.addEventListener("change", chooseDepth);
els.thinking.addEventListener("click", toggleAllThinking);
els.settingsOpen.addEventListener("click", () => openSettings());
els.theme.addEventListener("click", toggleTheme);
els.column.addEventListener("click", (event) => {
  const button = event.target.closest(".codeblock .copy");
  if (button) copyCode(button);
});
els.model.addEventListener("click", () => openSettings());
els.provider.addEventListener("change", () => loadModelOptions("", { autoFill: true }));
els.modelInput.addEventListener("input", () => {
  state.modelEdited = true;
  showDestination();
});
els.form.addEventListener("submit", saveSettings);
els.cancel.addEventListener("click", () => els.dialog.close());
document.addEventListener("keydown", (event) => {
  if (event.altKey && event.code === "KeyT") {
    event.preventDefault();
    toggleAllThinking();
  }
});

// -- start --------------------------------------------------------------------------------

function heartbeat() {
  request("POST", "/api/heartbeat", { owner: OWNER }).catch(() => { });
}

async function start() {
  state.info = await getJSON("/api/state");
  state.draft.model = state.info.default_model ?? "";
  applyShowWork();
  renderMessages([]);
  updateHeader();
  await refreshChats();
  refreshReddit();
  heartbeat();
  setInterval(heartbeat, 5000);
  setInterval(() => {
    if (state.abort || state.chats.some((chat) => chat.running)) refreshChats();
  }, 3000);
  setInterval(() => { if (currentSettings().web) refreshReddit(); }, 30000);
  // While a reply runs here, and for a while after, in a visible tab.
  setInterval(() => {
    if (!document.hidden && (state.abort || Date.now() < state.costUntil)) refreshCost();
  }, 15000);
  els.prompt.focus();
}

start().catch((error) => flash(`Could not reach the server: ${error.message}`));
