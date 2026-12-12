import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const APP_JS = fs.readFileSync(
  path.join(ROOT, "src/llm/gui/static/app.js"),
  "utf8",
);

class FakeClassList {
  constructor(owner) {
    this.owner = owner;
    this.set = new Set();
  }
  add(...tokens) {
    for (const t of tokens) if (t) this.set.add(t);
  }
  remove(...tokens) {
    for (const t of tokens) this.set.delete(t);
  }
  toggle(token, force) {
    if (force === undefined) {
      if (this.set.has(token)) this.set.delete(token);
      else this.set.add(token);
      return this.set.has(token);
    }
    if (force) this.set.add(token);
    else this.set.delete(token);
    return Boolean(force);
  }
  contains(token) {
    return this.set.has(token);
  }
}

class FakeElement {
  constructor(tag, id = "") {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.children = [];
    this.parentElement = null;
    this.attrs = new Map();
    this.listeners = new Map();
    this.classList = new FakeClassList(this);
    this._className = "";
    this._textContent = "";
    this.value = "";
    this.hidden = false;
    this.open = false;
    this.disabled = false;
    this.options = [];
    this.dataset = {};
    this.style = { setProperty() {} };
    this.scrollHeight = 100;
    this.scrollTop = 0;
    this.clientHeight = 100;
    this.offsetHeight = 50;
  }
  get className() {
    return this._className;
  }
  set className(val) {
    this._className = String(val);
    this.classList.set = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return (
      this._textContent +
      this.children.map((child) => child.textContent).join("")
    );
  }
  set textContent(val) {
    this.children = [];
    this._textContent = val === undefined || val === null ? "" : String(val);
  }
  append(...nodes) {
    for (const node of nodes) {
      if (typeof node === "string") {
        this._textContent += node;
        continue;
      }
      if (node._isFragment) {
        const kids = [...node.children];
        node.children = [];
        this.append(...kids);
        continue;
      }
      node.parentElement = this;
      this.children.push(node);
      if (this.tagName === "SELECT" && node.tagName === "OPTION") {
        this.options.push(node);
      }
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.options = [];
    this._textContent = "";
    this.append(...nodes);
  }
  replaceWith(replacement) {
    if (!this.parentElement) return;
    const idx = this.parentElement.children.indexOf(this);
    if (idx !== -1) {
      replacement.parentElement = this.parentElement;
      this.parentElement.children.splice(idx, 1, replacement);
    }
  }
  remove() {
    if (!this.parentElement) return;
    this.parentElement.children = this.parentElement.children.filter(
      (c) => c !== this,
    );
    this.parentElement = null;
  }
  setAttribute(k, v) {
    this.attrs.set(k, String(v));
  }
  getAttribute(k) {
    return this.attrs.get(k) ?? null;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  focus() {}
  showModal() {
    this.open = true;
  }
  close() {
    this.open = false;
  }
  _matches(selector) {
    const parts = selector.split(/(?=\.)/).filter(Boolean);
    for (const part of parts) {
      if (part.startsWith(".")) {
        if (!this.classList.contains(part.slice(1))) return false;
      } else if (this.tagName.toLowerCase() !== part.toLowerCase()) {
        return false;
      }
    }
    return true;
  }
  _matchesSimple(selector) {
    const direct = selector.split(">").map((s) => s.trim());
    if (direct.length === 2) {
      return (
        this._matches(direct[1]) &&
        Boolean(this.parentElement?._matches(direct[0]))
      );
    }
    const parts = selector.trim().split(/\s+/);
    if (!this._matches(parts[parts.length - 1])) return false;
    let cur = this.parentElement;
    for (let i = parts.length - 2; i >= 0; i--) {
      while (cur && !cur._matches(parts[i])) cur = cur.parentElement;
      if (!cur) return false;
      cur = cur.parentElement;
    }
    return true;
  }
  querySelectorAll(selector) {
    const selectors = selector.split(",").map((s) => s.trim());
    const hits = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (selectors.some((sel) => child._matchesSimple(sel))) hits.push(child);
        walk(child);
      }
    };
    walk(this);
    return hits;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

function makeCtx(options = {}) {
  const elements = new Map();
  const getById = (id) => {
    if (!elements.has(id)) {
      const tag = id === "set-provider" || id === "depth-toggle" ? "select" : "div";
      elements.set(id, new FakeElement(tag, id));
    }
    return elements.get(id);
  };
  let nextRaf = 1;
  const scheduledRafs = new Map();
  const canceledRafs = [];
  const docEl = new FakeElement("html");
  const defaultState = {
    default_model: "",
    backend: "searching via DuckDuckGo",
    depths: [
      { name: "quick", soft: 6, hard: 12 },
      { name: "normal", soft: 15, hard: 30 },
      { name: "research", soft: 50, hard: 100 },
    ],
    profiles: {
      "kimi-k3": { spec: "moonshot/kimi-k3", fixed_sampling: true },
      "research": { spec: "moonshot/kimi-k3.1-pro", fixed_sampling: true },
    },
    providers: [
      { name: "openrouter", title: "OpenRouter", ready: true },
      { name: "anthropic", title: "Anthropic", ready: true },
      { name: "moonshot", title: "Moonshot", ready: true },
    ],
  };
  const routes = options.routes ?? {};
  async function fetchImpl(url, reqOptions = {}) {
    const key = `${reqOptions.method ?? "GET"} ${url}`;
    if (routes[key]) return routes[key](url, reqOptions);
    if (key === "GET /api/state") return jsonResp(defaultState);
    if (key === "GET /api/chats") return jsonResp([]);
    if (key === "GET /api/reddit") return jsonResp({ state: "unconfigured" });
    if (key === "POST /api/heartbeat") return jsonResp({});
    if (key.startsWith("GET /api/models/")) return jsonResp([]);
    return jsonResp({}, 404);
  }
  const ctx = vm.createContext({
    console,
    Date,
    Math,
    Map,
    Set,
    Error,
    Number,
    String,
    Boolean,
    JSON,
    TextDecoder,
    AbortController,
    ReadableStream,
    Uint8Array,
    crypto: { randomUUID: () => "uuid-1" },
    sessionStorage: { getItem: () => null, setItem() {} },
    localStorage: { getItem: () => null, setItem() {} },
    performance: { now: () => 1000 },
    navigator: { clipboard: { writeText: async () => {} } },
    setTimeout: () => 0,
    clearTimeout() {},
    setInterval: () => 0,
    requestAnimationFrame: (fn) => {
      const id = nextRaf++;
      scheduledRafs.set(id, fn);
      return id;
    },
    cancelAnimationFrame: (id) => {
      scheduledRafs.delete(id);
      canceledRafs.push(id);
    },
    matchMedia: () => ({ addEventListener() {} }),
    ResizeObserver: class {
      observe() {}
    },
    fetch: fetchImpl,
    document: {
      hidden: false,
      documentElement: docEl,
      getElementById: getById,
      createElement: (tag) => new FakeElement(tag),
      addEventListener() {},
    },
    marked: {
      setOptions() {},
      parse: (text) => String(text),
    },
    DOMPurify: {
      addHook() {},
      sanitize:
        options.sanitize ??
        ((html) => {
          const frag = new FakeElement("fragment");
          frag._isFragment = true;
          const p = new FakeElement("p");
          p.textContent = html;
          frag.append(p);
          return frag;
        }),
    },
  });
  vm.runInContext(APP_JS, ctx);
  ctx.__canceled = canceledRafs;
  ctx.__scheduled = scheduledRafs;
  return vm.runInContext(
    "({ state, els, money, seconds, compact, describeResult, readEvents, Turn, groupOf, fillMarkdown, openChat, openSettings, saveSettings, changeSettings, newChat, send, getCanceledRafs: () => __canceled, getScheduledRafs: () => __scheduled })",
    ctx,
  );
}

function jsonResp(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? "OK" : "Error",
    json: async () => data,
  };
}

function sseBody(chunks) {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(enc.encode(chunk));
      controller.close();
    },
  });
}

test("formatting helpers cover money sign, seconds rounding, compact, describeResult, and groupOf", () => {
  const gui = makeCtx();
  assert.equal(gui.money(-1.5, "USD"), "-$1.50");
  assert.equal(gui.money(-0.1234, "USD"), "-$0.1234");
  assert.equal(gui.money(0.05, "CNY"), "¥0.0500");
  assert.equal(gui.money(2.5, "CNY"), "¥2.50");

  assert.equal(gui.seconds(0), "");
  assert.equal(gui.seconds(0.004), "");
  assert.equal(gui.seconds(0.5), "<1s");
  assert.equal(gui.seconds(12.6), "13s");

  assert.equal(gui.compact("hello\n\t  world"), "hello world");
  assert.equal(gui.compact("abcdef", 4), "abcd…");
  assert.equal(gui.describeResult("a\nb\nc"), "5 chars, 3 lines");
  assert.equal(gui.describeResult(""), "0 chars, 0 lines");

  const startOfToday = new Date().setHours(0, 0, 0, 0) / 1000;
  assert.equal(gui.groupOf(startOfToday + 10), "Today");
  assert.equal(gui.groupOf(startOfToday - 10), "Yesterday");
  assert.equal(gui.groupOf(startOfToday - 3 * 86400), "Last 7 days");
  assert.equal(gui.groupOf(startOfToday - 10 * 86400), "Older");
});

test("the canonical replacement keeps ordinary JSON preceding a recovered call", () => {
  const gui = makeCtx();
  const turn = new gui.Turn(new FakeElement("div"));
  const example = '{"example": 1}';
  turn.handle({ type: "text", text: example + '\nfetch_url({})' });
  turn.handle({ type: "notice", text: "recovered", replacement: example });
  assert.equal(turn.root.querySelectorAll(".answer").length, 1);
  assert.match(turn.root.querySelector(".answer").textContent, /example/);
});

test("readEvents parses split SSE frames and flushes trailing buffered event without final delimiter", async () => {
  const gui = makeCtx();
  const seen = [];
  const body = sseBody([
    ': keepalive\n\ndata: {"type":"text","text":"hel',
    'lo"}\r\n\r\ndata: {"type":"done","at":1.2',
    "}", // intentionally no trailing \n\n
  ]);
  const sawDone = await gui.readEvents(body, (ev) => seen.push(ev));
  assert.equal(sawDone, true);
  assert.deepEqual(seen, [
    { type: "text", text: "hello" },
    { type: "done", at: 1.2 },
  ]);
});

test("Turn handles thinking durations, raf cancellation, recovered notice cleanup, and delegate matching", () => {
  const gui = makeCtx();
  const parent = new FakeElement("div");
  const turn = new gui.Turn(parent);

  // Zero duration omits middot; positive server delta computes difference accurately.
  turn.handle({ type: "reasoning", text: "first", at: 10 });
  turn.handle({ type: "text", text: "ok", at: 10.001 });
  const think1 = turn.root.querySelector("details.think");
  assert.equal(think1.querySelector("summary").textContent, "Thinking");

  // Pending requestAnimationFrame is canceled when closeAnswer() runs.
  assert.equal(gui.getScheduledRafs().size, 1);
  turn.closeAnswer();
  assert.equal(gui.getCanceledRafs().length, 1);

  turn.handle({ type: "reasoning", text: "more", at: 20 });
  turn.handle({ type: "tool_call", text: 'delegate({"item": "Via Carota"})', call_id: "a", at: 23.4 });
  turn.handle({ type: "tool_call", text: 'delegate({"item": "Lilia"})', call_id: "b", at: 24.0 });
  turn.handle({ type: "tool_call", text: '[Via Carota] web_search({"query": "menu"})', call_id: "c", parent_call_id: "a", at: 24.5 });
  turn.handle({ type: "tool_result", call_id: "b", text: "[Lilia] Done." });
  turn.handle({ type: "tool_result", call_id: "a", text: "[Via Carota] Done." });

  const thinkSummaries = turn.root
    .querySelectorAll("details.think summary")
    .map((node) => node.textContent);
  assert.equal(thinkSummaries[1], "Thinking · 3s");

  const toolRows = turn.root.querySelectorAll(".tool");
  assert.match(toolRows[0].querySelector(".result").textContent, /\[Via Carota\] Done\./);
  assert.match(toolRows[1].querySelector(".result").textContent, /\[Lilia\] Done\./);
  assert.equal(toolRows[2].querySelector(".result"), null);

  // Notice for unrecoverable or empty recovered call removes the current raw streamed answer div.
  turn.handle({ type: "text", text: '{"name": "fetch_url"}', at: 25 });
  assert.equal(turn.root.querySelectorAll(".answer").length, 2);
  turn.handle({ type: "notice", text: "recovered 1 tool call from text", replacement: "" });
  assert.equal(turn.root.querySelectorAll(".answer").length, 1);
});

test("fillMarkdown wraps pre blocks in .codeblock with copy button and tables in .table-wrap", () => {
  const gui = makeCtx({
    sanitize() {
      const frag = new FakeElement("fragment");
      frag._isFragment = true;
      frag.append(new FakeElement("pre"), new FakeElement("table"));
      return frag;
    },
  });
  const target = new FakeElement("div");
  gui.fillMarkdown(target, "ignored");
  assert.ok(target.querySelector(".codeblock button.copy"));
  assert.ok(target.querySelector(".codeblock pre"));
  assert.ok(target.querySelector(".table-wrap table"));
});

test("openChat ignores stale out-of-order responses and settings preserve aliases/prefix IDs", async () => {
  let resolveA;
  let resolveB;
  const routes = {
    "GET /api/chats/a": () =>
      new Promise((resolve) => {
        resolveA = () =>
          resolve(
            jsonResp({
              id: "a",
              settings: { model: "anthropic/claude-1", system: null, temperature: null, web: false, depth: "normal" },
              running: false,
              messages: [{ role: "user", content: "Chat A" }],
            }),
          );
      }),
    "GET /api/chats/b": () =>
      new Promise((resolve) => {
        resolveB = () =>
          resolve(
            jsonResp({
              id: "b",
              settings: { model: "kimi-k3", system: null, temperature: null, web: false, depth: "normal" },
              running: false,
              messages: [{ role: "user", content: "Chat B", turn: { outcome: "interrupted" } }],
            }),
          );
      }),
    "PUT /api/chats/b/settings": () => jsonResp({}),
  };

  const gui = makeCtx({ routes });
  await new Promise((r) => setTimeout(r, 0));

  const pA = gui.openChat("a");
  const pB = gui.openChat("b");
  resolveB();
  await pB;
  resolveA();
  await pA;

  assert.equal(gui.state.chat.id, "b");
  assert.match(gui.els.column.textContent, /Chat B/);
  assert.match(gui.els.column.querySelector(".outcome").textContent, /interrupted/i);
  assert.doesNotMatch(gui.els.column.textContent, /Chat A/);

  // openSettings must not assign a provider prefix to prefix-resolved/alias specs like "kimi-k3".
  gui.openSettings();
  assert.equal(gui.els.provider.value, "");
  assert.equal(gui.els.modelInput.value, "kimi-k3");
  assert.equal(gui.els.temperature.disabled, true);
  gui.els.temperature.value = "0.15";
  await gui.saveSettings({ preventDefault() {} });
  assert.equal(gui.state.chat.settings.model, "kimi-k3");
  assert.equal(gui.state.chat.settings.temperature, null);
});

test("incomplete outcomes remain visible with work hidden", () => {
  const gui = makeCtx();
  const turn = new gui.Turn(new FakeElement("div"));
  turn.handle({ type: "text", text: "partial" });
  turn.handle({ type: "done", outcome: "cancelled" });
  assert.match(turn.root.querySelector(".outcome").textContent, /cancelled/i);
});

test("a ranked search result cannot be mistaken for a delegate report", () => {
  const gui = makeCtx();
  const turn = new gui.Turn(new FakeElement("div"));
  turn.handle({type:"tool_call", call_id:"a", text:"delegate(A)"});
  turn.handle({type:"tool_call", call_id:"b", text:"web_search({})"});
  turn.handle({type:"tool_result", call_id:"b", text:"[1] New article"});
  turn.handle({type:"tool_result", call_id:"a", text:"[A] Sub-agent report"});
  const rows = turn.root.querySelectorAll(".tool");
  assert.match(rows[0].querySelector(".result").textContent, /Sub-agent/);
  assert.match(rows[1].querySelector(".result").textContent, /New article/);
});

test("nested provider-local IDs and edits survive a late model list", async () => {
  let finish;
  const gui = makeCtx({ routes: {
    "GET /api/models/openrouter": () => new Promise((resolve) => {
      finish = () => resolve(jsonResp(["another"]));
    }),
  } });
  await new Promise((resolve) => setImmediate(resolve));
  const original = "openrouter/moonshotai/kimi-k3";
  gui.state.draft.model = original;
  gui.openSettings();
  assert.equal(gui.els.provider.value, "openrouter");
  assert.equal(gui.els.modelInput.value, "moonshotai/kimi-k3");
  gui.els.temperature.value = "0.15";
  await gui.saveSettings({ preventDefault() {} });
  assert.equal(gui.state.draft.model, original);
  assert.equal(gui.state.draft.temperature, 0.15);
  gui.openSettings();
  gui.els.modelInput.value = "moonshot/kimi-k3.1-pro";
  finish();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(gui.els.modelInput.value, "moonshot/kimi-k3.1-pro");
  await gui.saveSettings({ preventDefault() {} });
  assert.equal(gui.state.draft.model, "openrouter/moonshot/kimi-k3.1-pro");
});

test("a delayed PUT cannot overwrite another chat or send its prompt", async () => {
  let finish;
  const replies = [];
  const gui = makeCtx({ routes: {
    "PUT /api/chats/a/settings": () => new Promise((resolve) => {
      finish = () => resolve(jsonResp({}));
    }),
    "POST /api/chats/a/reply": () => { replies.push("a"); return jsonResp({}, 400); },
    "POST /api/chats/b/reply": () => { replies.push("b"); return jsonResp({}, 400); },
  } });
  await new Promise((resolve) => setImmediate(resolve));
  gui.state.chat = {id: "a", settings: {...gui.state.draft, model:"old"}};
  const saving = gui.changeSettings({...gui.state.draft, model: "changed"});
  gui.els.prompt.value = "question";
  const sending = gui.send();
  assert.deepEqual(replies, []);
  gui.newChat();
  gui.state.chat = {id: "b", settings: {...gui.state.draft, model:"keep"}};
  finish();
  await Promise.all([saving, sending]);
  assert.equal(gui.state.chat.settings.model, "keep");
  assert.deepEqual(replies, []);
});

test("leaving during first chat creation prevents a stale send", async () => {
  let finish;
  const gui = makeCtx({ routes: {
    "POST /api/chats": () => new Promise((resolve) => {
      finish = () => resolve(jsonResp({id: "stale"}));
    }),
  } });
  await new Promise((resolve) => setImmediate(resolve));
  gui.state.draft.model = "research";
  gui.openSettings();
  assert.equal(gui.els.temperature.disabled, true);
  gui.els.dialog.close();
  gui.els.prompt.value = "question";
  const sending = gui.send();
  gui.newChat();
  finish();
  await sending;
  assert.equal(gui.state.chat, null);
});
