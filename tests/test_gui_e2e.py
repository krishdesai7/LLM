"""Browser end-to-end tests for the Chat GUI (headless WebKit + opt-in Safari)."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest
from conftest import FakeChoice, FakeChunk, FakeClient, FakeDelta, FakeUsage, text_chunk
from granian.constants import Interfaces
from granian.server.embed import Server
from playwright.sync_api import Page, expect, sync_playwright

from llm.gui.app import create_app
from llm.gui.security import make_token
from llm.gui.store import ChatStore
from llm.registry import Provider, Registry

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return
        except OSError:
            time.sleep(0.02)
    msg = f"GUI test server did not start on port {port}"
    raise TimeoutError(msg)


def _gui_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Registry, ChatStore]:
    monkeypatch.setenv("FAKE_API_KEY", "test-key")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.delenv("LLM_REDDIT_URL", raising=False)
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1", "Fake AI")
    registry = Registry(
        providers={"fake": provider},
        aliases={"alias-one": "fake/fake-1"},
        default_model="fake/fake-1",
    )
    store = ChatStore(tmp_path / "chats")
    return registry, store


@contextmanager
def _serve_gui(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rounds: list[list[FakeChunk]],
    *,
    default_model: str = "fake/fake-1",
) -> Generator[tuple[str, str, FakeClient]]:
    registry, store = _gui_registry(monkeypatch, tmp_path)
    if default_model != registry.default_model:
        registry = Registry(
            providers=registry.providers,
            aliases=registry.aliases,
            default_model=default_model,
        )
    client = FakeClient(rounds)
    monkeypatch.setattr(Registry, "client_for", lambda _self, _ref, **_kw: client)
    port = _free_port()
    token = make_token()
    app = create_app(registry, store, token, port, reap_interval=0.2)
    server = Server(
        app,
        address="127.0.0.1",
        port=port,
        interface=Interfaces.ASGI,
        log_enabled=False,
    )

    def _run() -> None:
        asyncio.run(server.serve())

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    try:
        _wait_ready(port)
        yield f"http://127.0.0.1:{port}", token, client
    finally:
        server.stop()
        thread.join(timeout=5.0)


def test_webkit_auth_streaming_sanitization_settings_and_sidebar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    markdown_reply = (
        "Here is **bold** text and [a link](https://example.com).\n\n"
        '<img src=x onerror="window.__xss=1">'
        "<script>window.__xss=2</script>"
        '<p style="color:red">styled</p>'
        "<form><button>Submit</button></form>\n\n"
        "```python\nprint('hello')\n```\n\n"
        "| col1 | col2 |\n| --- | --- |\n| a | b |\n"
    )
    rounds = [
        [
            FakeChunk([FakeChoice(FakeDelta(reasoning_content="step one"))]),
            text_chunk(markdown_reply),
            FakeChunk(usage=FakeUsage(prompt_tokens=10, completion_tokens=20)),
        ],
        [
            text_chunk("Second chat reply."),
            FakeChunk(usage=FakeUsage(prompt_tokens=5, completion_tokens=5)),
        ],
    ]

    with (
        _serve_gui(monkeypatch, tmp_path, rounds) as (base_url, token, client),
        sync_playwright() as pw,
    ):
        browser = pw.webkit.launch(headless=True)
        try:
            # Unauthenticated request receives plain 403.
            anon_page: Page = browser.new_page()
            unauth = anon_page.goto(f"{base_url}/")
            assert unauth is not None
            assert unauth.status == 403
            anon_page.close()

            page: Page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on(
                "console",
                lambda msg: (
                    errors.append(msg.text)
                    if msg.type == "error" and "Content Security Policy" not in msg.text
                    else None
                ),
            )

            # Tokenised launch stores cookie and strips token from URL bar.
            page.goto(f"{base_url}/?token={token}")
            expect(page.locator("#model-label")).to_have_text("fake/fake-1")
            assert "?token=" not in page.url

            # Send a prompt and wait for streamed markdown + collapsible thinking.
            page.locator("#prompt").fill("Explain something")
            page.locator("#send").click()

            answer = page.locator(".turn .answer")
            expect(answer).to_contain_text("Here is bold text")
            expect(page.locator(".turn .usage")).to_contain_text("10 in / 20 out")

            # HTML/XSS elements and inline styles must be stripped by DOMPurify.
            assert page.evaluate("window.__xss") is None
            assert answer.locator("img, script, form, [style]").count() == 0

            # Links get target=_blank and rel=noopener noreferrer;
            # code blocks and tables get wrappers.
            link = answer.locator("a")
            expect(link).to_have_attribute("target", "_blank")
            expect(link).to_have_attribute("rel", "noopener noreferrer")
            expect(answer.locator(".codeblock button.copy")).to_have_text("Copy")
            expect(answer.locator(".table-wrap table")).to_be_visible()

            # Thinking toggle (button & Alt+T) expands and collapses thinking blocks.
            think = page.locator(".turn details.think")
            expect(think).not_to_have_attribute("open", "")
            page.locator("#thinking-toggle").click()
            expect(think).to_have_attribute("open", "")
            page.keyboard.press("Alt+t")
            expect(think).not_to_have_attribute("open", "")

            # Settings modal allows fine-grained temperature (0.15) & system prompt.
            page.locator("#settings-open").click()
            dialog = page.locator("dialog#settings")
            expect(dialog).to_be_visible()
            page.locator("#set-system").fill("Always be concise")
            page.locator("#set-temperature").fill("0.15")
            dialog.locator("button[type='submit']").click()
            expect(dialog).not_to_be_visible()

            # Web toggle reveals research depth selector.
            page.locator("#web-toggle").click()
            expect(page.locator("#web-toggle")).to_have_attribute(
                "aria-pressed", "true"
            )
            depth_select = page.locator("#depth-toggle")
            expect(depth_select).to_be_visible()
            depth_select.select_option("research")
            expect(depth_select).to_have_value("research")

            # Start a second chat, verify settings persisted on Chat 1.
            page.locator("#new-chat").click()
            page.locator("#prompt").fill("Second topic")
            page.locator("#send").click()
            expect(page.locator(".turn .answer")).to_contain_text("Second chat reply.")
            assert len(client.completions.calls) == 2

            chat1_btn = page.locator(
                "#chat-list .chat-open", has_text="Explain something"
            )
            expect(chat1_btn).to_be_visible()
            chat1_btn.click()
            expect(page.locator(".turn .answer")).to_contain_text("Here is bold text")
            expect(page.locator("#web-toggle")).to_have_attribute(
                "aria-pressed", "true"
            )
            expect(page.locator("#depth-toggle")).to_have_value("research")

            # Two-click sidebar delete removes Chat 1.
            chat1_item = page.locator(
                "#chat-list .chat-item", has_text="Explain something"
            )
            del_btn = chat1_item.locator("button.del")
            del_btn.click()
            expect(del_btn).to_have_text("Delete?")
            del_btn.click()
            expect(
                page.locator("#chat-list .chat-open", has_text="Explain something")
            ).to_have_count(0)

            assert errors == []
        finally:
            browser.close()


@pytest.mark.safari
def test_safari_smoke_chat_and_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Opt-in smoke test against real macOS Safari (``uv run pytest -m safari``)."""
    from selenium import webdriver
    from selenium.common.exceptions import WebDriverException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support.ui import WebDriverWait

    rounds = [
        [
            FakeChunk([FakeChoice(FakeDelta(reasoning_content="safari thought"))]),
            text_chunk('Safari reply <img src=x onerror="window.__xss=1"> **ok**.'),
            FakeChunk(usage=FakeUsage(prompt_tokens=4, completion_tokens=6)),
        ]
    ]
    with _serve_gui(monkeypatch, tmp_path, rounds) as (base_url, token, _client):
        try:
            driver = webdriver.Safari()
        except WebDriverException as exc:
            pytest.skip(f"safaridriver unavailable: {exc}")
        try:
            wait = WebDriverWait(driver, 10)
            driver.get(f"{base_url}/?token={token}")
            wait.until(
                lambda d: d.find_element(By.ID, "model-label").text == "fake/fake-1"
            )
            assert "?token=" not in driver.current_url

            prompt_box = driver.find_element(By.ID, "prompt")
            prompt_box.send_keys("Hello Safari")
            prompt_box.send_keys(Keys.RETURN)

            wait.until(lambda d: "Safari reply" in d.find_element(By.ID, "column").text)
            assert driver.execute_script("return window.__xss ?? null") is None
            assert len(driver.find_elements(By.CSS_SELECTOR, ".turn .answer img")) == 0

            # Use keyboard activation so safaridriver isn't tied to mouse focus.
            driver.find_element(By.ID, "settings-open").send_keys(Keys.SPACE)
            wait.until(
                lambda d: (
                    d.find_element(By.ID, "settings").get_attribute("open") is not None
                    and d.find_element(By.ID, "set-temperature").is_displayed()
                )
            )
            temp_input = driver.find_element(By.ID, "set-temperature")
            temp_input.clear()
            temp_input.send_keys("0.15")
            driver.find_element(
                By.CSS_SELECTOR, "#settings-form button[type='submit']"
            ).send_keys(Keys.SPACE)
            wait.until(
                lambda d: (
                    d.find_element(By.ID, "settings").get_attribute("open") is None
                )
            )
        finally:
            driver.quit()


def test_webkit_research_restart_and_fresh_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from conftest import tool_call_chunks

    from llm import web

    monkeypatch.setattr(web, "read", lambda _url: "saved notice <b>plain text</b>")
    rounds = [
        tool_call_chunks("fetch_url", '{"url":"https://archive.example"}'),
        [text_chunk("checked")],
        [text_chunk("fresh answer")],
    ]
    with (
        _serve_gui(monkeypatch, tmp_path, rounds) as (base, token, client),
        sync_playwright() as pw,
    ):
        browser = pw.webkit.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(f"{base}/?token={token}")
            expect(page.locator("#model-label")).to_have_text("fake/fake-1")
            page.locator("#web-toggle").click()
            page.locator("#prompt").fill("original objective")
            page.locator("#send").click()
            expect(page.locator(".evidence")).to_be_visible()
            page.locator(".evidence > summary").click()
            page.locator(".evidence details summary").click()
            expect(page.locator(".evidence .body")).to_contain_text("<b>plain text</b>")
            page.locator("#fresh").check()
            page.locator("#prompt").fill("unrelated")
            page.locator("#send").click()
            expect(page.locator(".answer").last).to_contain_text("fresh answer")
            assert "original objective" not in str(
                client.completions.calls[-1]["messages"]
            )
            expect(page.locator("#fresh")).not_to_be_checked()
            page.reload()
            page.locator("#chat-list button").first.click()
            expect(page.locator(".evidence")).to_be_visible()
        finally:
            browser.close()
