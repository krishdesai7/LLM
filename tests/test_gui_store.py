"""Chats on disk: append-only JSONL, tolerant of damage."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from llm.chat import Message, ToolCall
from llm.gui.store import ChatNotFoundError, ChatStore, Settings, default_root

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

SETTINGS = Settings(model="fake/fake-1")


@pytest.fixture
def store(tmp_path: Path) -> ChatStore:
    return ChatStore(tmp_path / "chats")


def _call(call_id: str) -> ToolCall:
    return ToolCall(call_id, "web_search", '{"query":"x"}')


def test_round_trip(store: ChatStore) -> None:
    chat_id = store.create(Settings("fake/fake-1", "be brief", 0.5, True))
    sent = [
        Message("user", "hi"),
        Message("assistant", "", [_call("c1")], reasoning="hmm", reasoning_seconds=2.5),
        Message("tool", "result", tool_call_id="c1"),
        Message("assistant", "done", reasoning="again", reasoning_seconds=1.0),
    ]
    for message in sent:
        store.append_message(chat_id, message)
    loaded = store.load(chat_id)
    assert loaded.messages == sent
    assert loaded.settings == Settings("fake/fake-1", "be brief", 0.5, True)
    assert loaded.id == chat_id


def test_latest_settings_line_wins(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    store.set_settings(chat_id, Settings("fake/other", None, None, True))
    assert store.load(chat_id).settings == Settings("fake/other", None, None, True)


def test_settings_lines_are_appended_not_rewritten(
    store: ChatStore, tmp_path: Path
) -> None:
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "hi"))
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    before = path.read_bytes()
    store.set_settings(chat_id, Settings("fake/other"))
    assert path.read_bytes().startswith(before)


def test_truncated_last_line_ignored(store: ChatStore, tmp_path: Path) -> None:
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "hi"))
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "message", "role": "assis')
    assert [m.content for m in store.load(chat_id).messages] == ["hi"]


def test_dangling_tool_calls_dropped_on_load(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "hi"))
    store.append_message(chat_id, Message("assistant", "", [_call("c1")]))
    assert [m.role for m in store.load(chat_id).messages] == ["user"]


def test_complete_tool_run_is_kept(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    for message in (
        Message("user", "hi"),
        Message("assistant", "", [_call("c1")]),
        Message("tool", "r", tool_call_id="c1"),
        Message("assistant", "answer"),
    ):
        store.append_message(chat_id, message)
    assert len(store.load(chat_id).messages) == 4


def test_partial_tool_run_preserves_siblings(
    store: ChatStore,
) -> None:
    chat_id = store.create(SETTINGS)
    for message in (
        Message("user", "hi"),
        Message("assistant", "", [_call("c1"), _call("c2")]),
        Message("tool", "r", tool_call_id="c1"),
    ):
        store.append_message(chat_id, message)
    loaded = store.load(chat_id).messages
    assert loaded[-2].content == "r"
    assert loaded[-1].tool_call_id == "c2"
    assert "unknown" in loaded[-1].content


def test_summaries_newest_first_and_title_trimmed(
    store: ChatStore, tmp_path: Path
) -> None:
    older = store.create(SETTINGS)
    store.append_message(older, Message("user", "   hello\n\nworld  "))
    newer = store.create(SETTINGS)
    store.append_message(newer, Message("user", "x" * 100))
    root = tmp_path / "chats"
    os.utime(root / f"{older}.jsonl", (1_000, 1_000))
    os.utime(root / f"{newer}.jsonl", (2_000, 2_000))
    summaries = store.summaries()
    assert [s.id for s in summaries] == [newer, older]
    assert summaries[1].title == "hello world"
    assert summaries[0].title == "x" * 60 + "…"
    assert summaries[0].model == "fake/fake-1"


def test_summaries_skip_corrupt_and_foreign_files(
    store: ChatStore, tmp_path: Path
) -> None:
    good = store.create(SETTINGS)
    root = tmp_path / "chats"
    (root / "empty.jsonl").write_text("")
    (root / "garbage.jsonl").write_bytes(b"\xff\xfe\x00\x01")
    (root / "notes.txt").write_text("not a chat")
    (root / "headless.jsonl").write_text(
        '{"type": "message", "role": "user", "content": "x"}\n'
    )
    assert [s.id for s in store.summaries()] == [good]


@pytest.mark.parametrize("bad", ["../x", "a/b", "..\\x", "", "x.jsonl", "..", "a b"])
def test_ids_cannot_escape_root(store: ChatStore, bad: str) -> None:
    with pytest.raises(ChatNotFoundError):
        store.load(bad)
    with pytest.raises(ChatNotFoundError):
        store.append_message(bad, Message("user", "hi"))
    with pytest.raises(ChatNotFoundError):
        store.set_settings(bad, SETTINGS)
    with pytest.raises(ChatNotFoundError):
        store.delete(bad)


def test_delete_removes_file(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    store.delete(chat_id)
    assert store.summaries() == []
    with pytest.raises(ChatNotFoundError):
        store.load(chat_id)


def test_load_missing_raises_chat_not_found(store: ChatStore) -> None:
    with pytest.raises(ChatNotFoundError):
        store.load("20261018T101530-abcdef")


def test_default_root_honours_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_root() == tmp_path / "llm" / "chats"


def test_a_dangling_tool_run_in_the_middle_keeps_later_messages(
    store: ChatStore,
) -> None:
    """After a crash, the user resumes and keeps chatting; that must survive."""
    chat_id = store.create(SETTINGS)
    for message in (
        Message("user", "first"),
        Message("assistant", "", [_call("c1"), _call("c2")]),
        Message("tool", "r", tool_call_id="c1"),
        Message("user", "second"),
        Message("assistant", "reply"),
    ):
        store.append_message(chat_id, message)
    assert [(m.role, m.content) for m in store.load(chat_id).messages] == [
        ("user", "first"),
        ("assistant", ""),
        ("tool", "r"),
        (
            "tool",
            "Error: interrupted, outcome unknown. Inspect before retry.",
        ),
        ("user", "second"),
        ("assistant", "reply"),
    ]


def test_an_append_after_a_truncated_last_line_is_not_swallowed(
    store: ChatStore, tmp_path: Path
) -> None:
    """A crash mid-write leaves no newline; the next message must still load."""
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "first"))
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "message", "role": "assis')
    store.append_message(chat_id, Message("user", "after the crash"))
    assert [m.content for m in store.load(chat_id).messages] == [
        "first",
        "after the crash",
    ]


@pytest.mark.parametrize(
    "line",
    [
        '{"type": "message", "role": "user", "content": 5}',
        '{"type": "message", "role": "user", "content": ["x"]}',
        '{"type": "message", "role": "assistant", "content": "x", "reasoning": 3}',
        '{"type": "message", "role": "assistant", "reasoning_seconds": "a"}',
        '{"type": "message", "role": "tool", "content": "x", "tool_call_id": 7}',
        '{"type": "message", "role": "robot", "content": "x"}',
        '{"type": "message", "role": "assistant", "tool_calls": [{"id": 1}]}',
        '{"type": "message", "role": "assistant", "tool_calls": "nope"}',
        '{"type": "settings", "model": 5}',
        '{"type": "settings", "model": "fake/fake-1", "temperature": "hot"}',
        "[1, 2, 3]",
        '"just a string"',
        "null",
    ],
)
def test_wrongly_typed_lines_are_skipped_not_fatal(
    store: ChatStore, tmp_path: Path, line: str
) -> None:
    good = store.create(SETTINGS)
    store.append_message(good, Message("user", "fine"))
    path = tmp_path / "chats" / f"{good}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    assert [m.content for m in store.load(good).messages] == ["fine"]
    assert [s.id for s in store.summaries()] == [good]
    assert store.load(good).settings == SETTINGS


def test_a_null_content_message_does_not_break_listing(
    store: ChatStore, tmp_path: Path
) -> None:
    chat_id = store.create(SETTINGS)
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "message", "role": "user", "content": null}\n')
    [summary] = store.summaries()
    assert summary.title == "New chat"


@pytest.mark.parametrize("created", ["null", '"yesterday"', "[1]"])
def test_a_wrongly_typed_created_time_falls_back_to_the_file_time(
    store: ChatStore, tmp_path: Path, created: str
) -> None:
    root = tmp_path / "chats"
    root.mkdir()
    (root / "odd-meta.jsonl").write_text(
        f'{{"type": "meta", "id": "odd-meta", "created": {created}}}\n'
        '{"type": "settings", "model": "fake/fake-1"}\n'
        '{"type": "message", "role": "user", "content": "hi"}\n'
    )
    assert [s.id for s in store.summaries()] == ["odd-meta"]
    assert store.load("odd-meta").created > 0


def test_lone_surrogates_in_model_text_do_not_break_appends(store: ChatStore) -> None:
    """Providers can split an escaped emoji pair across chunks."""
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("assistant", "a\ud83db"))
    store.append_message(chat_id, Message("user", "still works"))
    assert [m.content for m in store.load(chat_id).messages] == [
        "a?b",
        "still works",
    ]


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The chat files read from disk, in order."""
    from llm.gui import store as store_module

    seen: list[str] = []
    real = store_module._parse

    def counting(path: Path) -> object:
        seen.append(path.stem)
        return real(path)

    monkeypatch.setattr(store_module, "_parse", counting)
    return seen


def test_unchanged_chats_are_not_reread_for_the_sidebar(
    store: ChatStore, parses: list[str]
) -> None:
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "hello"))
    first = store.summaries()
    parses.clear()
    assert store.summaries() == first
    assert parses == []


def test_only_the_changed_chat_is_reread(store: ChatStore, parses: list[str]) -> None:
    quiet = store.create(SETTINGS)
    busy = store.create(SETTINGS)
    store.summaries()
    store.append_message(busy, Message("user", "now with a title"))
    parses.clear()
    titles = {s.id: s.title for s in store.summaries()}
    assert parses == [busy]
    assert titles[busy] == "now with a title"
    assert titles[quiet] == "New chat"


def test_unusable_files_are_not_reread_either(
    store: ChatStore, tmp_path: Path, parses: list[str]
) -> None:
    good = store.create(SETTINGS)
    (tmp_path / "chats" / "garbage.jsonl").write_bytes(b"\xff\xfe\x00\x01")
    store.summaries()
    parses.clear()
    assert [s.id for s in store.summaries()] == [good]
    assert parses == []


def test_a_deleted_chat_leaves_the_sidebar_and_a_new_one_joins(
    store: ChatStore,
) -> None:
    gone = store.create(SETTINGS)
    store.summaries()
    store.delete(gone)
    fresh = store.create(SETTINGS)
    assert [s.id for s in store.summaries()] == [fresh]


def test_spent_lines_add_up_and_damaged_ones_are_skipped(
    store: ChatStore, tmp_path: Path
) -> None:
    chat_id = store.create(SETTINGS)
    assert store.load(chat_id).spent == 0
    store.add_spent(chat_id, 0.25)
    store.append_message(chat_id, Message("user", "hi"))
    store.add_spent(chat_id, 0.125)
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "spent", "amount": "lots"}\n{"type": "spent"}\n')
    loaded = store.load(chat_id)
    assert loaded.spent == pytest.approx(0.375)
    assert loaded.messages == [Message("user", "hi")]


def test_depth_round_trips(store: ChatStore) -> None:
    chat_id = store.create(Settings("fake/fake-1", depth="quick"))
    assert store.load(chat_id).settings.depth == "quick"
    store.set_settings(chat_id, Settings("fake/fake-1", depth="research"))
    assert store.load(chat_id).settings.depth == "research"


@pytest.mark.parametrize("line", ['"web": true', '"web": true, "depth": "deep"'])
def test_old_or_unknown_depths_load_as_normal(
    store: ChatStore, tmp_path: Path, line: str
) -> None:
    chat_id = store.create(SETTINGS)
    path = tmp_path / "chats" / f"{chat_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f'{{"type": "settings", "model": "fake/fake-1", {line}}}\n')
    settings = store.load(chat_id).settings
    assert (settings.web, settings.depth) == (True, "normal")


def test_partial_assistant_text_and_reasoning_survive_incomplete_tools(
    store: ChatStore,
) -> None:
    chat_id = store.create(SETTINGS)
    store.append_message(chat_id, Message("user", "hi"))
    store.append_message(
        chat_id,
        Message(
            "assistant",
            "Let me check that.",
            [_call("c1"), _call("c2")],
            reasoning="thinking hard",
            reasoning_seconds=1.5,
        ),
    )
    store.append_message(chat_id, Message("tool", "r1", tool_call_id="c1"))
    loaded = store.load(chat_id).messages
    assert loaded[1].reasoning == "thinking hard"
    assert loaded[1].content == "Let me check that."
    assert loaded[2].content == "r1"
    assert loaded[3].tool_call_id == "c2"


def test_leading_blank_lines_and_damaged_initial_settings_recover(
    store: ChatStore, tmp_path: Path
) -> None:
    root = tmp_path / "chats"
    root.mkdir()
    path = root / "recovered.jsonl"
    path.write_text(
        "\n\n"
        '{"type": "meta", "id": "recovered", "created": 10.0}\n'
        '{"type": "settings", "model": 123}\n'
        '{"type": "settings", "model": "fake/fake-1", "web": true}\n'
        '{"type": "message", "role": "user", "content": "hello"}\n',
        encoding="utf-8",
    )
    loaded = store.load("recovered")
    assert loaded.settings.model == "fake/fake-1"
    assert loaded.settings.web is True
    assert [m.content for m in loaded.messages] == ["hello"]


def test_concurrent_appends_stay_valid_jsonl(store: ChatStore) -> None:
    import threading

    chat_id = store.create(SETTINGS)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for j in range(10):
                store.append_message(chat_id, Message("user", f"msg-{idx}-{j}"))
        except Exception as exc:  # ruff: ignore[blind-except]
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert not errors
    assert len(store.load(chat_id).messages) == 40


def test_non_finite_values_are_rejected(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    with pytest.raises(ValueError, match="JSON compliant"):
        store.set_settings(chat_id, Settings("fake/fake-1", temperature=float("nan")))
    with pytest.raises(ValueError, match="finite"):
        store.add_spent(chat_id, float("inf"))


def test_create_retries_on_id_collision(
    store: ChatStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import llm.gui.store as store_mod

    tokens = iter(["aaaaaa", "aaaaaa", "bbbbbb"])
    monkeypatch.setattr(store_mod.secrets, "token_hex", lambda _n: next(tokens))
    monkeypatch.setattr(store_mod.time, "strftime", lambda _fmt: "20260101T000000")
    first = store.create(SETTINGS)
    second = store.create(SETTINGS)
    assert first != second
    assert second.endswith("bbbbbb")


def test_spent_of_uses_memory_cache_across_reads(
    store: ChatStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import llm.gui.store as store_mod

    parses = 0
    real_parse = store_mod._parse

    def counting_parse(path: Path) -> Any:
        nonlocal parses
        parses += 1
        return real_parse(path)

    monkeypatch.setattr(store_mod, "_parse", counting_parse)
    chat_id = store.create(SETTINGS)
    store.add_spent(chat_id, 0.25)
    assert store.spent_of(chat_id) == pytest.approx(0.25)
    assert store.spent_of(chat_id) == pytest.approx(0.25)
    assert store.summary(chat_id).model == "fake/fake-1"
    # summary() parses once at most for the unchanged file; spent_of never re-parsed.
    assert parses <= 1


def test_unicode_separators_inside_messages(store: ChatStore) -> None:
    chat_id = store.create(SETTINGS)
    message = Message("assistant", "a\u0085b\u2028c\u2029d")
    store.append_message(chat_id, message)
    assert store.load(chat_id).messages == [message]


def test_reused_ids_out_of_order_and_duplicate_batch(store: ChatStore) -> None:
    from llm.ledger import Ledger

    chat_id = store.create(SETTINGS)
    write = ToolCall("a", "record", '{"item":"X","status":"done"}')
    for message in [
        Message("assistant", "", [write, _call("b")]),
        Message("tool", "Error: b", tool_call_id="b"),
        Message("tool", "Recorded.", tool_call_id="a"),
        Message("assistant", "", [_call("a")]),
        Message("tool", "Error: a", tool_call_id="a"),
        Message("assistant", "", [_call("b"), _call("b")]),
        Message("tool", "ambiguous", tool_call_id="b"),
    ]:
        store.append_message(chat_id, message)
    saved = store.load(chat_id).messages
    assert len(saved) == 5
    assert saved[0].tool_calls[0].local_id == write.local_id
    assert Ledger.from_messages(saved).status_of("X") == "done"
