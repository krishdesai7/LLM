"""The research ledger: what the model has recorded, rebuilt from history."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from llm.chat import Message, ToolCall
from llm.ledger import FINDING_CHARS, Ledger

if TYPE_CHECKING:
    from typing import Any


def _ledger(*calls: dict[str, Any]) -> Ledger:
    ledger = Ledger()
    for args in calls:
        ledger.apply(args)
    return ledger


def test_an_item_starts_as_to_do() -> None:
    ledger = _ledger({"item": "Via Carota"})
    assert ledger.status_of("via carota") == "todo"


def test_several_items_can_be_added_at_once() -> None:
    ledger = _ledger({"items": ["Via Carota", "Rubirosa", "L'Artusi"]})
    assert ledger.names() == ["Via Carota", "Rubirosa", "L'Artusi"]


def test_recording_again_updates_the_item() -> None:
    ledger = _ledger(
        {"item": "Via Carota"},
        {
            "item": "via  carota",
            "status": "done",
            "finding": "Cacio e pepe is vegetarian.",
        },
    )
    assert ledger.names() == ["Via Carota"]
    assert ledger.status_of("Via Carota") == "done"


@pytest.mark.parametrize(
    ("given", "status"),
    [("In progress", "in_progress"), ("dead end", "dead_end"), ("completed", "done")],
)
def test_status_spellings_are_understood(given: str, status: str) -> None:
    assert _ledger({"item": "x", "status": given}).status_of("x") == status


def test_an_unknown_status_is_refused() -> None:
    with pytest.raises(ValueError, match="todo, in_progress, done, dead_end"):
        _ledger({"item": "x", "status": "maybe"})


def test_something_to_record_is_required() -> None:
    with pytest.raises(ValueError, match="item"):
        _ledger({"status": "done"})


def test_the_same_finding_is_kept_once() -> None:
    finding = {"item": "x", "finding": "vegetarian lasagna", "source": "https://a.com"}
    rendered = _ledger(finding, finding).render()
    assert rendered.count("vegetarian lasagna") == 1


def test_long_findings_are_clipped() -> None:
    rendered = _ledger({"item": "x", "finding": "y" * 5_000}).render()
    assert "y" * FINDING_CHARS not in rendered
    assert "y" * (FINDING_CHARS - 10) in rendered


def test_the_notes_show_status_findings_sources_and_what_is_open() -> None:
    rendered = _ledger(
        {"items": ["Via Carota", "Rubirosa", "L'Artusi"]},
        {
            "item": "Via Carota",
            "status": "done",
            "finding": "Cacio e pepe and the eggplant are vegetarian.",
            "source": "https://viacarota.com/menu",
        },
        {"item": "L'Artusi", "status": "dead_end", "finding": "Site blocks fetches."},
    ).render()
    assert "3 items" in rendered
    assert "Via Carota [done]" in rendered
    assert "eggplant are vegetarian. (https://viacarota.com/menu)" in rendered
    assert "L'Artusi [dead end]" in rendered
    assert "Still to do: Rubirosa" in rendered


def test_an_empty_ledger_renders_nothing() -> None:
    assert Ledger().render() == ""


def test_big_notes_are_compacted_but_keep_every_item() -> None:
    calls = [
        {
            "item": f"place {i}",
            "status": "done",
            "finding": f"finding {i}.{j} " + "z" * 300,
        }
        for i in range(20)
        for j in range(4)
    ]
    rendered = _ledger(*calls).render()
    assert len(rendered) < 12_000
    assert all(f"place {i} [done]" in rendered for i in range(20))
    assert "earlier" in rendered


# -- rebuilt from the conversation -------------------------------------------------


def _record(
    call_id: str, args: dict[str, Any] | str, result: str = "Recorded."
) -> list[Message]:
    arguments = args if isinstance(args, str) else json.dumps(args)
    call = ToolCall(call_id, "record", arguments)
    return [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", result, tool_call_id=call_id),
    ]


def test_the_ledger_is_rebuilt_from_record_calls() -> None:
    messages = [
        Message("user", "go"),
        *_record("a", {"items": ["Via Carota", "Rubirosa"]}),
        *_record("b", {"item": "Rubirosa", "status": "done"}),
    ]
    ledger = Ledger.from_messages(messages)
    assert ledger.status_of("Rubirosa") == "done"
    assert ledger.status_of("Via Carota") == "todo"


def test_failed_record_calls_are_left_out() -> None:
    messages = _record(
        "a", {"item": "x", "status": "maybe"}, result="Error: bad status"
    )
    assert not Ledger.from_messages(messages)


def test_repaired_arguments_and_name_variants_count() -> None:
    call = ToolCall("a", "functions.record", '```json\n{"item": "x",}\n```')
    messages = [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", "Recorded.", tool_call_id="a"),
    ]
    assert Ledger.from_messages(messages).names() == ["x"]


def test_other_tools_are_ignored() -> None:
    call = ToolCall("a", "fetch_url", '{"item": "x"}')
    messages = [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", "page", tool_call_id="a"),
    ]
    assert not Ledger.from_messages(messages)


def test_a_sub_agent_report_updates_its_item() -> None:
    call = ToolCall("d", "delegate", json.dumps({"task": "t", "item": "Lilia"}))
    report = (
        "Sub-agent report on 'Lilia' [status: dead_end] (7 tool calls):\n\n"
        "No menu online."
    )
    messages = [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", report, tool_call_id="d"),
    ]
    ledger = Ledger.from_messages(messages)
    assert ledger.status_of("Lilia") == "dead_end"
    assert "No menu online. (sub-agent)" in ledger.render()


def test_empty_status_and_non_string_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="status"):
        _ledger({"item": "x", "status": ""})
    with pytest.raises(ValueError, match="finding"):
        _ledger({"item": "x", "finding": ["a", "b"]})
    with pytest.raises(ValueError, match="source"):
        _ledger({"item": "x", "source": 123})


def test_readding_existing_items_reports_already_in_notes() -> None:
    ledger = _ledger({"items": ["Via Carota"]})
    reply = ledger.apply({"items": ["Via Carota"]})
    assert reply == "Recorded: already in notes."


def test_source_only_finding_has_clean_bullet() -> None:
    rendered = _ledger({"item": "x", "source": "https://a.com"}).render()
    assert "  - https://a.com\n" in rendered
    assert "  -  (" not in rendered


def test_extreme_overflow_stays_within_notes_budget() -> None:
    from llm.ledger import NOTES_CHARS

    calls = [
        {
            "item": f"item {i}",
            "status": "in_progress",
            "finding": f"long finding {i}.{j} " + "w" * 400,
        }
        for i in range(40)
        for j in range(2)
    ]
    rendered = _ledger(*calls).render()
    assert len(rendered) <= NOTES_CHARS


def test_from_report_skips_bare_heading_paragraph() -> None:
    call = ToolCall("d", "delegate", json.dumps({"task": "t", "item": "Lilia"}))
    report = (
        "Sub-agent report on 'Lilia' [status: done] (3 tool calls):\n\n"
        "### Summary\n\n"
        "Three vegetarian pastas on the dinner menu."
    )
    messages = [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", report, tool_call_id="d"),
    ]
    rendered = Ledger.from_messages(messages).render()
    assert "Three vegetarian pastas on the dinner menu." in rendered
    assert "### Summary" not in rendered
