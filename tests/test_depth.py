from __future__ import annotations

from typing import Any

import pytest

from llm import depth
from llm.tools import web_toolbox


def test_the_table_matches_the_spec() -> None:
    rows = [(d.name, d.soft, d.hard, d.delegates) for d in depth.DEPTHS.values()]
    assert rows == [
        ("quick", 6, 12, 0),
        ("normal", 15, 30, 3),
        ("research", 50, 100, 8),
    ]


def test_parse_defaults_and_rejects() -> None:
    assert depth.parse(None) == "normal"
    assert depth.parse("Research") == "research"
    with pytest.raises(ValueError, match="quick, normal or research"):
        depth.parse("deep")


def test_apply_sets_every_budget(make_session: Any) -> None:
    session = make_session(tools=web_toolbox())
    depth.apply(session, "quick")
    budgets = (
        session.depth,
        session.soft_budget,
        session.tool_budget,
        session.max_delegates,
    )
    assert budgets == ("quick", 6, 12, 0)
    assert not session.delegating  # Quick offers no delegate tool, tools or not


def test_a_new_session_is_normal(make_session: Any) -> None:
    s = make_session()
    assert (s.depth, s.soft_budget, s.tool_budget, s.max_delegates) == (
        "normal",
        15,
        30,
        3,
    )


def test_the_prompt_states_both_limits_and_the_depth_line(make_session: Any) -> None:
    session = make_session(tools=web_toolbox())
    depth.apply(session, "research")
    prompt = session.system_prompt()
    assert "50" in prompt
    assert "100" in prompt
    assert depth.DEPTHS["research"].guidance in prompt
