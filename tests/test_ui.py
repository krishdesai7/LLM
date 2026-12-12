from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llm import catalog, ui
from llm.registry import Provider, Registry

if TYPE_CHECKING:
    import pytest


class _Answer:
    def __init__(self, value: Any) -> None:
        self._value = value

    def ask(self) -> Any:
        return self._value


def test_pick_model_free_text_fallback_keeps_aliases_and_qualifies_bare_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    perplexity = Provider(
        "perplexity", "PERPLEXITY_API_KEY", "https://api.perplexity.ai", "Perplexity"
    )
    moonshot = Provider(
        "moonshot", "MOONSHOT_API_KEY", "https://api.moonshot.ai/v1", "Moonshot"
    )
    monkeypatch.setenv("PERPLEXITY_API_KEY", "p-key")
    registry = Registry(
        providers={"perplexity": perplexity, "moonshot": moonshot},
        aliases={"kimi": "moonshot/kimi-k2"},
    )
    monkeypatch.setattr(catalog, "list_models", lambda *_a, **_kw: [])

    picks = iter([perplexity, perplexity, perplexity])
    texts = iter(["kimi", "openai/gpt-4o", "sonar-pro"])
    monkeypatch.setattr(ui, "_pick_source", lambda _r: next(picks))
    monkeypatch.setattr(ui.questionary, "text", lambda *_a, **_kw: _Answer(next(texts)))

    assert ui.pick_model(registry) == "kimi"
    assert ui.pick_model(registry) == "openai/gpt-4o"
    assert ui.pick_model(registry) == "perplexity/sonar-pro"


def test_pick_model_list_selection_qualifies_slash_model_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter = Provider(
        "openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "OpenRouter"
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    registry = Registry(providers={"openrouter": openrouter}, aliases={})
    monkeypatch.setattr(
        catalog,
        "list_models",
        lambda *_a, **_kw: ["anthropic/claude-opus-5", "openrouter/custom"],
    )
    selections = iter(["anthropic/claude-opus-5", "openrouter/custom"])
    monkeypatch.setattr(ui, "_pick_source", lambda _r: openrouter)
    monkeypatch.setattr(ui, "_select", lambda *_a, **_kw: next(selections))

    assert ui.pick_model(registry) == "openrouter/anthropic/claude-opus-5"
    assert ui.pick_model(registry) == "openrouter/custom"


def test_select_fallback_keeps_use_shortcuts_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_select(_message: str, **kwargs: Any) -> _Answer:
        calls.append(kwargs)
        if "use_search_filter" in kwargs:
            raise TypeError("unexpected keyword argument 'use_search_filter'")
        return _Answer("picked")

    monkeypatch.setattr(ui.questionary, "select", fake_select)
    assert ui._select("Pick", [], searchable=True) == "picked"
    assert len(calls) == 2
    assert calls[1]["use_shortcuts"] is False
