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


def test_pick_model_handles_empty_ready_alias_custom_back_and_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = Registry(
        providers={"p": Provider("p", "MISSING_ENV_XYZ", "https://p.test/v1")},
        aliases={},
    )
    monkeypatch.delenv("MISSING_ENV_XYZ", raising=False)
    assert ui.pick_model(empty) is None

    monkeypatch.setenv("P_KEY", "k")
    p = Provider("p", "P_KEY", "https://p.test/v1", "Provider P")
    reg = Registry(providers={"p": p}, aliases={"fast": "p/fast-1"})
    monkeypatch.setattr(catalog, "list_models", lambda *_a, **_kw: ["m1"])

    source_picks = iter(["p/fast-1", ui._CUSTOM, p, p, None])
    provider_picks = iter([ui._BACK, None])
    monkeypatch.setattr(ui, "_pick_source", lambda _r: next(source_picks))
    monkeypatch.setattr(ui, "_select", lambda *_a, **_kw: next(provider_picks))
    monkeypatch.setattr(
        ui.questionary, "text", lambda *_a, **_kw: _Answer("  custom/x  ")
    )

    assert ui.pick_model(reg) == "p/fast-1"
    assert ui.pick_model(reg) == "custom/x"
    assert ui.pick_model(reg) is None


def test_search_status_and_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console

    monkeypatch.setenv("TAVILY_API_KEY", "tv-key")
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("LLM_SEARCH_BACKEND", "tavily")
    assert ui.search_status() == "searching via Tavily"

    monkeypatch.setenv("LLM_SEARCH_BACKEND", "brave")
    assert ui.search_status() == "Brave Search selected but not configured"

    monkeypatch.setenv("LLM_SEARCH_BACKEND", "nonexistent")
    assert "nonexistent" in ui.search_status()

    monkeypatch.setenv("LLM_SEARCH_BACKEND", "tavily")
    console = Console(theme=ui._THEME, width=120, record=True)
    console.print(ui.search_table())
    search_rendered = console.export_text()
    assert "←active" in search_rendered
    assert "TAVILY_API_KEY" in search_rendered
    assert "duckduckgo" in search_rendered

    p_ready = Provider("alpha", "ALPHA_KEY", "https://alpha.test/v1")
    p_missing = Provider("beta", "BETA_KEY", "https://beta.test/v1")
    monkeypatch.setenv("ALPHA_KEY", "ok")
    monkeypatch.delenv("BETA_KEY", raising=False)
    reg = Registry(providers={"beta": p_missing, "alpha": p_ready}, aliases={})

    table_console = Console(theme=ui._THEME, width=120, record=True)
    table_console.print(ui.providers_table(reg))
    prov_rendered = table_console.export_text()
    assert prov_rendered.index("alpha") < prov_rendered.index("beta")
    assert "✓" in prov_rendered
    assert "—" in prov_rendered
