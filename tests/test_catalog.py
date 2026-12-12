from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from llm import catalog
from llm.registry import Provider

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..\\x", "..", ".", ""])
def test_cache_file_rejects_unsafe_provider_names(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid provider name"):
        catalog._cache_file(bad)


def test_cache_writes_atomically_without_leaving_temp_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("FAKE_API_KEY", "sk-test")
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1")

    monkeypatch.setattr(catalog, "_fetch", lambda _p: ["model-a", "model-b"])
    assert catalog.list_models(provider) == ["model-a", "model-b"]

    files = list(catalog.cache_dir().iterdir())
    assert [p.name for p in files] == ["fake.json"]


def test_empty_model_lists_use_short_negative_ttl_and_refresh_bypasses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("FAKE_API_KEY", "sk-test")
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1")
    fetches = 0

    def fake_client(_provider: Provider, **_kwargs: Any) -> Any:
        nonlocal fetches
        fetches += 1
        items: list[Any] = (
            [] if fetches == 1 else [SimpleNamespace(id="models/recovered")]
        )
        return SimpleNamespace(models=SimpleNamespace(list=lambda: items))

    monkeypatch.setattr(catalog, "make_client", fake_client)

    # First call fails/returns empty and is negatively cached.
    assert catalog.list_models(provider) == []
    assert catalog.list_models(provider) == []
    assert fetches == 1

    # Aging the cache past NEGATIVE_CACHE_TTL_SECONDS triggers a fresh fetch.
    cache_path = catalog._cache_file("fake")
    expired = time.time() - catalog.NEGATIVE_CACHE_TTL_SECONDS - 5
    os.utime(cache_path, (expired, expired))
    assert catalog.list_models(provider) == ["recovered"]
    assert fetches == 2

    # Refresh bypasses any cached value immediately.
    assert catalog.list_models(provider, refresh=True) == ["recovered"]
    assert fetches == 3


def test_list_models_skips_unready_provider_without_fetching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1")
    monkeypatch.setattr(
        catalog,
        "_fetch",
        lambda _p: pytest.fail("_fetch should not run for unready provider"),
    )
    assert catalog.list_models(provider) == []


def test_fetch_normalises_deduplicates_filters_and_swallows_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1")
    monkeypatch.setenv("FAKE_API_KEY", "sk-test")

    page = [
        SimpleNamespace(id="models/gemini-b"),
        SimpleNamespace(id=""),
        SimpleNamespace(id=None),
        SimpleNamespace(id="alpha"),
        SimpleNamespace(id="models/alpha"),
    ]
    monkeypatch.setattr(
        catalog,
        "make_client",
        lambda *_a, **_kw: SimpleNamespace(models=SimpleNamespace(list=lambda: page)),
    )
    assert catalog._fetch(provider) == ["alpha", "gemini-b"]

    def failing(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(catalog, "make_client", failing)
    assert catalog._fetch(provider) == []


def test_corrupt_and_expired_caches_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("FAKE_API_KEY", "sk-test")
    provider = Provider("fake", "FAKE_API_KEY", "https://fake.test/v1")
    cache_path = catalog._cache_file("fake")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache_path.write_text("{broken json", encoding="utf-8")
    assert catalog._read_cache("fake", catalog.CACHE_TTL_SECONDS) is None

    cache_path.write_text('{"wrong": "type"}', encoding="utf-8")
    assert catalog._read_cache("fake", catalog.CACHE_TTL_SECONDS) is None

    cache_path.write_text("[1, 2]", encoding="utf-8")
    assert catalog._read_cache("fake", catalog.CACHE_TTL_SECONDS) is None

    fetches = 0

    def fake_fetch(_p: Provider) -> list[str]:
        nonlocal fetches
        fetches += 1
        return [f"m{fetches}"]

    monkeypatch.setattr(catalog, "_fetch", fake_fetch)
    assert catalog.list_models(provider) == ["m1"]
    assert catalog.list_models(provider) == ["m1"]
    assert fetches == 1

    expired = time.time() - catalog.CACHE_TTL_SECONDS - 5
    os.utime(cache_path, (expired, expired))
    assert catalog.list_models(provider) == ["m2"]
    assert fetches == 2


def test_clear_cache_handles_missing_dir_and_keeps_non_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert catalog.clear_cache() == 0

    d = catalog.cache_dir()
    d.mkdir(parents=True)
    (d / "openai.json").write_text("[]", encoding="utf-8")
    (d / "moonshot.json").write_text("[]", encoding="utf-8")
    (d / "keep.txt").write_text("hi", encoding="utf-8")

    assert catalog.clear_cache() == 2
    assert not (d / "openai.json").exists()
    assert not (d / "moonshot.json").exists()
    assert (d / "keep.txt").exists()
