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
