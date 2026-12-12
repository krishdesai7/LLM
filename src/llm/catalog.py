"""Live model discovery.

Model ids drift constantly, so nothing here is hardcoded: the list comes from
each provider's ``GET /models`` endpoint and is cached on disk so the picker
stays instant.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .registry import make_client

if TYPE_CHECKING:
    from typing import Any, Literal

    from openai import OpenAI
    from openai.pagination import SyncPage
    from openai.types.model import Model

    from .registry import Provider

__all__: list[str] = ["cache_dir", "clear_cache", "list_models"]

CACHE_TTL_SECONDS: Literal[86400] = 24 * 60 * 60
NEGATIVE_CACHE_TTL_SECONDS: Literal[300] = 5 * 60


def cache_dir() -> Path:
    base: str | None = os.environ.get(key="XDG_CACHE_HOME")
    root: Path = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "llm" / "models"


def list_models(
    provider: Provider,
    *,
    refresh: bool = False,
    ttl: float = CACHE_TTL_SECONDS,
) -> list[str]:
    """Model ids offered by ``provider``, newest cache first.

    Returns an empty list if the provider has no key, has no ``/models``
    endpoint, or is unreachable — callers fall back to free-text entry.
    """
    if not provider.is_ready():
        return []

    cached: list[str] | None = None if refresh else _read_cache(provider.name, ttl)
    if cached is not None:
        return cached

    models: list[str] = _fetch(provider)
    _write_cache(provider.name, models)
    return models


def clear_cache() -> int:
    """Delete every cached model list. Returns the number of files removed."""
    directory: Path = cache_dir()
    if not directory.is_dir():
        return 0
    removed = 0
    for path in directory.glob(pattern="*.json"):
        path.unlink(missing_ok=True)
        removed += 1
    return removed


def _fetch(provider: Provider) -> list[str]:
    try:
        client: OpenAI = make_client(provider, timeout=15.0, max_retries=0)
        page: SyncPage[Model] = client.models.list()
        ids: set[str] = {
            _normalise(model_id=model.id)
            for model in page
            if getattr(model, "id", None)
        }
    except Exception:  # ruff: ignore[blind-except] - discovery is best-effort by design
        return []
    return sorted(ids)


def _normalise(model_id: str) -> str:
    # Gemini's OpenAI-compatible endpoint returns "models/gemini-..." ids.
    return model_id.removeprefix("models/")


def _cache_file(provider_name: str) -> Path:
    if (
        not provider_name
        or provider_name in {".", ".."}
        or any(sep in provider_name for sep in ("/", "\\", "\0"))
    ):
        msg = f"invalid provider name for cache path: {provider_name!r}"
        raise ValueError(msg)
    directory = cache_dir()
    path = directory / f"{provider_name}.json"
    if not path.resolve().is_relative_to(directory.resolve()):
        msg = f"invalid provider name for cache path: {provider_name!r}"
        raise ValueError(msg)
    return path


def _read_cache(provider_name: str, ttl: float) -> list[str] | None:
    path: Path = _cache_file(provider_name)
    try:
        age: float = time.time() - path.stat().st_mtime
        data: Any = json.loads(s=path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not (isinstance(data, list) and all(isinstance(item, str) for item in data)):
        return None
    effective_ttl = ttl if data else min(ttl, NEGATIVE_CACHE_TTL_SECONDS)
    if age > effective_ttl:
        return None
    return data


def _write_cache(provider_name: str, models: list[str]) -> None:
    path: Path = _cache_file(provider_name)
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(models, handle)
            handle.flush()
        tmp_path.replace(path)
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)  # a cold cache is never fatal
