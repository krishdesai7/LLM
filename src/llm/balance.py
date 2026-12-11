"""Account balances, for providers whose API reports one.

Only Moonshot does, so far. See ``docs/cost-tracking.md`` for how the GUI turns
balance readings into a cost for each chat, and where that falls short.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx

if TYPE_CHECKING:
    from httpx._models import Response
    from ty_extensions import AlwaysFalsy  # pyrefly: ignore[missing-import]

    from .registry import Provider

__all__: list[str] = ["Balance", "read", "supports"]

#: Provider name -> balance path under its ``base_url``.
_PATHS: dict[str, str] = {"moonshot": "/users/me/balance"}
#: A balance check should never hold up a reply for long.
TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class Balance:
    available: float
    currency: str


def supports(provider: Provider) -> bool:
    return provider.name in _PATHS


def read(provider: Provider) -> Balance | None:
    """The account's available balance, or None if it cannot be had right now."""
    path: str | None = _PATHS.get(provider.name)
    key: str | None = provider.api_key()
    if path is None or key is None:
        return None
    url: str = provider.base_url.rstrip("/") + path
    try:
        response: Response = httpx.get(
            url, headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT
        )
        available: Any = response.json()["data"]["available_balance"]
    except httpx.HTTPError, ValueError, KeyError, TypeError:
        return None
    if response.is_error or not isinstance(available, int | float):
        return None
    # platform.kimi.com (api.moonshot.cn) bills in yuan, the global platform in dollars
    host: (str & ~AlwaysFalsy) | Literal[""] = urlparse(url).hostname or ""
    return Balance(
        available=float(available), currency="CNY" if host.endswith(".cn") else "USD"
    )
