"""What each chat has cost, worked out from the account balance going down.

Providers like Moonshot report a balance but no price per request. So the
meter keeps the last balance it read for each provider and the chat that last
sent a reply on it; whenever a new reading is lower, the difference is charged
to that chat. Readings are taken when a reply starts (settling what the
previous chat owes before this one takes over) and whenever the page asks.

This is only right when one chat at a time is spending on the account, and
billing that lands after the page stops asking is caught at the next reading.
``docs/cost-tracking.md`` has the full list of caveats.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import balance
from .store import ChatNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..registry import Provider
    from .store import ChatStore

__all__ = ["BalanceMeter"]


@dataclass(slots=True)
class _Account:
    last: float | None = None  # the latest balance read
    owner: str | None = None  # the chat that drops in balance are charged to


class BalanceMeter:
    def __init__(
        self,
        store: ChatStore,
        read: Callable[[Provider], balance.Balance | None] | None = None,
    ) -> None:
        self._store = store
        self._read = read  # None: balance.read, looked up when needed
        self._accounts: dict[str, _Account] = {}
        # Held across the network read, so two readings can never both charge
        # the same drop.
        self._lock = threading.Lock()

    def switch(self, provider: Provider, chat_id: str) -> None:
        """``chat_id`` is about to spend: settle up, then charge it from now on."""
        with self._lock:
            self._settle(provider)
            self._accounts.setdefault(provider.name, _Account()).owner = chat_id

    def settle(self, provider: Provider) -> balance.Balance | None:
        """Read the balance, charging any drop since the last reading."""
        with self._lock:
            return self._settle(provider)

    def _settle(self, provider: Provider) -> balance.Balance | None:
        reading = (self._read or balance.read)(provider)
        if reading is None:
            return None
        account = self._accounts.setdefault(provider.name, _Account())
        if account.last is not None and account.owner is not None:
            drop = account.last - reading.available
            # a rise is a top-up, which nobody spent
            if drop > 0:
                try:
                    self._store.add_spent(account.owner, drop)
                except ChatNotFoundError:  # deleted since; nobody to charge
                    account.owner = None
        account.last = reading.available
        return reading
