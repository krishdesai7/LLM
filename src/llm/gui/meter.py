"""What each chat has cost, worked out from the account balance going down.

Providers like Moonshot report a balance but no price per request. So the
meter keeps the last balance it read for each provider and the chat that last
sent a reply on it; whenever a new reading is lower, the difference is charged
to that chat. Readings are taken when a reply starts (settling what the
previous chat owes before this one takes over) and whenever the page asks.

Moonshot bills minutes after a reply, so the page keeps asking for a while
after each one, and the meter saves its state next to the chats: a restart
still charges late billing to the chat that ran up, as long as the saved
reading is recent (``CARRY_OVER``); an older one is only a baseline.

This is only right when one chat at a time is spending on the account, and
billing that lands after the page stops asking is caught at the next reading.
``docs/cost-tracking.md`` has the full list of caveats.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import balance
from .store import ChatNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..registry import Provider
    from .store import ChatStore

__all__ = ["CARRY_OVER", "BalanceMeter"]

#: How old, in seconds, a saved reading may be and still be charged from after
#: a restart. Billing lands within minutes; a larger drop since an older reading
#: is more likely spending elsewhere (a terminal, another app).
CARRY_OVER: float = 30 * 60


@dataclass(slots=True)
class _Account:
    last: float | None = None  # the latest balance read
    owner: str | None = None  # the chat that drops in balance are charged to
    at: float = 0.0  # when ``last`` was read


class BalanceMeter:
    def __init__(
        self,
        store: ChatStore,
        read: Callable[[Provider], balance.Balance | None] | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._read = read  # None: balance.read, looked up when needed
        self._now = now
        self._path = store.root / "meter.json"
        self._accounts: dict[str, _Account] = self._load()
        self._lock = threading.Lock()
        # One lock per provider so network reads never block other providers or
        # hold ``self._lock``, while still preventing double-charging a drop.
        self._provider_locks: dict[str, threading.Lock] = {}

    def _provider_lock(self, name: str) -> threading.Lock:
        with self._lock:
            return self._provider_locks.setdefault(name, threading.Lock())

    def switch(self, provider: Provider, chat_id: str) -> None:
        """``chat_id`` is about to spend: settle up, then charge it from now on."""
        with self._provider_lock(provider.name):
            reading = (self._read or balance.read)(provider)
            with self._lock:
                self._apply_reading_locked(provider.name, reading)
                self._accounts.setdefault(provider.name, _Account()).owner = chat_id
                self._save()

    def settle(self, provider: Provider) -> balance.Balance | None:
        """Read the balance, charging any drop since the last reading."""
        with self._provider_lock(provider.name):
            reading = (self._read or balance.read)(provider)
            if reading is None:
                return None
            with self._lock:
                self._apply_reading_locked(provider.name, reading)
                self._save()
            return reading

    def _apply_reading_locked(
        self, provider_name: str, reading: balance.Balance | None
    ) -> None:
        if reading is None:
            return
        account = self._accounts.setdefault(provider_name, _Account())
        if account.last is not None and account.owner is not None:
            drop = account.last - reading.available
            # a rise is a top-up, which nobody spent
            if drop > 0:
                try:
                    self._store.add_spent(account.owner, drop)
                except ChatNotFoundError:  # deleted since; nobody to charge
                    account.owner = None
        account.last = reading.available
        account.at = self._now()

    def _load(self) -> dict[str, _Account]:
        """Saved accounts recent enough to charge from; anything else is dropped."""
        try:
            saved = json.loads(self._path.read_text())
            accounts = {name: _Account(**fields) for name, fields in saved.items()}
        except OSError, ValueError, TypeError, AttributeError:
            return {}
        cutoff = self._now() - CARRY_OVER
        return {name: a for name, a in accounts.items() if a.at >= cutoff}

    def _save(self) -> None:
        data = {name: asdict(a) for name, a in self._accounts.items()}
        tmp_path: Path | None = None
        try:
            self._store.root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=f".{self._path.stem}-",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                json.dump(data, handle)
                handle.flush()
            tmp_path.replace(self._path)
        except OSError:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)  # cost tracking is best-effort
