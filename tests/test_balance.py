from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
import pytest

from llm import balance
from llm.gui.meter import BalanceMeter
from llm.gui.store import ChatStore, Settings
from llm.registry import Provider

if TYPE_CHECKING:
    from pathlib import Path

MOONSHOT = Provider(
    name="moonshot", env_var="TEST_MOONSHOT_KEY", base_url="https://api.moonshot.ai/v1"
)
BALANCE_JSON = {
    "code": 0,
    "data": {
        "available_balance": 20.247551,
        "voucher_balance": 0,
        "cash_balance": 20.247551,
    },
    "scode": "0x0",
    "status": True,
}


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MOONSHOT_KEY", "sk-test")


def _answer(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response | Exception
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def get(url: str, **kwargs: Any) -> httpx.Response:
        calls.append((url, kwargs))
        if isinstance(response, Exception):
            raise response
        response.request = httpx.Request("GET", url)
        return response

    monkeypatch.setattr(balance.httpx, "get", get)
    return calls


# -- reading the balance ------------------------------------------------------


def test_moonshot_balance_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _answer(monkeypatch, httpx.Response(200, json=BALANCE_JSON))
    assert balance.read(MOONSHOT) == balance.Balance(20.247551, "USD")
    url, kwargs = calls[0]
    assert url == "https://api.moonshot.ai/v1/users/me/balance"
    assert kwargs["headers"] == {"Authorization": "Bearer sk-test"}


def test_the_china_platform_bills_in_yuan(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, httpx.Response(200, json=BALANCE_JSON))
    china = Provider(
        name="moonshot",
        env_var="TEST_MOONSHOT_KEY",
        base_url="https://api.moonshot.cn/v1/",
    )
    reading = balance.read(china)
    assert reading is not None
    assert reading.currency == "CNY"


@pytest.mark.parametrize(
    "response",
    [
        httpx.ConnectError("refused"),
        httpx.Response(401, json={"error": {"message": "bad key"}}),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={"code": 0, "data": {}}),
        httpx.Response(200, json={"data": {"available_balance": "lots"}}),
    ],
)
def test_a_failed_reading_is_none(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response | Exception
) -> None:
    _answer(monkeypatch, response)
    assert balance.read(MOONSHOT) is None


def test_other_providers_and_missing_keys_are_not_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _answer(monkeypatch, httpx.Response(200, json=BALANCE_JSON))
    other = Provider(
        name="openai", env_var="TEST_MOONSHOT_KEY", base_url="https://x/v1"
    )
    assert not balance.supports(other)
    assert balance.read(other) is None
    monkeypatch.delenv("TEST_MOONSHOT_KEY")
    assert balance.read(MOONSHOT) is None
    assert calls == []


# -- charging chats -------------------------------------------------------------


class _Readings:
    """Balances to hand out in turn; None stands for a failed reading."""

    def __init__(self, *values: float | None) -> None:
        self.values = list(values)

    def __call__(self, _provider: Provider) -> balance.Balance | None:
        value = self.values.pop(0)
        return None if value is None else balance.Balance(value, "USD")


@pytest.fixture
def store(tmp_path: Path) -> ChatStore:
    return ChatStore(tmp_path / "chats")


def test_drops_are_charged_to_the_chat_that_last_replied(store: ChatStore) -> None:
    first = store.create(Settings("moonshot/kimi-k3"))
    second = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(20.0, 19.5, 19.25, 19.0))
    meter.switch(MOONSHOT, first)  # 20.0: just a starting point
    meter.switch(MOONSHOT, second)  # 19.5: first spent 0.5
    meter.settle(MOONSHOT)  # 19.25: second spent 0.25
    meter.settle(MOONSHOT)  # 19.0: and 0.25 more
    assert store.load(first).spent == pytest.approx(0.5)
    assert store.load(second).spent == pytest.approx(0.5)


def test_nothing_is_charged_before_any_chat_replies(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(20.0, 19.0, 18.5))
    meter.settle(MOONSHOT)  # spending before this GUI started is no chat's
    meter.settle(MOONSHOT)
    meter.switch(MOONSHOT, chat)
    assert store.load(chat).spent == 0


def test_a_top_up_is_not_negative_spending(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(5.0, 25.0, 24.0))
    meter.switch(MOONSHOT, chat)
    meter.settle(MOONSHOT)
    meter.settle(MOONSHOT)
    assert store.load(chat).spent == pytest.approx(1.0)


def test_a_failed_reading_carries_the_drop_to_the_next(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(20.0, None, 19.0))
    meter.switch(MOONSHOT, chat)
    assert meter.settle(MOONSHOT) is None
    meter.settle(MOONSHOT)
    assert store.load(chat).spent == pytest.approx(1.0)


def test_a_deleted_chat_is_not_charged(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(20.0, 19.0, 18.0))
    meter.switch(MOONSHOT, chat)
    store.delete(chat)
    meter.settle(MOONSHOT)  # must not raise
    meter.settle(MOONSHOT)


# -- across restarts ----------------------------------------------------------


def test_late_billing_is_charged_after_a_restart(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    BalanceMeter(store, _Readings(20.0), now=lambda: 1000.0).switch(MOONSHOT, chat)
    # The GUI restarts before Moonshot bills the reply.
    restarted = BalanceMeter(store, _Readings(19.5), now=lambda: 1300.0)
    restarted.settle(MOONSHOT)
    assert store.load(chat).spent == pytest.approx(0.5)


def test_an_old_saved_reading_is_only_a_baseline(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    BalanceMeter(store, _Readings(20.0), now=lambda: 1000.0).switch(MOONSHOT, chat)
    # Hours later the drop is more likely other spending (a terminal, another app).
    later = BalanceMeter(store, _Readings(15.0), now=lambda: 1000.0 + 6 * 3600)
    later.settle(MOONSHOT)
    assert store.load(chat).spent == 0


def test_an_unreadable_saved_state_is_ignored(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / "meter.json").write_text("{not json")
    meter = BalanceMeter(store, _Readings(20.0, 19.0))
    meter.switch(MOONSHOT, chat)
    meter.settle(MOONSHOT)
    assert store.load(chat).spent == pytest.approx(1.0)


def test_meter_writes_state_atomically_without_temp_files(store: ChatStore) -> None:
    chat = store.create(Settings("moonshot/kimi-k3"))
    meter = BalanceMeter(store, _Readings(10.0))
    meter.switch(MOONSHOT, chat)
    files = sorted(p.name for p in store.root.iterdir())
    assert "meter.json" in files
    assert not [name for name in files if name.endswith(".tmp")]


def test_slow_provider_read_does_not_block_other_providers(store: ChatStore) -> None:
    import threading

    from llm.registry import Provider

    other = Provider("other", "OTHER_KEY", "https://other.test/v1")
    entered = threading.Event()
    release = threading.Event()

    def read(provider: Provider) -> balance.Balance | None:
        if provider.name == "moonshot":
            entered.set()
            release.wait(timeout=2)
            return balance.Balance(10.0, "USD")
        return balance.Balance(5.0, "USD")

    meter = BalanceMeter(store, read)
    t = threading.Thread(target=meter.settle, args=(MOONSHOT,))
    t.start()
    assert entered.wait(timeout=2)
    other_result = meter.settle(other)
    assert other_result is not None
    assert other_result.available == pytest.approx(5.0)
    release.set()
    t.join(timeout=2)
