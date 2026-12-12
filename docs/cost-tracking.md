# Cost tracking

The GUI header shows what the open chat has cost so far and the account's
remaining balance, for providers whose API reports a balance. Today that is
only Moonshot (Kimi), via `GET /v1/users/me/balance`.

## How it works

Moonshot reports token counts on each response but no price, and the balance
endpoint covers the whole account. So the cost of a chat is inferred from the
balance going down:

- `llm.balance.read` fetches the available balance (USD on `api.moonshot.ai`,
  CNY on `api.moonshot.cn`).
- `llm.gui.meter.BalanceMeter` keeps, per provider, the last balance it read and
  the chat that last started a reply. Each new reading that is lower than the
  last is charged to that chat, as a `spent` line in the chat's file. A chat's
  cost is the sum of those lines, so it survives restarts.
- Readings are taken when a reply starts (settling what the previous chat owes
  before the new one takes over), when a chat is opened, as soon as a reply
  ends, and every 15 s while a reply streams and for 15 minutes after it ends
  or the chat is opened, while the tab is visible. Moonshot's balance can take
  several minutes to reflect a reply, so a figure that stops at the end of the
  reply would miss most of it.
- The meter saves its last reading and the chat it charges to in
  `meter.json` next to the chats, so late billing still reaches the right chat
  after a restart.

## Limitations

- **One spender at a time.** Every drop in balance goes to the chat that last
  started a reply. Anything else using the same key at the same time is charged
  to that chat too: a second GUI, `llm chat` in a terminal, another app, or a
  second chat replying concurrently in the same GUI.
- **Late billing.** Moonshot doesn't document how quickly the balance reflects a
  request; it has been seen to take several minutes. Charges that land after the
  last reading are picked up by the next one, which is normally still for the
  same chat. If you start a reply in a different chat first, the late charge
  goes to the right chat only if it landed before that reply started;
  otherwise it goes to the new chat.
- **Restarts.** A saved reading under 30 minutes old (`CARRY_OVER` in
  `llm/gui/meter.py`) is charged from after a restart, so spending elsewhere in
  that gap (`llm chat` in a terminal, say) is charged to the GUI chat that last
  replied. An older saved reading is only a baseline: spending while the GUI was
  closed for longer is never charged to a chat.
- **Top-ups.** A rise in balance is treated as a top-up and charged to nobody.
  If you top up while a reply is running, that reply's cost up to the top-up
  reading is lost.
- **Failed readings.** If a reading fails (network, 5xx), nothing is charged and
  the drop is picked up by the next successful reading. The header then says
  the balance is unavailable.
- **Deleted chats.** A drop owed by a chat deleted since its last reply is
  charged to nobody.
- **Precision.** The balance is reported to six decimal places, so very cheap
  replies are measured accurately, but each figure is a difference of two
  readings, not an invoice.
- **Other providers.** Chats on providers without a balance endpoint show no
  cost. Adding one is an entry in `balance._PATHS`, if its response has the same
  shape; otherwise `balance.read` needs a branch for it.

## Alternatives not taken

- **Tokens × a price table.** Works for every provider, but needs prices kept up
  to date by hand or from a third-party list, and would have to account for
  cached-input discounts.
- **OpenRouter's `usage.cost`.** Exact per request, but only for models used
  through OpenRouter.
