"""The research ledger: what the model has found, kept where it can see it.

A research turn fans out over many items (every restaurant a thread names,
say), and what the model learns about each one otherwise lives only in tool
results, which are shortened as newer ones arrive. The ``record`` tool lets
the model write down each item, what it found and where, and how far along it
is; :mod:`llm.chat` shows the notes back at the end of every request.

There is no separate state to keep in sync. The ledger is rebuilt from the
``record`` calls in the conversation, so it survives reloading a chat,
toggling the tools, or switching models, and clearing the chat clears it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from . import repair

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .chat import Message

__all__ = [
    "DELEGATE",
    "FINDING_CHARS",
    "RECORD",
    "STATUSES",
    "Ledger",
    "normalize_status",
    "report",
]

#: The tool's name, as the model calls it.
RECORD: Final[str] = "record"
#: The sub-agent tool (see :mod:`llm.delegate`), whose reports name an item.
DELEGATE: Final[str] = "delegate"

_REPORT = re.compile(r"\ASub-agent report[^\n]*\[status: (\w+)\]")

STATUSES: Final[tuple[str, ...]] = ("todo", "in_progress", "done", "dead_end")
_LABELS: Final[dict[str, str]] = {
    "todo": "to do",
    "in_progress": "in progress",
    "done": "done",
    "dead_end": "dead end",
}
_ALIASES: Final[dict[str, str]] = {
    "open": "todo",
    "pending": "todo",
    "to_do": "todo",
    "started": "in_progress",
    "doing": "in_progress",
    "complete": "done",
    "completed": "done",
    "finished": "done",
    "dead": "dead_end",
    "failed": "dead_end",
    "blocked": "dead_end",
}

#: Longest finding kept; a finding is meant to be a sentence or two.
FINDING_CHARS: Final[int] = 500
#: Past this, finished items show only their latest finding.
NOTES_CHARS: Final[int] = 8_000


@dataclass(slots=True)
class _Entry:
    name: str
    status: str = "todo"
    #: ``(finding, source)`` pairs, oldest first
    findings: list[tuple[str, str]] = field(default_factory=list)

    def lines(self, *, compact: bool = False) -> list[str]:
        lines = [f"- {self.name} [{_LABELS[self.status]}]"]
        shown = self.findings
        if compact and self.status in {"done", "dead_end"} and len(shown) > 1:
            lines.append(f"  - ({len(shown) - 1} earlier findings not shown)")
            shown = shown[-1:]
        for finding, source in shown:
            where = f" ({source})" if source else ""
            lines.append(f"  - {finding}{where}".rstrip())
        return lines


class Ledger:
    """Items the model is researching, in the order it first recorded them."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}

    def __bool__(self) -> bool:
        return bool(self._entries)

    @classmethod
    def from_messages(cls, messages: Sequence[Message]) -> Ledger:
        """The ledger as the conversation's successful ``record`` calls left it."""
        results = {m.tool_call_id: m.content for m in messages if m.role == "tool"}
        ledger = cls()
        for message in messages:
            for call in message.tool_calls:
                tool = repair.canonical_name(call.name, (RECORD, DELEGATE))
                result = results.get(call.id)
                if tool is None or result is None or result.startswith("Error:"):
                    continue
                try:
                    args, _ = repair.parse_arguments(call.arguments)
                    if tool == RECORD:
                        ledger.apply(args)
                    elif isinstance(args.get("item"), str):
                        ledger.apply(_from_report(args["item"], result))
                except ValueError:
                    continue
        return ledger

    def names(self) -> list[str]:
        return [entry.name for entry in self._entries.values()]

    def status_of(self, name: str) -> str | None:
        entry = self._entries.get(_key(name))
        return entry.status if entry else None

    def apply(self, args: Mapping[str, Any]) -> str:
        """Record one call's worth of notes; return a line confirming it.

        Raises ``ValueError`` saying what was wrong, and changes nothing then.
        """
        names = args.get("items") or []
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            msg = "items must be a list of names"
            raise ValueError(msg)
        item = args.get("item")
        if item is not None and not isinstance(item, str):
            msg = "item must be a name"
            raise ValueError(msg)
        item = " ".join((item or "").split())
        status = _status(args["status"]) if args.get("status") else None
        finding = " ".join(str(args.get("finding") or "").split())
        source = str(args.get("source") or "").strip()
        names = [" ".join(name.split()) for name in names if name.strip()]
        if not item and not names:
            msg = "give an item to record (or items, to add several at once)"
            raise ValueError(msg)
        if not item and (status or finding or source):
            msg = "status, finding and source need an item to go with"
            raise ValueError(msg)
        added = [name for name in names if self._entry(name)]
        parts = [f"added {len(added)} to do"] if names else []
        if item:
            self._entry(item)
            entry = self._entries[_key(item)]
            if status:
                entry.status = status
            note = (_clip(finding), source)
            if any(note) and note not in entry.findings:
                entry.findings.append(note)
            parts.append(f"{entry.name} is {_LABELS[entry.status]}")
        return "Recorded: " + "; ".join(parts) + "."

    def render(self) -> str:
        """The notes, for the end of a request; empty if there are none."""
        if not self._entries:
            return ""
        entries = list(self._entries.values())
        body = [line for entry in entries for line in entry.lines()]
        if sum(len(line) + 1 for line in body) > NOTES_CHARS:
            body = [line for entry in entries for line in entry.lines(compact=True)]
        counts = [
            f"{n} {_LABELS[status]}"
            for status in STATUSES
            if (n := sum(entry.status == status for entry in entries))
        ]
        noun = "item" if len(entries) == 1 else "items"
        summary = f"{len(entries)} {noun} ({', '.join(counts)})"
        lines = [f"[Your research notes, from your record calls: {summary}.", *body]
        still = [e.name for e in entries if e.status in {"todo", "in_progress"}]
        if still:
            lines.append(f"Still to do: {', '.join(still)}.")
        return "\n".join(lines) + "]"

    def _entry(self, name: str) -> bool:
        """Make sure ``name`` has an entry; say whether it is new."""
        key = _key(name)
        if key in self._entries:
            return False
        self._entries[key] = _Entry(name)
        return True


def report(item: str | None, status: str, calls: int, body: str) -> str:
    """A sub-agent's report as the parent sees it, under a header we can parse."""
    about = f" on {item!r}" if item else ""
    noun = "tool call" if calls == 1 else "tool calls"
    return f"Sub-agent report{about} [status: {status}] ({calls} {noun}):\n\n{body}"


def _from_report(item: str, result: str) -> dict[str, Any]:
    """What a sub-agent's report says about ``item``, as ``record`` arguments."""
    match = _REPORT.match(result)
    if match is None:
        msg = "not a sub-agent report"
        raise ValueError(msg)
    body = result.split("\n\n", 1)[1] if "\n\n" in result else ""
    summary = body.strip().split("\n\n", 1)[0]
    return {
        "item": item,
        "status": match.group(1),
        "finding": summary,
        "source": "sub-agent" if summary else "",
    }


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def normalize_status(value: Any) -> str:
    """``value`` as one of :data:`STATUSES`, allowing for how models spell them.

    Raises ``ValueError`` for anything else.
    """
    return _status(value)


def _status(value: Any) -> str:
    plain = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    status = _ALIASES.get(plain, plain)
    if status not in STATUSES:
        msg = f"status must be one of {', '.join(STATUSES)}, not {value!r}"
        raise ValueError(msg)
    return status


def _clip(text: str) -> str:
    if len(text) <= FINDING_CHARS:
        return text
    return text[: FINDING_CHARS - 1].rstrip() + "…"
