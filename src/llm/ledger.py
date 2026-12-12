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
    from collections.abc import Iterator, Mapping, Sequence

    from .chat import Message, ToolCall

__all__ = [
    "DELEGATE",
    "FINDING_CHARS",
    "RECORD",
    "STATUSES",
    "Ledger",
    "normalize_status",
    "paired_calls",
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

    def lines(self, *, compact: bool = False, all_latest: bool = False) -> list[str]:
        lines = [f"- {self.name} [{_LABELS[self.status]}]"]
        shown = self.findings
        trim = all_latest or (compact and self.status in {"done", "dead_end"})
        if trim and len(shown) > 1:
            lines.append(f"  - ({len(shown) - 1} earlier findings not shown)")
            shown = shown[-1:]
        for finding, source in shown:
            if finding and source:
                lines.append(f"  - {finding} ({source})")
            elif finding:
                lines.append(f"  - {finding}")
            elif source:
                lines.append(f"  - {source}")
        return lines


def _batch_results(messages: Sequence[Message], start: int) -> dict[str, int | None]:
    """Index adjacent results, leaving ambiguous IDs unpaired."""
    results: dict[str, int | None] = {}
    for pos in range(start, len(messages)):
        if messages[pos].role != "tool":
            break
        if key := messages[pos].tool_call_id:
            results[key] = None if key in results else pos
    return results


def paired_calls(messages: Sequence[Message]) -> Iterator[tuple[int, ToolCall]]:
    """Yield (result index, request) in request order, scoped to one batch.

    A live batch may still be awaiting some responses. Never pair across
    an intervening assistant or user message, even for equal provider IDs.
    """
    for index, message in enumerate(messages):
        calls = message.tool_calls
        if not calls or len({call.id for call in calls}) != len(calls):
            continue
        results = _batch_results(messages, index + 1)
        for call in calls:
            if (result := results.get(call.id)) is not None:
                yield result, call


class Ledger:
    """Items the model is researching, in the order it first recorded them."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}

    def __bool__(self) -> bool:
        return bool(self._entries)

    @classmethod
    def from_messages(cls, messages: Sequence[Message]) -> Ledger:
        """The ledger as the conversation's successful ``record`` calls left it."""
        ledger = cls()
        for index, call in paired_calls(messages):
            tool = repair.canonical_name(call.name, (RECORD, DELEGATE))
            result = messages[index].content
            if tool is None or result.startswith("Error:"):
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
        names, item, status, finding, source = _validate_args(args)
        added = [name for name in names if self._entry(name)]
        parts: list[str] = []
        if names:
            parts.append(f"added {len(added)} to do" if added else "already in notes")
        if item:
            self._entry(item)
            entry = self._entries[_key(item)]
            if status:
                entry.status = status
            note = (_clip(finding), source)
            if any(note) and note not in entry.findings:
                entry.findings.append(note)
            parts.append(f"{entry.name} is {_LABELS[entry.status]}")
            if note[0] != finding:
                parts.append(f"finding shortened to {FINDING_CHARS} characters")
        return "Recorded: " + "; ".join(parts) + "."

    def render(self) -> str:
        """The notes, for the end of a request; empty if there are none."""
        if not self._entries:
            return ""
        entries = list(self._entries.values())
        counts = [
            f"{n} {_LABELS[status]}"
            for status in STATUSES
            if (n := sum(entry.status == status for entry in entries))
        ]
        noun = "item" if len(entries) == 1 else "items"
        header = (
            f"[Your research notes, from your record calls: {len(entries)} "
            f"{noun} ({', '.join(counts)})."
        )
        still = [e.name for e in entries if e.status in {"todo", "in_progress"}]
        footer = f"Still to do: {', '.join(still)}." if still else ""
        body = _compact_body(entries, header=header, footer=footer)
        lines = [header, *body]
        if footer:
            lines.append(footer)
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


def _items_arg(args: Mapping[str, Any]) -> list[str]:
    raw_names = args.get("items") or []
    if isinstance(raw_names, str):
        raw_names = [raw_names]
    if not isinstance(raw_names, list) or not all(
        isinstance(n, str) for n in raw_names
    ):
        msg = "items must be a list of names"
        raise ValueError(msg)
    return [" ".join(name.split()) for name in raw_names if name.strip()]


def _text_arg(args: Mapping[str, Any], key: str, label: str) -> str:
    raw = args.get(key)
    if raw is not None and not isinstance(raw, str):
        msg = f"{key} must be {label}"
        raise ValueError(msg)
    return raw or ""


def _validate_args(
    args: Mapping[str, Any],
) -> tuple[list[str], str, str | None, str, str]:
    names = _items_arg(args)
    item = " ".join(_text_arg(args, "item", "a name").split())
    raw_status = args.get("status")
    status = _status(raw_status) if raw_status is not None else None
    finding = " ".join(_text_arg(args, "finding", "text").split())
    source = _text_arg(args, "source", "text").strip()
    if not item and not names:
        msg = "give an item to record (or items, to add several at once)"
        raise ValueError(msg)
    if not item and (status or finding or source):
        msg = "status, finding and source need an item to go with"
        raise ValueError(msg)
    return names, item, status, finding, source


def _compact_body(entries: list[_Entry], *, header: str, footer: str) -> list[str]:
    body = [line for entry in entries for line in entry.lines()]
    overhead = len(header) + len(footer) + 4
    budget = max(200, NOTES_CHARS - overhead)
    if sum(len(line) + 1 for line in body) <= budget:
        return body
    body = [line for entry in entries for line in entry.lines(compact=True)]
    if sum(len(line) + 1 for line in body) <= budget:
        return body
    body = [
        line for entry in entries for line in entry.lines(compact=True, all_latest=True)
    ]
    if sum(len(line) + 1 for line in body) <= budget:
        return body
    return _truncate_lines(body, budget)


def _truncate_lines(body: list[str], budget: int) -> list[str]:
    kept: list[str] = []
    marker = "- ... (notes truncated to fit budget)"
    used = len(marker) + 1
    for line in body:
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    kept.append(marker)
    return kept


def _from_report(item: str, result: str) -> dict[str, Any]:
    """What a sub-agent's report says about ``item``, as ``record`` arguments."""
    match = _REPORT.match(result)
    if match is None:
        msg = "not a sub-agent report"
        raise ValueError(msg)
    body = result.split("\n\n", 1)[1] if "\n\n" in result else ""
    summary = _report_summary(body)
    return {
        "item": item,
        "status": match.group(1),
        "finding": summary,
        "source": "sub-agent" if summary else "",
    }


def _report_summary(body: str) -> str:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
    if not paragraphs:
        return ""
    for paragraph in paragraphs:
        if not _is_heading(paragraph):
            return paragraph
    return paragraphs[0]


def _is_heading(paragraph: str) -> bool:
    if "\n" in paragraph:
        return False
    stripped = paragraph.strip("*_` ")
    return paragraph.startswith("#") or (len(stripped) <= 60 and stripped.endswith(":"))


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def normalize_status(value: Any) -> str:
    """``value`` as one of :data:`STATUSES`, allowing for how models spell them.

    Raises ``ValueError`` for anything else.
    """
    return _status(value)


def _status(value: Any) -> str:
    if not isinstance(value, str):
        msg = f"status must be one of {', '.join(STATUSES)}, not {value!r}"
        # ruff: ignore[type-check-without-type-error] - callers handle bad args as ValueError
        raise ValueError(msg)
    plain = value.strip().lower().replace(" ", "_").replace("-", "_")
    status = _ALIASES.get(plain, plain)
    if status not in STATUSES:
        msg = f"status must be one of {', '.join(STATUSES)}, not {value!r}"
        raise ValueError(msg)
    return status


def _clip(text: str) -> str:
    if len(text) <= FINDING_CHARS:
        return text
    return text[: FINDING_CHARS - 1].rstrip() + "…"
