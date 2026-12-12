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

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from . import evidence, repair

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from .chat import Message, ToolCall

__all__ = [
    "DELEGATE",
    "DETAILS",
    "FINDING_CHARS",
    "RECORD",
    "STATUSES",
    "Ledger",
    "normalize_status",
    "paired_calls",
    "report",
    "scoped",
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
    identity: str
    attributes: dict[str, str] = field(default_factory=dict)
    status: str = "todo"
    #: ``(finding, source)`` pairs, oldest first
    findings: list[tuple[str, str]] = field(default_factory=list)

    def lines(self, *, compact: bool = False, all_latest: bool = False) -> list[str]:
        meta = " ".join(f"{k}={v[:100]}" for k, v in self.attributes.items())
        lines = [
            f"- {self.identity} {self.name[:160]} "
            f"[{_LABELS[self.status]}] {meta}".rstrip()
        ]
        shown = self.findings
        trim = all_latest or (compact and self.status in {"done", "dead_end"})
        if trim and len(shown) > 1:
            lines.append(f"  - ({len(shown) - 1} earlier findings not shown)")
            shown = shown[-1:]
        for finding, source in shown:
            finding, source = _clip(finding), _clip(source)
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


def scoped(messages: Sequence[Message]) -> Sequence[Message]:
    for i in reversed(range(len(messages))):
        if (turn := messages[i].turn) and turn.fresh:
            return messages[i:]
    return messages


DETAILS = {
    "priority",
    "next_step",
    "blocker",
    "reopen",
    "evidence",
    "alias",
    "qualifier",
    "support",
    "opposes",
    "quote",
    "parent",
    "supersedes",
    "merge_from",
    "split_from",
}


class Ledger:
    """Items the model is researching, in the order it first recorded them."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self.sources: dict[str, evidence.Snapshot] = {}
        self._ids: dict[str, str] = {}

    def __bool__(self) -> bool:
        return bool(self._entries)

    @classmethod
    def from_messages(cls, messages: Sequence[Message]) -> Ledger:
        """The ledger as the conversation's successful ``record`` calls left it."""
        ledger = cls()
        messages = scoped(messages)
        for message in messages:
            if message.turn:
                ledger.sources.update(message.turn.snapshots.copy())
        for index, call in paired_calls(messages):
            tool = repair.canonical_name(call.name, (RECORD, DELEGATE))
            result = messages[index].content
            if tool is None or (tool == RECORD and result.startswith("Error:")):
                continue
            try:
                args, _ = repair.parse_arguments(call.arguments)
                if tool == RECORD:
                    ledger.apply(args)
                elif isinstance(args.get("item"), str):
                    ledger._assignment(args, result, call.local_id)
            except ValueError:
                continue
        return ledger

    def identity(self, name: str) -> str | None:
        entry = self._entries.get(self._lookup(name))
        return entry.identity if entry else None

    def _assignment(self, args: dict[str, Any], result: str, owner: str) -> None:
        if result.startswith("Error: branch already assigned"):
            return
        if result.startswith("Error:"):
            self.apply(
                {
                    "item": args["item"],
                    "status": "in_progress",
                    "blocker": result[:300],
                    "next_step": args.get("task", ""),
                }
            )
        else:
            report_args = _from_report(args["item"], result)
            refs = evidence.CITE.findall(report_args["finding"])
            if refs and all(
                ref in self.sources
                and self.sources[ref].worker == owner
                and not self.sources[ref].lead
                for ref in refs
            ):
                report_args["support"] = refs[0]
            elif refs:
                report_args["status"] = "in_progress"
                report_args["blocker"] = "Worker referenced an unavailable passage."
            self.apply(report_args)

    def names(self) -> list[str]:
        return [entry.name for entry in self._entries.values()]

    def status_of(self, name: str) -> str | None:
        entry = self._entries.get(self._lookup(name))
        return entry.status if entry else None

    def _lookup(self, name: str) -> str:
        key = _key(name)
        return self._ids.get(key, key)

    def inspect(self, ref: str = "index", cursor: int = 0) -> str:
        if ref == "index":
            rows = [f"{e.identity} {e.status} {e.name}" for e in self._entries.values()]
            rows.extend(s.label() for s in self.sources.values())
            return evidence.page("\n".join(rows), cursor)
        if ref in self.sources:
            s = self.sources[ref]
            return evidence.page(
                f"{s.label()} {s.observed} {s.sha256}\n{s.text}", cursor
            )
        entry = self._entries.get(self._lookup(ref))
        if not entry:
            raise ValueError("unknown item or snapshot, inspect index")
        return evidence.page(
            json.dumps(
                {
                    "id": entry.identity,
                    "item": entry.name,
                    "status": entry.status,
                    "details": entry.attributes,
                    "findings": entry.findings,
                },
                ensure_ascii=False,
            ),
            cursor,
        )

    @property
    def gaps(self) -> list[str]:
        return [
            e.identity
            for e in self._entries.values()
            if e.status in ("todo", "in_progress")
            or e.attributes.get("evidence") == "disputed"
        ]

    def _details(self, args: Mapping[str, Any]) -> dict[str, str]:
        fields = {
            k: _text_arg(args, k, "text").strip()
            for k in sorted(DETAILS)
            if args.get(k) is not None
        }
        for key in ("support", "opposes"):
            if (ref := fields.get(key)) and (
                ref not in self.sources or self.sources[ref].lead
            ):
                raise ValueError(f"{key} must name an observed passage")
        if quote := fields.get("quote"):
            source = self.sources.get(fields.get("support", ""))
            if not source or quote not in source.text:
                raise ValueError("quote must occur verbatim in support")
        if fields.get("evidence") == "supported" and not fields.get("support"):
            raise ValueError("supported needs a passage ID")
        if fields.get("opposes"):
            fields["evidence"] = "disputed"
        if fields.get("evidence", "insufficient") not in {
            "supported",
            "disputed",
            "insufficient",
            "superseded",
        }:
            raise ValueError("unknown evidence disposition")
        return fields

    def apply(self, args: Mapping[str, Any]) -> str:
        """Record one call's worth of notes; return a line confirming it.

        Raises ``ValueError`` saying what was wrong, and changes nothing then.
        """
        names, item, status, finding, source = _validate_args(args)
        fields = self._details(args)
        item = self._identify(item, fields)
        other = self._relation(item, fields)
        added = [name for name in names if self._entry(name)]
        parts: list[str] = []
        if names:
            parts.append(f"added {len(added)} to do" if added else "already in notes")
        if item:
            self._entry(item)
            entry = self._entries[self._lookup(item)]
            entry.attributes.update(fields)
            if other:
                self._link(entry, other, fields)
            if alias := fields.get("alias"):
                self._ids.setdefault(_key(alias), _key(entry.name))
            if status:
                entry.status = status
            refs = " ".join(
                f"{key}={fields[key]}"
                for key in ("support", "opposes", "quote", "evidence", "supersedes")
                if fields.get(key)
            )
            note = (finding, " ".join(filter(None, (source, refs))))
            if any(note) and note not in entry.findings:
                entry.findings.append(note)
            parts.append(f"{entry.name} is {_LABELS[entry.status]}")
            if len(finding) > FINDING_CHARS:
                parts.append(f"finding preview shortened to {FINDING_CHARS} characters")
        return "Recorded: " + "; ".join(parts) + "."

    def _relation(self, item: str, fields: dict[str, str]) -> _Entry | None:
        source = fields.get("merge_from") or fields.get("split_from")
        if not source:
            return None
        other = self._entries.get(self._lookup(source))
        if other is None or other is self._entries.get(self._lookup(item)):
            raise ValueError("choose a distinct existing work item")
        if fields.get("split_from") and (
            self.identity(item) or fields.get("merge_from")
        ):
            raise ValueError("split into a new, separately named item")
        return other

    def _link(self, entry: _Entry, other: _Entry, fields: dict[str, str]) -> None:
        if fields.get("merge_from"):
            other.attributes["merged_into"] = entry.identity
            other.status = "done"
            entry.findings.extend(n for n in other.findings if n not in entry.findings)
            if other.attributes.get("evidence") == "disputed":
                entry.attributes["evidence"] = "disputed"
        else:
            entry.attributes["parent"] = other.identity
            other.status = "in_progress"

    def _identify(self, item: str, fields: dict[str, str]) -> str:
        if fields and not item:
            raise ValueError("details need an item")
        if fields.get("qualifier"):
            item = f"{item} ({fields['qualifier']})"
        if alias := fields.get("alias"):
            if re.fullmatch(r"W\d+", alias, re.IGNORECASE):
                raise ValueError("work IDs cannot be aliases")
            owner = self._lookup(alias)
            if owner in self._entries and owner != self._lookup(item):
                raise ValueError("alias already belongs to another item")
        return item

    def render(self) -> str:
        """The notes, for the end of a request; empty if there are none."""
        if not self._entries:
            return ""
        entries = sorted(
            self._entries.values(),
            key=lambda e: (
                e.attributes.get("evidence") != "disputed",
                e.attributes.get("priority") != "high",
                e.status in {"done", "dead_end"},
            ),
        )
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
        if len(footer) > 600:
            footer = f"{len(still)} open. Use inspect(index) for all items."
        body = _compact_body(entries, header=header, footer=footer)
        lines = [header, *body]
        if footer:
            lines.append(footer)
        return ("\n".join(lines) + "]")[:NOTES_CHARS]

    def _entry(self, name: str) -> bool:
        """Make sure ``name`` has an entry; say whether it is new."""
        key = self._lookup(name)
        if key in self._entries:
            return False
        identity = f"W{len(self._entries) + 1}"
        self._entries[key] = _Entry(name, identity)
        self._ids[_key(identity)] = key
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
    finding = _text_arg(args, "finding", "text").strip()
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
    marker = "- ... (notes truncated, use inspect index)"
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
    summary = "\n".join(
        p for p in body.splitlines() if not p.startswith("#")
    ).strip() or _report_summary(body)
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
