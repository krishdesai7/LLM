"""Research depth: how much tool use a turn is expected to need.

The user picks a depth per chat. Each sets a soft limit, where the model is
told it very likely has enough to answer, a hard limit, where tools switch off
and it must answer, and how many sub-agents a turn may start. The model still
decides when it has enough; the depth only says how far it may go.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from .chat import ChatSession

__all__ = ["DEFAULT", "DEPTHS", "Depth", "DepthName", "apply", "parse"]

type DepthName = Literal["quick", "normal", "research"]


@dataclass(frozen=True, slots=True)
class Depth:
    name: DepthName
    #: Calls after which the model is told it very likely has enough
    soft: int
    #: Calls after which tools switch off and the model must answer
    hard: int
    #: Sub-agents a turn may start; 0 offers no ``delegate`` tool
    delegates: int
    #: Added to the system prompt, saying what this depth asks for
    guidance: str


DEPTHS: Final[dict[DepthName, Depth]] = {
    "quick": Depth(
        "quick",
        soft=6,
        hard=12,
        delegates=0,
        guidance="Depth: quick. Answer from a search or two, and a page if you "
        "need one.",
    ),
    "normal": Depth(
        "normal",
        soft=15,
        hard=30,
        delegates=3,
        guidance="Depth: normal. Check what matters for the question, then answer.",
    ),
    "research": Depth(
        "research",
        soft=50,
        hard=100,
        delegates=8,
        guidance="Depth: research. Be thorough and cover every part of the "
        "question. Reconcile conflicts and name remaining gaps.",
    ),
}

DEFAULT: Final[DepthName] = "normal"


def parse(name: str | None) -> DepthName:
    """A depth's name, from user input; ``None`` means the default."""
    if name is None:
        return DEFAULT
    key = name.strip().lower()
    if key not in DEPTHS:
        msg = f"unknown depth {name!r}; choose quick, normal or research"
        raise ValueError(msg)
    return key


def apply(session: ChatSession, name: DepthName) -> None:
    """Set ``session``'s limits to those of depth ``name``."""
    level = DEPTHS[name]
    session.depth = name
    session.soft_budget = level.soft
    session.tool_budget = level.hard
    session.max_delegates = level.delegates
