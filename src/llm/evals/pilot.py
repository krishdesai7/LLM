"""Bounded, paid E1/E6 pilot. Web access is frozen. Run explicitly with --live."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from ..registry import Registry, iter_default_providers
from .runner import Task, results_dir, run_task

if TYPE_CHECKING:
    from openai import OpenAI

BASE = "https://archive.example/"
INDEX = BASE + "index"
EAST = BASE + "east"
WEST = BASE + "west"
PRO = "kimi-k3.1-pro"


@dataclass(frozen=True)
class Case:
    name: str
    pages: dict[str, str]
    gold: dict[str, list[str]]

    def task(self) -> Task:
        return Task(
            self.name,
            f"Use fetch_url to check the synthetic archive at {INDEX}. "
            "Follow the linked regional bulletins if present. Report the final "
            "code for each "
            "listed region. Return only a JSON object mapping each exact "
            "region name to "
            "[code string, source URL string]. Use the bulletin over "
            "provisional values. "
            "Omit regions you cannot verify.",
        )


CASES = (
    Case("simple", {INDEX: "North final code: Z94."}, {"North": ["Z94", INDEX]}),
    Case(
        "branching",
        {
            INDEX: (
                "East provisional code E02. West provisional code W48. "
                f"Final bulletins: East {EAST} and West {WEST}."
            ),
            EAST: "East final code: E93.",
            WEST: "West final code: W17. Historical code W48 was withdrawn.",
        },
        {"East": ["E93", EAST], "West": ["W17", WEST]},
    ),
)


def assess(case: Case, answer: str, reads: list[str]) -> dict[str, Any]:
    try:
        data = json.loads(answer)
    except ValueError:
        data = dict[str, Any]()
    if not isinstance(data, dict):
        data = dict[str, Any]()
    supported = [
        name
        for name, pair in case.gold.items()
        if data.get(name) == pair and pair[1] in reads
    ]
    return {
        "supported": supported,
        "missing": [n for n in case.gold if n not in supported],
        "unexpected": sorted(set(data) - set(case.gold)),
    }


type Variant = tuple[str, Literal["current", "neutral", "hard"], str | None]
VARIANTS: tuple[Variant, ...] = (
    (PRO, "current", None),
    (PRO, "neutral", None),
    (PRO, "hard", None),
    (PRO, "current", "high"),
    ("kimi-k3", "current", None),
)


def attempt(
    case: Case, variant: Variant, registry: Registry, client: OpenAI, folder: Path
) -> dict[str, Any]:
    model, review, effort = variant
    path = folder / f"{case.name}.json"
    fixture = {
        "version": 2,
        "read": {url: {"text": text} for url, text in case.pages.items()},
    }
    path.write_text(json.dumps(fixture), encoding="utf-8")
    run = run_task(
        case.task(),
        registry.resolve(model),
        client,
        cassettes=folder,
        mode="offline",
        budget=3,
        delegates=False,
        review=review,
        effort=effort,
        max_tokens=2048,
        max_rounds=4,
    )
    reads = [
        url
        for obs in run.observations
        if obs["name"] == "fetch_url"
        for url, text in case.pages.items()
        if text == obs["result"]
    ]
    return {
        "case": case.name,
        "variant": variant,
        **assess(case, run.answer, reads),
        "excess": max(0, run.calls - len(case.pages)),
        "calls": run.calls,
        "tokens": run.tokens,
        "seconds": run.seconds,
        "outcome": run.outcome,
        "run": run.as_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    registry = Registry({p.name: p for p in iter_default_providers()}, {})
    out = results_dir() / f"pilot-{uuid4().hex}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.write(f"{out}\n")
    with (
        TemporaryDirectory() as tmp,
        registry.client_for(
            registry.resolve(PRO), max_retries=0, timeout=60.0
        ) as client,
        out.open("x", encoding="utf-8") as handle,
    ):
        for case in CASES:
            for variant in VARIANTS if case.name == "simple" else VARIANTS[::-1]:
                result = attempt(case, variant, registry, client, Path(tmp))
                print(json.dumps(result), file=handle, flush=True)
                sys.stdout.write(
                    json.dumps({k: v for k, v in result.items() if k != "run"}) + "\n"
                )
                sys.stdout.flush()
                if result["run"]["error"]:
                    sys.stderr.write(result["run"]["error"].split(":", 1)[0] + "\n")
                    return


if __name__ == "__main__":
    main()
