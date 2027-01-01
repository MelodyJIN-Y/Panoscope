"""Where a claim was used and what the biologist then did (docs/memory-design.md §7).

Append-only. Read back as counts, never as a score; nothing here reaches a band.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Final

from panoscope.data import files
from panoscope.knowledge import conflicts
from panoscope.knowledge.levels import find, folder, signed

OUTCOMES: Final = ("upheld", "overridden", "undecided")


def log_use(claim_id: str, study: str, unit: str, *, shown_before_call: bool, outcome: str,
            at: str, by: str, outside_experiment: bool = False, base_dir: Any = None) -> dict:
    """Record one use. ``outside_experiment``: an experiment, not the call, settled it."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
    if not isinstance(shown_before_call, bool) or not isinstance(outside_experiment, bool):
        raise ValueError("shown_before_call and outside_experiment are True or False")
    if not study or not unit:
        raise ValueError("a use names its study and unit")
    note = find(claim_id, base_dir)
    by, at = signed(by, at)
    row = {"claim": claim_id, "origin": conflicts.origin(note), "formed_in": note.scope_ref.dataset,
           "study": study, "unit": unit, "shown_before_call": shown_before_call, "outcome": outcome,
           "outside_experiment": outside_experiment, "at": at, "by": by}
    files.add_row(folder(base_dir) / "uses.jsonl", dict(sorted(row.items())))
    return row


def uses(base_dir: Any = None) -> list[dict]:
    """Every readable row in the order written. A damaged row is skipped, never guessed at."""
    path = folder(base_dir) / "uses.jsonl"
    out = []
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else ():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("outcome") in OUTCOMES and all(
                isinstance(row.get(k), str) for k in ("claim", "origin", "study", "unit")):
            out.append(row)
    return out


@dataclass(frozen=True)
class Record:
    """Study ids, each in ``considered`` and in at most one of the other three."""
    considered: tuple[str, ...] = ()
    upheld_independently: tuple[str, ...] = ()
    overridden: tuple[str, ...] = ()
    not_independent: tuple[str, ...] = ()

    def __str__(self) -> str:
        n = len(self.considered)
        if not n:
            return "Not yet compared with a call in another study."
        return (f"Considered in {n} {'study' if n == 1 else 'studies'}. "
                f"Upheld independently in {len(self.upheld_independently)}. "
                f"Overridden in {len(self.overridden)}. "
                f"Not independent in {len(self.not_independent)}.")


def record(claim_id: str, base_dir: Any = None) -> Record:
    """Counts for a claim and every copy with the same origin, each study once.

    Upheld is independent only when the call came before the claim was shown for that unit,
    or an outside experiment settled it, and never in the study the claim came from.
    """
    origin = conflicts.origin(find(claim_id, base_dir))
    seen: set[tuple[str, str]] = set()
    by_study: dict[str, set[str]] = {}
    for r in uses(base_dir):
        if r["origin"] != origin:
            continue
        unit = (r["study"], r["unit"])
        if r.get("shown_before_call") is not False:   # missing or damaged counts as shown
            seen.add(unit)
        alone = r.get("outside_experiment") is True or (unit not in seen and r["study"] != r.get("formed_in"))
        kind = r["outcome"] if r["outcome"] != "upheld" else ("alone" if alone else "led")
        by_study.setdefault(r["study"], set()).add(kind)

    def pick(kind: str, *over: str) -> tuple[str, ...]:
        return tuple(sorted(s for s, k in by_study.items() if kind in k and not k & set(over)))

    return Record(tuple(sorted(by_study)), pick("alone", "overridden"), pick("overridden"),
                  pick("led", "overridden", "alone"))


def affected_cases(claim_id: str, base_dir: Any = None) -> tuple[dict, ...]:
    """The cases that used this claim or a copy of it: study, unit and outcome."""
    origin = conflicts.origin(find(claim_id, base_dir))
    return tuple({k: r[k] for k in ("claim", "study", "unit", "outcome")}
                 for r in uses(base_dir) if r["claim"] == claim_id or r["origin"] == origin)
