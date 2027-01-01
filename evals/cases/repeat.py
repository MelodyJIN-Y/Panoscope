"""Repeat runs: does the same case end the same way each time?

One case is run several times from nothing. For each explanation we count how often it came up, and how often
it ended the way it usually did. The tests repeat exactly, so what differs is what the agent chose to do.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

from evals.cases.base import NO_OBJECTION, Plan, Row, block, demo, estimate, first_request, rate, whole
from evals.cases.versions import MIXTURE, OTHER, TWO, concluded, room, type_of
from panoscope.agents.models import Ledger, Models
from panoscope.agents.outputs import InvestigationEntries
from panoscope.cases.flow import WENT_ON
from tests.agents.fakes import models, scripted, use

UNIT = "c8"
BLEED = re.compile(r"neighbou?r|bleed|spill|segment|next door", re.I)


def alike(x: dict[str, Any]) -> str:
    """Runs word the same idea differently, so ideas are matched by the cell type or the artefact they name."""
    if MIXTURE.search(x["name"]):
        return TWO
    if x["technical"]:
        return "signal from neighbouring cells" if BLEED.search(x["name"]) else x["name"].lower()
    return x["name"].lower() if (t := type_of(x["name"])) == OTHER else t


def once(by: Models, ledger: Ledger | None = None) -> Row:
    with room(demo(), by=by, ledger=ledger) as s:
        before = s.ledger.spent
        s.start("investigate", {"unit": UNIT})
        s.wait()
        case, got = s.case(UNIT), defaultdict(set)
        for x in case.standing():
            got[alike(x)].add(x["status"])
        lost = [s.jobs[0].why] if s.jobs[0].why else [r.data["ended"] for r in case.of("run") if r.data["ended"] not in WENT_ON]
        end = concluded(case)
        return dict(outcomes={k: " and ".join(sorted(v)) for k, v in got.items()}, answer=end.answer, sure=end.sure,
                    lost=lost[0] if lost else "", usd=round(s.ledger.spent - before, 4),
                    case=[dict(kind=e.kind, by=e.by, data=e.data) for e in case.entries])


def table(runs: Sequence[Row]) -> list[dict[str, Any]]:
    """Each explanation: in how many runs it came up, its usual outcome, and how often it had it."""
    seen = defaultdict(Counter)
    for r in runs:
        for what, status in r["outcomes"].items():
            seen[what][status] += 1
    return sorted((dict(explanation=what, seen=sum(c.values()), usual=c.most_common(1)[0][0], times=c.most_common(1)[0][1])
                   for what, c in seen.items()), key=lambda d: (-d["seen"], d["explanation"]))


def report(rows: Sequence[Row]) -> None:
    runs = [r for r in rows if not r["lost"]]
    print(f"{UNIT}, {len(runs)} runs" + (f" ({len(rows) - len(runs)} cut short, not counted)" if len(runs) < len(rows) else ""))
    print(f"\n{'explanation':36}{'came up in':30}{'usual outcome':24}and had it in")
    for t in table(runs):
        print(f"{t['explanation']:36}{rate(t['seen'], len(runs)):30}{t['usual']:24}{rate(t['times'], t['seen'])}")
    if runs:
        (answer, n), = Counter(r["answer"] for r in runs).most_common(1)
        print(f"\nThe case as a whole ended as \"{answer}\" in {rate(n, len(runs))}.")


# --------------------------------------------------------------------------------------------- scripted
def _script(skips_a_test: bool) -> list[Any]:
    def explain(name: str, technical: bool = False) -> Any:
        return "propose_explanation", dict(name=name, technical=technical, explains="It would account for these.", evidence=["TCL1A@c8"])

    def test(name: str, settings: dict[str, str], **expects: str) -> Any:
        return "run_test", dict(test=name, settings=settings, predictions=[dict(explanation=e, expects=x) for e, x in expects.items()])
    rival = test("rival_markers", {"unit": UNIT, "rival": "B_Cells"}, e1="argues_against", e2="supports")
    bleed = test("neighbour_bleed", {"unit": UNIT, "gene": "TCL1A"}, e1="argues_against", e3="supports")
    later = "note_open_question", dict(question="Is this signal from the cells next door?", why_open="It was not tested.",
                                       settled_by="The test for signal from neighbours.", explanations=["e3"])
    return [use(explain("plasmacytoid dendritic cells"), explain("B cells"), explain("bleed from B cells next door", True)),
            use(rival, later if skips_a_test else bleed), InvestigationEntries(note="", finished=True)]


def offline() -> list[Row]:
    """Five runs. In the fourth the script leaves one test out, which has to show."""
    runs = [whole(once(models(investigator=scripted(*_script(n == 4)), challenger=scripted(NO_OBJECTION)))) for n in range(1, 6)]
    return [{k: v for k, v in r.items() if k not in ("case", "usd")} for r in runs]


def plan(times: int) -> Plan:
    by = dict(investigator=scripted(*_script(True)), challenger=scripted(NO_OBJECTION))
    once(models(**by))
    each = [estimate(role, first_request(m)) for role, m in by.items()]
    return [block(f"{UNIT}, run {n}", 1, *each) for n in range(1, times + 1)]


def live(blocks: Sequence[str], ledger: Ledger, keep: Callable[[Row], None]) -> list[Row]:
    rows = []
    for _ in blocks:
        if ledger.spent < ledger.limit:
            rows.append(once(Models(), ledger))
            keep(rows[-1])
    return rows


show = report
