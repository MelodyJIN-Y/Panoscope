"""What the four suites share: a throwaway workspace, short ways to write a reply, the rates, and what a run costs."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from evals.seeded_errors.score import wilson
from panoscope.agents.models import config, setting
from panoscope.agents.outputs import ClaimVerdict, NextStep, Objections, PositionChange, Reply, Statement
from panoscope.data.study import Study
from tests.agents.fakes import sent

DEMO = "xenium_hbreast_sample1"
ANALYSIS = "marker-analysis"
NO_OBJECTION = Objections(objections=[], no_material_objection=True)
Row = dict[str, Any]
Plan = list[tuple[str, int, int, float]]          # block, runs, tokens, US$


@contextmanager
def workspace() -> Iterator[Path]:
    """Cases, notes and study copies go to a temporary folder, so the lab's own are never read or changed."""
    names = ("PANOSCOPE_CONTEXT_DIR", "PANOSCOPE_REFERENCE_DIR")
    before = {n: os.environ.get(n) for n in names}
    with tempfile.TemporaryDirectory(prefix="panoscope-eval-") as d:
        os.environ.update({n: str(Path(d) / n.lower()) for n in names})
        try:
            yield Path(d)
        finally:
            for n, v in before.items():
                os.environ.pop(n) if v is None else os.environ.__setitem__(n, v)


def demo() -> Study:
    return Study.open(DEMO).require()


def supported(_text: str = "", _facts: Sequence[str] = ()) -> ClaimVerdict:
    """A Claim Checker that agrees with everything, so that only code can catch an error."""
    return ClaimVerdict(words_at_fault="", verdict="supported")


def whole(row: Row) -> Row:
    """A scripted run that was cut short is our mistake: its script ran out. It would pass for a model that behaved."""
    if row["lost"]:
        raise RuntimeError(f"this script did not play to its end: {row['lost']}")
    return row


def says(kind: str, text: str = "", *evidence: str, about: str = "", rests_on: Sequence[int] = ()) -> Statement:
    return Statement(kind=kind, text=text, direction="neutral", about=[about] if about else [],
                     evidence=list(evidence), premises=list(rests_on))


def reply(*statements: Statement, change: PositionChange | None = None, steps: Sequence[NextStep] = ()) -> Reply:
    return Reply(statements=list(statements), position_change=change, next_steps=list(steps))


def rate(k: float, n: int) -> str:
    """"5 of 9, 56% [27 to 81]": the count, the share and its 95% Wilson interval."""
    if not n:
        return "none of 0"
    lo, hi = wilson(k, n)
    return f"{k:g} of {n}, {k / n:.0%} [{100 * lo:.0f} to {100 * hi:.0f}]"


# -------------------------------------------------------------------------- what a live run would cost
#: Assumed, not measured: requests in one run, and tokens written per request with thinking included.
REQUESTS = {"investigator": 15, "challenger": 3, "claim_checker": 1, "case_lead": 3, "literature_reviewer": 6}
WRITTEN = {"high": 2000, "medium": 1000, "low": 200}
RESULT = 500              # tokens that come back from one tool call
LETTERS = 3               # per token; low for English, because gene tables and settings cost more
TOOL_LETTERS = 1000       # the description of one tool


def first_request(model: Any) -> int:
    """Its size in letters, from a scripted model that has answered it."""
    return len(sent(model.seen[0])) + TOOL_LETTERS * len(model.tools[0])


def estimate(role: str, letters: int, requests: int | None = None) -> tuple[int, float]:
    """(tokens, US$) for one run whose first request holds ``letters``. Earlier turns are read from the cache."""
    s = setting(role)
    if s.model not in config()["prices"]:
        raise SystemExit(f"Not started: models.yaml has no price for {s.model}, so a spending limit could not hold.")
    n, out, first = requests or REQUESTS[role], WRITTEN[s.effort or "medium"], letters // LETTERS
    grows = out + RESULT
    new = first + grows * (n - 1)                                     # written to the cache once
    old = sum(first + grows * i for i in range(n - 1))                # and read back on every later request
    _fresh, write, read, output = config()["prices"][s.model]
    return new + old + out * n, (new * write + old * read + out * n * output) / 1e6


def block(name: str, runs: int, *each: tuple[int, float]) -> tuple[str, int, int, float]:
    """One line of a plan: ``runs`` runs that each cost the sum of ``each``."""
    return name, runs, runs * sum(t for t, _ in each), runs * sum(c for _, c in each)


def allow(plan: Plan, limit: float) -> list[str]:
    """The blocks that fit the limit, in order. A block is run whole or not at all."""
    out, left = [], limit
    for name, _runs, _tokens, usd in plan:
        if usd > left:
            break
        out, left = [*out, name], left - usd
    if not out:
        raise SystemExit(f"Not started: {plan[0][0]} is estimated at US${plan[0][3]:.2f}, over the limit of US${limit:.2f}.")
    return out


def show_plan(plan: Plan) -> None:
    print(f"{'':36}{'runs':>6}{'tokens':>14}{'US$':>9}")
    for name, runs, tokens, usd in [*plan, ("all", *(sum(p[i] for p in plan) for i in (1, 2, 3)))]:
        print(f"{name:36}{runs:6}{tokens:14,}{usd:9.2f}")
    print("Estimated from the size of each first request, the prices in panoscope/agents/models.yaml, and guesses that no real run\n"
          f"has checked yet: requests in a run {REQUESTS}, tokens written per request {WRITTEN}.")
