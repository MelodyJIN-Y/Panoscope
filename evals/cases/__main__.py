"""The evaluation of Panoscope v3. Free unless you ask otherwise: every model is a script.

    python -m evals.cases planted      which planted errors reach the biologist
    python -m evals.cases scenarios    ten conversations with a model that behaves badly
    python -m evals.cases versions     Panoscope against a model alone, and with one part left out
    python -m evals.cases repeat       the same case, several times

Each prints what the same thing would cost with real models. To pay for that, with your own API key:

    python -m evals.cases versions --live --limit-usd 45
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.cases import planted, repeat, scenarios, versions
from evals.cases.base import allow, show_plan
from panoscope.agents.models import Ledger, Models
from panoscope.cases.bench import now

SUITES = {"planted": planted, "scenarios": scenarios, "versions": versions, "repeat": repeat}
NOTE = ("Every model here was a script. So this shows what code stops and lets through whatever a model writes, that the approved "
        "tests can settle the questions, and that the scorer tells a good version from a bad one. It does not show how a real model "
        "behaves, how often it would make these errors, or whether Panoscope does better than a model alone.")


def main(argv: Sequence[str] | None = None, folder: Path = Path(__file__).parent) -> None:
    ap = argparse.ArgumentParser("python -m evals.cases", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--live", action="store_true", help="ask real models; this costs money and needs --limit-usd")
    ap.add_argument("--limit-usd", type=float, default=0.0, help="the most you agree to spend")
    ap.add_argument("--times", type=int, default=5, help="for repeat --live: how many runs")
    a = ap.parse_args(argv)
    if a.live and not 0 < a.limit_usd < 1000:         # also refuses nan, which no amount is ever above
        ap.error("--live needs --limit-usd, the most you agree to spend, between 0 and 1000")
    if a.times < 1:
        ap.error("--times is at least 1")
    suite, stored = SUITES[a.suite], folder / "results_model.jsonl"

    if not a.live:
        found = suite.offline()
        suite.show(found)
        _save(folder / "results.json", a.suite, found)
        print("\nTHE SAME WITH REAL MODELS (not run)\n")
        show_plan(suite.plan(a.times))
        if rows := _last(stored, a.suite):
            print(f"\nSTORED RUNS WITH REAL MODELS, from {rows[0]['batch']}, scored again")
            suite.report(rows)
        return

    show_plan(plan := suite.plan(a.times))
    blocks, batch = allow(plan, a.limit_usd), now()
    if why := Models().why_not():
        raise SystemExit(f"Not started: {why}.")
    print(f"\nRunning {', '.join(blocks)}. It stops at US${a.limit_usd:.2f}; a request already under way can go slightly over.\n")
    ledger = Ledger(None, a.limit_usd)
    with stored.open("a", encoding="utf-8") as f:     # each row is on disk at once, so a crash loses nothing paid for
        def keep(row: dict[str, Any]) -> None:
            f.write(json.dumps({"suite": a.suite, "batch": batch, **row}, ensure_ascii=False, default=str) + "\n")
            f.flush()
        rows = suite.live(blocks, ledger, keep)
    suite.report(rows)
    print(f"\nSpent US${ledger.spent:.2f}. Every row is in {stored.name}.")


def _save(path: Path, suite: str, found: Any) -> None:
    held = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    held |= {"note": NOTE, suite: found}
    path.write_text(json.dumps({k: held[k] for k in ("note", *SUITES) if k in held}, indent=1, ensure_ascii=False) + "\n", "utf-8")


def _last(path: Path, suite: str) -> list[dict[str, Any]]:
    """The rows of the latest live run of one suite."""
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.is_file() else []
    mine = [r for r in rows if r["suite"] == suite]
    return [r for r in mine if r["batch"] == mine[-1]["batch"]]


if __name__ == "__main__":
    main()
