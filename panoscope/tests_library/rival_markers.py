"""Which measured genes separate two labels, and where do they peak?"""

from __future__ import annotations

from typing import Any

from panoscope.tests_library._spatial import (
    cannot, expressed, in_words, result, spelled, unit_of, unusable,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

MIN_GENES = 2             # one gene alone cannot separate two related types
NEAR_PEAK = 0.5           # present: detected at half or more of the rate in its best cluster
MIN_CELLS = 30            # expression from fewer cells of the cluster is ignored
MIN_RATE = 0.10           # and in at least a tenth of the cluster's cells
FITS = 0.5                # the rival fits when at least half of its own markers are present
DOES_NOT_FIT = 1 / 3      # and does not when at most a third are
AS_WELL = 0.75            # "as well": its share present is at least this fraction of the other type's

CARD = Card(
    id="rival_markers", version="3",
    question="Does this cell type fit the cluster's measured markers as well as the best of the others?",
    analyses=("marker-analysis",), needs=("marker lists", "method output or expression"),
    params={"unit": "the cluster (required)",
            "rival": "the cell type to try, compared with the best fitting of all the others (required)"},
    cannot_answer="Fewer than two markers that belong only to the rival can be used here, or there is no "
                  "marker list, or the markers are split.",
    can_mislead="It depends on the marker lists: a marker shared by a third type, or a list for a different "
                "tissue, can point the wrong way. Bleed can make a rival's marker look present.",
    rates=Rates(planted=60, clean=60, caught=45, false_alarms=0, unable=13,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, rival: Any) -> TestResult:
    unit, name = unit_of(ctx, unit), str(rival).strip()
    if name in ctx.units:
        raise CannotRun(f"rival is a cell type, and {name} is a cluster")
    name = {t.casefold(): t for t in ctx.canonical}.get(name.casefold(), name)
    subject = f"{unit} vs {name}"
    if not ctx.canonical.get(name):
        return cannot(CARD, subject, f"There is no marker list for {name}.", f"a marker list for {name}")
    e = expressed(ctx) if ctx.cells is not None and ctx.expression is not None else None
    if e is not None and (e.unit == unit).sum() < MIN_CELLS:
        e = None
    if ctx.state is None and e is None:
        return cannot(CARD, subject, f"There is no method output, and too little expression, to check markers in {unit}.",
                      f"method output, or expression for at least {MIN_CELLS} {unit} cells")

    cols = list(ctx.expression.columns) if ctx.expression is not None else []
    lists = {t: {spelled(g, cols) for g in genes} for t, genes in ctx.canonical.items()}

    def speaks(g: str) -> bool:
        return not unusable(ctx, g) and not (
            ctx.state and ctx.state(g, unit) in ("never_measured", "underpowered"))

    usable = {g for genes in lists.values() for g in genes if speaks(g)}
    rate = e.rates(sorted(usable)) if e is not None else None

    def present(g: str) -> bool:
        if ctx.state and ctx.state(g, unit) == "observed":
            return True
        return rate is not None and rate.at[unit, g] >= max(MIN_RATE, NEAR_PEAK * rate[g].max())

    def share(genes: set[str]) -> tuple[float, int]:
        return sum(map(present, genes)) / len(genes) if genes else 0.0, len(genes)

    # Not against the cluster's own label: that is the answer in question, and it may not be shown yet.
    others = {t: s for t in sorted(lists) if t != name and len(s := (lists[t] - lists[name]) & usable) >= MIN_GENES}
    against = max(others, key=lambda t: share(others[t]), default="")
    only = lists[name] - lists.get(against, set())
    theirs, mine = sorted(only & usable), sorted(others.get(against, ()))
    unseen = sorted(only - usable)
    hit, own = [g for g in theirs if present(g)], [g for g in mine if present(g)]
    n = {"rival_present": len(hit), "rival_usable": len(theirs), "own_present": len(own),
         "own_usable": len(mine), "rival_not_usable": len(unseen)}
    settings = {"min_genes": MIN_GENES, "near_peak": NEAR_PEAK, "min_rate": MIN_RATE, "min_cells": MIN_CELLS, "fits": FITS,
                "does_not_fit": round(DOES_NOT_FIT, 2), "as_well": AS_WELL}
    if len(theirs) < MIN_GENES:
        return cannot(CARD, subject, f"{len(theirs)} markers that belong only to {name} can be used here, too "
                      "few to settle it.", f"usable markers of {name}, such as {in_words(unseen) or 'more genes'}",
                      numbers=n, settings=settings)
    elsewhere = [g for g in theirs if g not in hit]
    where = ""
    if rate is not None and elsewhere:
        where = "; ".join(f"{g} peaks in {rate[g].idxmax()}" for g in elsewhere[:3])
    beside = f", against {len(own)} of {len(mine)} for {against}, which fits best of the other types" if against else ""
    text = (f"{len(hit)} of {len(theirs)} usable markers that belong only to {name} are present in {unit}"
            f"{' (' + in_words(hit) + ')' if hit else ''}{beside}." + (f" {where}." if where else ""))
    fit, own_fit = len(hit) / len(theirs), len(own) / len(mine) if mine else 0.0
    if fit >= FITS and fit >= AS_WELL * own_fit and mine:
        return result(CARD, subject, Outcome.SUPPORTS, text, n, settings)
    if fit <= DOES_NOT_FIT and (fit < own_fit or not hit):
        return result(CARD, subject, Outcome.ARGUES_AGAINST, text, n, settings)
    if not mine:
        return cannot(CARD, subject, f"{text} No other type has enough usable markers to compare with.",
                      "a marker list for another cell type, with usable genes", numbers=n, settings=settings)
    return cannot(CARD, subject, f"{text} The markers are split.",
                  f"a measured gene that only one of {against} and {name} carries", numbers=n, settings=settings)
