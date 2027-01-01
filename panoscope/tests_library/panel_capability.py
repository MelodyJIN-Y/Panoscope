"""Could this have been detected at all?"""

from __future__ import annotations

from typing import Any

from panoscope.tests_library._spatial import (
    cannot, expressed, in_words, pct, result, spelled, unit_of, unusable,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

MIN_TYPE_MARKERS = 2      # one gene alone cannot separate a cell type from its relatives
MIN_SET_GENES = 3         # the same floor the enrichment workflow uses for a testable set
MIN_CELLS = 100           # measured cells; with fewer, a rate under 1% cannot be told from none
MIN_RATE = 0.01           # a probe seen in under 1% of cells of every cluster gives nothing to read

CARD = Card(
    id="panel_capability", version="4",
    question="Could this gene, cell type or program be here without showing in the result?",
    analyses=("*",), needs=("panel",),
    params={"gene": "one gene", "cell_type": "a cell type with a marker list",
            "gene_set": "a gene set in this study",
            "unit": "with a gene: could it be read in this cluster?"},
    cannot_answer="There is no marker list for the cell type, or no record of what the panel measured.",
    can_mislead="A probe that works but whose cell type is absent from the tissue looks the same as a "
                "probe that failed. Enough usable markers means a type could be seen, not that it is there.",
    rates=Rates(planted=60, clean=60, caught=60, false_alarms=0, unable=0,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, gene: Any = None, cell_type: Any = None, gene_set: Any = None,
        unit: Any = None) -> TestResult:
    unit = unit_of(ctx, unit) if unit is not None else None
    if sum(v is not None for v in (gene, cell_type, gene_set)) != 1:
        raise CannotRun("panel_capability needs one of gene, cell_type or gene_set")

    if gene is not None:
        what, floor, members = spelled(gene, _columns(ctx)), 1, (spelled(gene, _columns(ctx)),)
    elif gene_set is not None:
        what, floor = str(gene_set), MIN_SET_GENES
        if what not in ctx.gene_sets:
            raise CannotRun(f"unknown gene set {what!r}")
        members = tuple(ctx.gene_sets[what])
        if ctx.set_scores is not None and "usable" in ctx.set_scores:
            # The result counts every gene of the set, and names only those that led a score.
            row = ctx.set_scores[ctx.set_scores["gene_set"] == what].iloc[0]
            usable, size, lost = int(row["usable"]), int(row["size"]), row.get("left_out", ())
            text = f"{usable} of the {size} genes of {what} can be used here"
            few = usable < floor
            return result(CARD, what, Outcome.SUPPORTS if few else Outcome.ARGUES_AGAINST,
                          (f"Only {text}; at least {floor} are needed. {what} could be present and go unseen." if few else
                           f"{text}, so it could have been seen.")
                          + (f" Not counted: {in_words(lost)}, which jazzPanda gave to no cluster." if lost else ""),
                          {"usable": usable, "listed": size, "needed": floor}, {"needed": floor})
    else:
        what, floor = str(cell_type), MIN_TYPE_MARKERS
        members = tuple(ctx.canonical.get(what, ()))
        if not members:
            return cannot(CARD, what, f"There is no marker list for {what}, so the panel cannot be checked "
                          "against it.", f"a marker list for {what}")
    if ctx.detail is None and ctx.expression is None:
        return cannot(CARD, what, "This study does not record which genes were measured.",
                      "the list of measured genes")

    members = tuple(spelled(g, _columns(ctx)) for g in members)
    lost = {g: unusable(ctx, g) for g in members}
    n: dict[str, float] = {}
    e = expressed(ctx) if ctx.cells is not None and ctx.expression is not None else None
    if e is not None and len(e.unit) >= MIN_CELLS:
        left = [g for g in members if not lost[g]]
        best = e.rates(left).max() if left else {}
        for g in left:
            if best[g] < MIN_RATE:
                lost[g] = f"{g} was detected in at most {pct(best[g]):g}% of cells of any cluster"
                n[f"{g}_best_pct"] = pct(best[g])
    if ctx.state and unit:
        for g in members:
            if not lost[g] and ctx.state(g, unit) in ("never_measured", "underpowered"):
                lost[g] = f"{g} could not be read in {unit}"
    good, bad = [g for g in members if not lost[g]], [g for g in members if lost[g]]
    n |= {"usable": len(good), "listed": len(members), "needed": floor}
    subject = f"{what} in {unit}" if unit and gene is not None else what
    settings = {"min_rate": MIN_RATE, "min_cells": MIN_CELLS, "needed": floor}
    if gene is not None:
        return (result(CARD, subject, Outcome.SUPPORTS,
                       f"{lost[what]}. Not seeing it says nothing about the cells.", n, settings) if bad else
                result(CARD, subject, Outcome.ARGUES_AGAINST,
                       f"{what} was measured and can be used here, so it could have been seen.", n, settings))
    if len(good) < floor:
        return result(CARD, subject, Outcome.SUPPORTS,
                      f"Only {len(good)} of {len(members)} listed genes for {what} can be used here; at least "
                      f"{floor} are needed. {what} could be present and go unseen. Not usable: {in_words(bad)}.",
                      n, settings)
    return result(CARD, subject, Outcome.ARGUES_AGAINST,
                  f"{len(good)} of {len(members)} listed genes for {what} can be used here "
                  f"({in_words(good)}), so it could have been seen.", n, settings)


def _columns(ctx: TestContext) -> list[str]:
    return list(ctx.expression.columns) if ctx.expression is not None else []
