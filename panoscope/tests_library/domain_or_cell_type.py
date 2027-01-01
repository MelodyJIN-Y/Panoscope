"""Is the region only one cell type under another name?"""

from __future__ import annotations

from typing import Any

from panoscope.tests_library._spatial import cannot, no_table, pct, result
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

MIN_CELLS = 50            # below this, a composition moves by several points by chance
PURE = 0.75               # three quarters one type: the rest is what neighbours and stray labels add
MIXED = 0.60              # under this, no single type describes the region
HOLDS = 0.50              # and the region must hold at least half of that type to be its other name

CARD = Card(
    id="domain_or_cell_type", version="2",
    question="Is this region only one cell type under another name?",
    analyses=("spatial-domains",), needs=("cells", "tissue regions"),
    params={"domain": "the region (required)"},
    cannot_answer="The region has fewer than 50 cells with a cluster, or it is nearly pure but holds only part of "
                  "that cell type, or its make-up is between the two limits.",
    can_mislead="It depends on how finely cells were clustered: one broad cluster makes regions look pure, and "
                "several clusters of one cell type make them look mixed unless they share a label.",
    rates=Rates(planted=60, clean=60, caught=56, false_alarms=0, unable=4,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, domain: Any) -> TestResult:
    subject = str(domain)
    if ctx.domains is None:
        return no_table(CARD, subject, "tissue regions")
    if ctx.cells is None:
        return no_table(CARD, subject, "cell clusters")
    names = ctx.domains["domain"].astype(str)
    if subject not in set(names):
        raise CannotRun(f"unknown region {subject!r}; known: {', '.join(sorted(set(names)))}")
    c = ctx.cells.merge(ctx.domains, on="cell_id").dropna(subset=["cluster", "domain"])
    # Clusters sharing a label are one cell type here. They go by their IDs: a label may still be hidden.
    u = c["cluster"].astype(str)
    same = u.drop_duplicates().groupby(lambda i: ctx.labels.get(u[i]) or u[i]).agg(lambda v: " and ".join(sorted(v)))
    kind = u.map(lambda x: same[ctx.labels.get(x) or x])
    here = c["domain"].astype(str) == subject
    n: dict[str, float] = {"cells": int(here.sum())}
    settings = {"min_cells": MIN_CELLS, "pure": PURE, "mixed": MIXED, "holds": HOLDS}
    if here.sum() < MIN_CELLS:
        return cannot(CARD, subject, f"The region has {int(here.sum())} cells with a cluster; at least {MIN_CELLS} are "
                      "needed.", f"at least {MIN_CELLS} clustered cells in the region",
                      numbers=n | {"needed": MIN_CELLS}, settings=settings)
    mix = kind[here].value_counts(normalize=True)
    top, purity = str(mix.index[0]), float(mix.iloc[0])
    holds = float((kind[here] == top).sum() / (kind == top).sum())
    n |= {"main_type_pct": pct(purity), "holds_pct": pct(holds)}
    text = (f"{n['main_type_pct']:g}% of the {n['cells']} cells in {subject} are {top}, and the region holds "
            f"{n['holds_pct']:g}% of all {top} cells." + (" Those clusters carry one label." if " and " in top else ""))
    if purity < MIXED:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} No single cell type describes it.", n, settings)
    if purity >= PURE and holds >= HOLDS:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} It is close to that cell type under another name.",
                      n, settings)
    why = ("It is nearly one cell type, but only part of that type." if purity >= PURE
           else "One type leads without defining it.")
    return cannot(CARD, subject, f"{text} {why}", f"what differs between {top} cells inside and outside the region",
                  numbers=n, settings=settings)
