"""Do one or two genes carry the whole set?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panoscope.tests_library._spatial import (
    cannot, expressed, in_words, no_table, pct, result, spelled, split, unit_of, unusable,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

DROP = 2                  # the doubt is about "one or two genes"
MIN_GENES = 5             # with fewer, dropping two leaves nothing to average
MIN_CELLS = 30            # a mean from fewer cells is unstable
MIN_EFFECT = 0.10         # average shift, in standard deviations; below it there is no enrichment to explain
FALLS = 0.40              # driven: under this share of the average shift is left without the top two
STAYS = 0.50              # not driven: at least this share is left

CARD = Card(
    id="few_genes_drive_it", version="3",
    question="Do one or two genes carry this whole gene set or module?",
    analyses=("gene-set-analysis", "gene-coexpression"), needs=("cells", "expression"),
    params={"unit": "the cluster (required)", "gene_set": "a gene set in this study",
            "genes": "or the genes themselves, separated by commas"},
    cannot_answer="Fewer than five of the genes can be used here, or the genes are not higher in this "
                  "cluster on average.",
    can_mislead="Of a set it knows only the genes that led its score somewhere, so a set can look more evenly carried than it "
                "is. It averages the shift in each gene, not the method's own score, so it can differ from the "
                "method. A small set whose key genes really are one or two looks the same as a weak result.",
    rates=Rates(planted=60, clean=60, caught=57, false_alarms=0, unable=3,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, gene_set: Any = None, genes: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    if (gene_set is None) == (genes is None):
        raise CannotRun("few_genes_drive_it needs either gene_set or genes")
    if gene_set is not None and gene_set not in ctx.gene_sets:
        raise CannotRun(f"unknown gene set {gene_set!r}")
    members = split(genes) if genes is not None else tuple(ctx.gene_sets[gene_set])
    name = str(gene_set) if gene_set is not None else f"the group {in_words(members, 3)}"
    whose = f"that the result names for {name}" if gene_set is not None else f"of {name}"
    subject = f"{name} in {unit}"
    if ctx.cells is None:
        return no_table(CARD, subject, "cell clusters")
    if ctx.expression is None:
        return no_table(CARD, subject, "expression per cell")
    members = tuple(dict.fromkeys(spelled(g, ctx.expression.columns) for g in members))
    use = [g for g in members if not unusable(ctx, g)]
    n: dict[str, float] = {"genes_used": len(use), "genes_listed": len(members)}
    settings = {"dropped": DROP, "min_genes": MIN_GENES, "min_effect": MIN_EFFECT, "falls": FALLS, "stays": STAYS}
    if len(use) < MIN_GENES:
        return cannot(CARD, subject, f"Only {len(use)}{f' of the {len(members)}' if len(use) < len(members) else ''} genes {whose} "
                      f"can be used here; at least {MIN_GENES} are needed to see whether a few carry the rest.",
                      f"at least {MIN_GENES} usable genes of {name}",
                      numbers=n | {"needed": MIN_GENES}, settings=settings)
    e = expressed(ctx)
    mine = e.unit == unit
    if mine.sum() < MIN_CELLS or len(set(e.unit)) < 2:
        return cannot(CARD, subject, f"Only {int(mine.sum())} {unit} cells have expression.",
                      f"at least {MIN_CELLS} measured {unit} cells and another cluster",
                      numbers=n | {"unit_cells": int(mine.sum()), "min_cells": MIN_CELLS}, settings=settings)
    # Every other cluster weighs the same: the expression table may be sampled per cluster.
    mean = e.x[use].groupby(e.unit).mean()
    shift = ((mean.loc[unit] - mean.drop(unit).mean()) / e.x[use].std().replace(0, np.nan)).fillna(0.0)
    shift = shift.sort_values(ascending=False, kind="stable")
    full, left = float(shift.mean()), float(shift.iloc[DROP:].mean())
    top = list(shift.index[:DROP])
    n |= {"average_shift": round(full, 2), "without_top": round(left, 2), "dropped": DROP}
    if full < MIN_EFFECT:
        return cannot(CARD, subject, f"On average these genes are not higher in {unit} (shift {n['average_shift']:g} "
                      "standard deviations), so there is nothing for a few genes to drive.",
                      f"a set that is higher in {unit}", numbers=n, settings=settings)
    kept = left / full
    n["kept_pct"] = pct(kept)
    text = (f"The {len(use)} usable genes {whose} are higher in {unit} by {n['average_shift']:g} standard deviations "
            f"on average. Without {' and '.join(top)} that becomes {n['without_top']:g}.")
    if kept < FALLS:
        return result(CARD, subject, Outcome.SUPPORTS, text, n, settings)
    if kept >= STAYS:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, text, n, settings)
    return cannot(CARD, subject, f"{text} That is a borderline drop.", f"more measured genes of {name}",
                  numbers=n, settings=settings)
