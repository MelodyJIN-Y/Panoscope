"""Is the signal coming from the cells next door?"""

from __future__ import annotations

from math import exp, sqrt
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    Expr, cannot, expressed, in_words, nearest, no_table, pct, positions, result, spelled, two_units, unit_of, unusable,
)
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

NEAR_UM = 15.0            # about one cell width: the two cells are touching
FAR_UM = 40.0             # about three cell widths: too far for transcripts to be misassigned
MIN_CELLS = 30            # a detection rate from fewer cells moves by more than 10 points by chance
MIN_RATE = 0.03           # below this there is no signal in the cluster to explain
BLEED_KEEPS = 0.35        # bleed: far from the source, about a third of the signal or less is left
OWN_KEEPS = 0.7           # own signal: at least this share is left, of the cells with the gene and of its amount
OWN_AT_LEAST = 0.5        # and sampling error could not have hidden a loss of half
MIN_Z = 3.0               # the near-far difference must exceed three standard errors
IN_REACH = 0.1            # a source that touches few cells, with at most this share of the signal within 40 um

CARD = Card(
    id="neighbour_bleed", version="3",
    question="Does this gene's signal in the cluster come from neighbouring cells of another type?",
    analyses=("marker-analysis", "differential-expression", "cell-communication", "gene-coexpression",
              "spatially-variable-genes"),
    needs=("cells", "expression"),
    params={"gene": "the gene (required)", "unit": "the cluster it was reported in (required)",
            "other": "the suspected source cluster; without it, every cluster with more of the gene is tried"},
    cannot_answer="Too few cells of the cluster sit next to the source, or too few sit away from it, or the "
                  "gene is hardly detected in the cluster, or the study does not say on what scale its values are.",
    can_mislead="A gene switched on by contact with the neighbour looks the same as bleed. Cells given the "
                "wrong cluster along a border also look like bleed. Signal that spreads further than 40 um from its "
                "source is only partly seen as bleed.",
    rates=Rates(planted=60, clean=60, caught=60, false_alarms=0, unable=15,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, gene: Any, unit: Any, other: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    if other is not None:
        unit, other = two_units(ctx, unit, other)
    gene = spelled(gene, ctx.expression.columns if ctx.expression is not None else ())
    subject = f"{gene} in {unit}"
    if ctx.cells is None:
        return no_table(CARD, subject, "cell positions")
    if ctx.expression is None:
        return no_table(CARD, subject, "expression per cell")
    if why := unusable(ctx, gene):
        return cannot(CARD, subject, f"{why}, so its source cannot be traced.", f"a marker result for {gene}")

    e = expressed(ctx)
    rate = e.rates([gene])[gene]
    with np.errstate(over="ignore"):         # values are logged amounts. Those that never were overflow here
        level = pd.Series(np.expm1(e.x[gene].to_numpy(float))).groupby(e.unit).mean()
    if not ctx.logged or np.isinf(level).any():
        return cannot(CARD, subject, f"This study does not say on what scale its expression values are, so amounts of {gene} "
                      "cannot be compared.", "counts for each cell")
    mine = e.unit == unit
    settings = {"near_um": NEAR_UM, "far_um": FAR_UM, "min_cells": MIN_CELLS, "min_z": MIN_Z, "in_reach": IN_REACH,
                "bleed_keeps": BLEED_KEEPS, "own_keeps": OWN_KEEPS, "own_at_least": OWN_AT_LEAST}
    if mine.sum() < MIN_CELLS or rate[unit] < MIN_RATE:
        return cannot(CARD, subject, f"{gene} is seen in too few {unit} cells to trace where it comes from.",
                      f"more {unit} cells with {gene} detected", settings=settings,
                      numbers={"unit_pct": pct(rate.get(unit, 0)), "unit_cells": int(mine.sum())})
    rest = level.drop(unit).sort_values(ascending=False, kind="stable")
    if rest.empty or other is not None and other not in rest:
        return cannot(CARD, subject, "There is no expression from another cluster to act as the source.",
                      "expression for the neighbouring cluster", settings=settings)
    # Bleed always arrives weaker than its source, so a source has more of the gene.
    sources = [u for u in ([other] if other else rest.index) if rest[u] > level[unit]]
    if not sources:
        src = other or str(rest.index[0])
        n = {"unit_pct": pct(rate[unit]), "source_pct": pct(rate[src]), "level_ratio": round(rest[src] / level[unit], 2)}
        return result(CARD, subject, Outcome.ARGUES_AGAINST,
                      f"{src} cells hold {n['level_ratio']:g} times as much {gene} as {unit} cells on average, "
                      f"so {src} is not a likely source." + ("" if other else " No other cluster has more."), n, settings)
    found = {src: _trace(ctx, e, gene, unit, src) for src in sources}
    if bleeds := [s for s in sources if found[s].outcome is Outcome.SUPPORTS]:
        src = min(bleeds, key=lambda s: found[s].numbers["kept_pct"])
    elif unsure := [s for s in sources if found[s].outcome is Outcome.CANNOT_TELL]:
        src = min(unsure, key=lambda s: found[s].numbers.get("kept_pct", 100.0))
    else:
        src = min(sources, key=lambda s: found[s].numbers.get("kept_pct", 100.0))
    r, others = found[src], [s for s in sources if s != src]
    text = r.text
    if others and r.outcome is Outcome.ARGUES_AGAINST:
        text += f" Nor does bleed from {in_words(others, 9)}, the other cluster{'s' * (len(others) > 1)} with more of it."
    elif others and r.outcome is Outcome.CANNOT_TELL and (more := [s for s in unsure if s != src]):
        text += f" {in_words(more, 9)} could not be ruled out either."
    n = {"unit_pct": pct(rate[unit]), "source_pct": pct(rate[src]), "sources_tried": len(sources)} | r.numbers
    return result(CARD, subject, r.outcome, text, n, settings, r.missing)


class _Trace(NamedTuple):
    outcome: Outcome
    text: str
    numbers: dict[str, float]
    missing: tuple[str, ...] = ()


def _kept(near: np.ndarray, far: np.ndarray) -> tuple[float, float, float]:
    """The share of the near level that is left far away, the lowest it could well be, and z of the fall."""
    p, q = near.mean(), far.mean()
    vp, vq = near.var() / len(near), far.var() / len(far)
    if p == 0:
        return 1.0, 1.0, 0.0
    low = q / p * exp(-1.64 * sqrt(vp / p ** 2 + vq / q ** 2)) if q else 0.0
    return q / p, low, (p - q) / max(sqrt(vp + vq), 1e-9)


def _trace(ctx: TestContext, e: Expr, gene: str, unit: str, src: str) -> _Trace:
    """What happens to the gene in ``unit`` cells as ``src`` cells get further away?"""
    mine, c = e.unit == unit, ctx.cells
    d = nearest(e.xy[mine], positions(c)[(c["cluster"].astype(str) == src).to_numpy()], FAR_UM)
    seen, amount = 1.0 * e.seen(gene)[mine], np.expm1(e.x[gene].to_numpy(float)[mine])
    near, far = d <= NEAR_UM, np.isinf(d)
    reach = float(amount[~far].sum() / amount.sum())
    n: dict[str, float] = {"near_cells": int(near.sum()), "far_cells": int(far.sum()), "near_um": NEAR_UM,
                           "far_um": FAR_UM, "in_reach_pct": pct(reach)}
    if near.sum() < MIN_CELLS and reach <= IN_REACH:
        return _Trace(Outcome.ARGUES_AGAINST, f"Only {n['in_reach_pct']:g}% of the {gene} in {unit} is in cells within "
                      f"{FAR_UM:g} um of a {src} cell, so bleed from {src} does not explain it.", n)
    for side, k, where in (("next to", near.sum(), "touching"), ("away from", far.sum(), "away from")):
        if k < MIN_CELLS:
            return _Trace(Outcome.CANNOT_TELL, f"Only {k} measured {unit} cells sit {side} {src} cells, too few to "
                          "compare.", n | {"min_cells": MIN_CELLS},
                          (f"at least {MIN_CELLS} measured {unit} cells {where} {src}",))
    cells, low, z = _kept(seen[near], seen[far])
    much, much_low, much_z = _kept(amount[near], amount[far])
    n |= {"near_pct": pct(seen[near].mean()), "far_pct": pct(seen[far].mean()), "z": round(z, 1),
          "kept_pct": pct(min(cells, much)), "amount_kept_pct": pct(much), "amount_z": round(much_z, 1)}
    if (mid := ~near & ~far).any():
        n["between_pct"] = pct(seen[mid].mean())
    text = (f"{gene} is detected in {n['near_pct']:g}% of {unit} cells within {NEAR_UM:g} um of a {src} cell and "
            f"{n['far_pct']:g}% of those more than {FAR_UM:g} um away, where its amount is "
            f"{n['amount_kept_pct']:g}% of that near {src}.")
    if z >= MIN_Z and cells < BLEED_KEEPS or much_z >= MIN_Z and much < BLEED_KEEPS:
        return _Trace(Outcome.SUPPORTS, f"{text} Most of the signal disappears away from {src}, as bleed would.", n)
    if min(cells, much) >= OWN_KEEPS and min(low, much_low) >= OWN_AT_LEAST:
        return _Trace(Outcome.ARGUES_AGAINST, f"{text} The signal stays without {src} nearby, so bleed from {src} "
                      "does not explain it.", n)
    return _Trace(Outcome.CANNOT_TELL, f"{text} The drop is in between: part of the signal may be bleed.", n,
                  (f"more measured {unit} cells near and far from {src}, or transcript positions",))
