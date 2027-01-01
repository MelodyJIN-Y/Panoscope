"""Does the result survive if a doubtful label changes?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    arms, cannot, counts, in_words, no_table, pairs, pct, positions, result, spelled, two_units, unit_of,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

FALLS = 0.50              # sensitive: under half of the effect is left after one relabelling
NEAR_UM = 20.0            # neighbours: centres within about one and a half cell widths
MIN_EFFECT = 0.10         # log2 units; a smaller effect has nothing to lose

CARD = Card(
    id="label_sensitivity", version="1",
    question="Would this result change if a doubtful cluster turned out to be the same cell type?",
    analyses=("differential-expression", "differential-abundance", "neighbourhood-analysis", "cell-communication"),
    needs=("cell counts per sample, or cells",),
    params={"unit": "the cluster (required)", "other": "a second cluster, to check how close the two sit",
            "gene": "a gene, to check its change between conditions",
            "condition": "the condition of interest", "reference": "the condition it is compared with"},
    cannot_answer="There are no cell counts per sample (or positions, for a pair), or there is no effect to lose.",
    can_mislead="It tries every doubtful cluster, including ones unlikely to be this type, so it can warn too "
                "often. It moves whole clusters, never part of one. It recalculates a simple check, not the "
                "original method.",
    rates=Rates(planted=60, clean=60, caught=59, false_alarms=0, unable=0,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, other: Any = None, gene: Any = None, condition: Any = None,
        reference: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    if other is not None and gene is not None:
        raise CannotRun("give other or gene, not both")
    used = two_units(ctx, unit, other) if other is not None else (unit,)
    subject = " and ".join(used) + (f", {gene}" if gene is not None else "")
    settings = {"falls": FALLS, "near_um": NEAR_UM, "min_effect": MIN_EFFECT}
    doubtful = [u for u in ctx.units if u in ctx.doubtful]
    n: dict[str, float] = {"doubtful_clusters": len(doubtful)}
    if not doubtful:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, "No cluster in this study has a doubtful label.", n, settings)
    if mine := [u for u in used if u in doubtful]:
        return result(CARD, subject, Outcome.SUPPORTS, f"The result is about {in_words(mine)}, whose own label is still in "
                      "doubt, so what it says about a cell type depends on that call.", n, settings)

    both: tuple[str, str] | None = None
    if other is not None:
        if ctx.cells is None:
            return no_table(CARD, subject, "cell positions")
        lab = ctx.cells["cluster"].astype(str).to_numpy()
        i, j, _ = pairs(xy := positions(ctx.cells), xy, NEAR_UM)
        i, j = i[i != j], j[i != j]

        def effect(a: set[str], b: set[str]) -> float:
            x, y = np.isin(lab, list(a)), np.isin(lab, list(b))
            return float(np.log2((np.count_nonzero(x[i] & y[j]) + 0.5) / (x[i].mean() * y[j].mean() * len(i) + 0.5)))
        what = "how often the two sit together, against chance,"
    else:
        table = ctx.by_sample if gene is not None else ctx.abundance
        if table is None or ctx.abundance is None:
            return no_table(CARD, subject, "cell counts per sample" if ctx.abundance is None else "per-sample values")
        both = arms(table, condition, reference)
        if both is None:
            return cannot(CARD, subject, "It is not clear which two conditions to compare.",
                          "the two conditions to compare", numbers=n)
        k, cond = counts(ctx)
        if gene is not None:
            gene = spelled(gene, table["gene"].unique())
            v = table[table["gene"] == gene].pivot_table(index="sample", columns="unit", values="value")
            if unit not in v:
                return cannot(CARD, subject, f"There are no per-sample values for {gene} in {unit}.",
                              f"per-sample values for {gene} in {unit}", numbers=n)

        def effect(a: set[str], _: set[str]) -> float:
            if gene is None:
                m = k[[u for u in k if u in a]].sum(axis=1)
                y = np.log2((m + 0.5) / (k.sum(axis=1) - m + 0.5))
            else:
                cols = [u for u in v if u in a and u in k]
                w = k.reindex(v.index)[cols].where(v[cols].notna())
                y = (v[cols] * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
            by = y.groupby(cond.reindex(y.index)).mean()
            return float(by.get(both[0], np.nan) - by.get(both[1], np.nan))
        what = f"the change between {both[0]} and {both[1]}"

    other_side = {other} if other is not None else set()
    full = effect({unit}, other_side)
    n["effect"] = round(full, 2)
    if not np.isfinite(full) or abs(full) < MIN_EFFECT:
        n = {k_: x for k_, x in n.items() if np.isfinite(x)}
        return cannot(CARD, subject, "There is no clear effect to begin with, so a label cannot undo it.",
                      "a clear effect, or more samples", numbers=n, settings=settings)
    left = pd.Series({(d, side): effect({unit, d} if side == used[0] else {unit},
                                        other_side | ({d} if side == other else set())) / full
                      for d in doubtful for side in used}).dropna()
    d, side = left.idxmin()
    n |= {"kept_pct": pct(left.min()), "relabellings_tried": len(left)}
    text = (f"If {d} were really the same cell type as {side}, {what} would "
            + (f"keep {n['kept_pct']:g}% of its size." if left.min() >= 0 else "reverse."))
    if left.min() < FALLS:
        return result(CARD, subject, Outcome.SUPPORTS, text, n, settings)
    return result(CARD, subject, Outcome.ARGUES_AGAINST,
                  f"{text} That is the largest effect of any doubtful label.", n, settings)
