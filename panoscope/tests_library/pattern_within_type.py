"""Does the pattern remain inside one cell type?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    SEED, cannot, expressed, no_table, pairs, pct, result, shuffler, spelled, unit_of, unusable,
)
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

NEAR_UM = 60.0            # a few cells apart: measured cells are often a sample, so touching pairs are rare
PERMUTATIONS = 200        # enough for a stable spread
MAX_CELLS = 10_000        # sampled above this, to stay within seconds
MIN_CELLS = 100           # of the type, with expression
MIN_RATE = 0.05           # under this the gene is too sparse to show a pattern
MIN_Z = 4.0               # likeness of neighbours above the shuffles, in standard deviations
MIN_LIKE = 0.03           # and at least this large, so a huge sample does not make a trace count
CLEAR = 0.03              # "no pattern" needs a spread small enough to have seen that much

CARD = Card(
    id="pattern_within_type", version="2",
    question="Does this gene's pattern only follow where one cell type sits?",
    analyses=("spatially-variable-genes",), needs=("cells", "expression"),
    params={"gene": "the gene (required)",
            "unit": "the cluster to look inside; by default, the one with most of the gene"},
    cannot_answer="The gene is too sparse, or too few cells of the type have expression, to see a pattern.",
    can_mislead="Bleed from a patterned neighbour, or subtypes inside the cluster, look like a pattern of the gene "
                "itself. A pattern finer or much broader than 60 um can be missed. It looks inside one type only.",
    rates=Rates(planted=60, clean=60, caught=55, false_alarms=0, unable=9,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, gene: Any, unit: Any = None) -> TestResult:
    unit = unit_of(ctx, unit) if unit is not None else None
    gene = spelled(gene, ctx.expression.columns if ctx.expression is not None else ())
    subject = f"{gene} in {unit}" if unit else gene
    if ctx.cells is None:
        return no_table(CARD, subject, "cell positions")
    if ctx.expression is None:
        return no_table(CARD, subject, "expression per cell")
    if why := unusable(ctx, gene):
        return cannot(CARD, subject, f"{why}, so its pattern cannot be checked.", f"a marker result for {gene}")
    e = expressed(ctx)
    if not unit:
        rate = e.rates([gene])[gene]
        if rate.empty:
            return cannot(CARD, subject, "No cell has both a cluster and expression.", "expression for clustered cells")
        unit = str(rate.idxmax())
        subject = f"{gene} in {unit}"
    rng = np.random.default_rng(SEED)
    rows = np.flatnonzero(e.unit == unit)
    if len(rows) > MAX_CELLS:
        rows = np.sort(rng.choice(rows, MAX_CELLS, replace=False))
    settings = {"near_um": NEAR_UM, "permutations": PERMUTATIONS, "seed": SEED, "max_cells": MAX_CELLS,
                "min_z": MIN_Z, "min_likeness": MIN_LIKE, "clear": CLEAR}
    seen = e.seen(gene)[rows]
    n: dict[str, float] = {"cells": len(rows), "detected_pct": pct(seen.mean()) if len(rows) else 0.0}
    if len(rows) < MIN_CELLS or not MIN_RATE <= seen.mean() < 1:
        return cannot(CARD, subject, f"{gene} is detected in {n['detected_pct']:g}% of {len(rows)} measured {unit} cells, "
                      "which cannot show a pattern.", f"at least {MIN_CELLS} measured {unit} cells, with the gene "
                      "detected in some and not others", numbers=n | {"min_cells": MIN_CELLS}, settings=settings)
    # Compare with cells of like depth, so an area with better detection is not read as a pattern.
    # How MUCH of the gene, not only whether: a gene seen in nearly every cell still varies in level.
    level = np.log1p(e.x[gene].to_numpy()[rows])
    depth = pd.Series(e.depth[rows]).rank(pct=True).mul(10).clip(upper=9.99).astype(int).to_numpy()
    z = level - pd.Series(level).groupby(depth).transform("mean").to_numpy()
    i, j, _ = pairs(e.xy[rows], e.xy[rows], NEAR_UM)
    i, j = i[i < j], j[i < j]
    n["pairs"] = len(i)
    var = float((z ** 2).mean())
    if not len(i) or var == 0:
        return cannot(CARD, subject, f"Measured {unit} cells are too far apart to compare neighbours.",
                      f"more measured {unit} cells", numbers=n, settings=settings)
    like = float((z[i] * z[j]).mean() / var)
    draw, null = shuffler(depth, rng), np.empty(PERMUTATIONS)
    for p in range(PERMUTATIONS):
        s = z[draw()]
        null[p] = (s[i] * s[j]).mean() / var
    sd = max(float(null.std()), 1e-9)
    excess = like - float(null.mean())
    n |= {"likeness": round(excess, 3), "z": round(excess / sd, 1), "near_um": NEAR_UM}
    text = (f"Among {len(rows)} {unit} cells, neighbours within {NEAR_UM:g} um resemble each other in {gene} with a "
            f"score of {n['likeness']:g} (0 is no pattern, 1 is identical).")
    if excess >= MIN_LIKE and excess / sd >= MIN_Z:
        return result(CARD, subject, Outcome.ARGUES_AGAINST,
                      f"{text} The pattern remains inside this one cell type.", n, settings)
    if sd * 1.64 <= CLEAR and excess < MIN_LIKE:
        return result(CARD, subject, Outcome.SUPPORTS,
                      f"{text} Inside this cell type there is no pattern left.", n, settings)
    return cannot(CARD, subject, f"{text} A weak pattern could be missed with this many cells.",
                  f"more measured {unit} cells", numbers=n, settings=settings)
