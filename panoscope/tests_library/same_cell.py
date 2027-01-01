"""Do these genes occur in the same cells?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    SEED, cannot, expressed, in_words, no_table, result, shuffler, spelled, split, unit_of, unusable,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

PERMUTATIONS = 100        # enough for a stable mean and spread
MAX_CELLS = 10_000        # sampled above this, to stay within seconds
MIN_EXPECTED = 40         # shared detections expected by chance; fewer cannot show a 20% excess
MIN_Z = 3.0               # excess over chance, in standard deviations of the shuffles
MIN_EXCESS = 1.10         # at least 10% more shared detections than chance
NO_EXCESS = 1.10          # none: even the upper end of the excess is under this (depth alone leaves about 4%)
MIN_ROOM = 1.30           # genes seen in most cells cannot share many more than chance, however linked they are

CARD = Card(
    id="same_cell", version="3",
    question="Do these genes fail to occur in the same cells more than chance, once cell type is allowed for?",
    analyses=("marker-analysis", "gene-set-analysis", "gene-coexpression"),
    needs=("cells", "expression"),
    params={"genes": "two or more genes, separated by commas (required)",
            "unit": "one cluster; by default every cluster, each compared within itself"},
    cannot_answer="Fewer than two of the genes can be used here, or they are detected too rarely for shared "
                  "detections to be counted, or in so many cells that sharing is no more than chance would give.",
    can_mislead="Bleed from one neighbour carrying all the genes makes them look shared. Subtypes hidden inside a "
                "cluster also make genes occur together. Sparse detection hides weak sharing.",
    rates=Rates(planted=60, clean=60, caught=55, false_alarms=0, unable=10,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, genes: Any, unit: Any = None) -> TestResult:
    unit = unit_of(ctx, unit) if unit is not None else None
    asked = split(genes)
    if len(asked) < 2:
        raise CannotRun("same_cell needs at least two genes")
    subject = f"{in_words(asked)} in {unit or 'all clusters'}"
    if ctx.cells is None:
        return no_table(CARD, subject, "cell clusters")
    if ctx.expression is None:
        return no_table(CARD, subject, "expression per cell")
    asked = tuple(dict.fromkeys(spelled(g, ctx.expression.columns) for g in asked))
    why = [unusable(ctx, g) for g in asked]
    use = [g for g, w in zip(asked, why) if not w]
    if len(use) < 2:
        return cannot(CARD, subject, f"Fewer than two of these genes can be used: {'; '.join(filter(None, why))}.",
                      "at least two usable genes from this group")
    e = expressed(ctx)
    rng = np.random.default_rng(SEED)
    rows = np.flatnonzero(e.unit == unit) if unit else np.arange(len(e.unit))
    if not len(rows):
        return cannot(CARD, subject, "No cell here has both a cluster and expression.",
                      f"expression for {unit or 'clustered'} cells")
    if len(rows) > MAX_CELLS:
        rows = np.sort(rng.choice(rows, MAX_CELLS, replace=False))
    settings = {"seed": SEED, "permutations": PERMUTATIONS, "max_cells": MAX_CELLS, "min_z": MIN_Z,
                "min_excess": MIN_EXCESS, "no_excess": NO_EXCESS, "min_room": MIN_ROOM,
                "compared_within": "cluster and genes per cell"}
    seen = (e.x[use].to_numpy()[rows] > 0)
    # Cells with more genes detected share more of everything, so shuffle among cells of like depth.
    # Depth leaves out the genes in question, which would otherwise explain themselves away.
    other = pd.Series(e.depth[rows] - seen.sum(1))
    group = pd.Series(e.unit[rows])
    tenth = other.groupby(group.to_numpy()).rank(pct=True, method="average").mul(10).clip(upper=9.99).astype(int)
    strata = pd.factorize(group + "/" + tenth.astype(str))[0]

    def shared(m: np.ndarray) -> float:
        k = m.sum(1)
        return float((k * (k - 1) / 2).sum())

    got, draw = shared(seen), shuffler(strata, rng)
    null = np.array([shared(np.column_stack([seen[draw(), j] for j in range(len(use))]))
                     for _ in range(PERMUTATIONS)])
    want, sd = float(null.mean()), float(null.std())
    n = {"shared": int(got), "expected": round(want, 1), "cells": len(rows), "genes_used": len(use),
         "genes_asked": len(asked)}
    if want < MIN_EXPECTED:
        return cannot(CARD, subject, f"These genes are detected too rarely: only {n['expected']:g} shared detections "
                      f"are expected by chance in {len(rows)} cells.",
                      "more measured cells, or genes detected more often", numbers=n, settings=settings)
    ratio, z = got / want, (got - want) / max(sd, 1e-9)
    n |= {"ratio": round(ratio, 2), "z": round(z, 1)}
    text = (f"{len(use)} of {len(asked)} genes could be used. They are detected together {n['ratio']:g} times as "
            f"often as chance ({n['shared']} against {n['expected']:g}) in {len(rows)} cells.")
    if z >= MIN_Z and ratio >= MIN_EXCESS:
        return result(CARD, subject, Outcome.ARGUES_AGAINST,
                      f"{text} They tend to occur in the same cells.", n, settings)
    # The most that could be shared: the rarer gene of each pair only ever in cells with the other one.
    k = pd.DataFrame(seen).groupby(strata).sum().to_numpy()
    room = sum(np.minimum(k[:, i], k[:, j]).sum() for j in range(len(use)) for i in range(j)) / want
    n["most_possible"] = round(room, 2)
    if room < MIN_ROOM:
        return cannot(CARD, subject, f"{text} The genes are detected in so many of these cells that {n['most_possible']:g} "
                      "times is the most there could be, so a link between them would not show.",
                      "genes detected in fewer of these cells, or counts to compare their levels", numbers=n,
                      settings=settings)
    if ratio + 1.64 * sd / want < NO_EXCESS:
        return result(CARD, subject, Outcome.SUPPORTS,
                      f"{text} Nothing beyond cell type links them.", n, settings)
    return cannot(CARD, subject, f"{text} The excess is too small to call.",
                  "more measured cells", numbers=n, settings=settings)
