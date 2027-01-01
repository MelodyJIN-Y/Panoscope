"""Are two cell types next to each other more than chance and shared location explain?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    SEED, cannot, no_table, pairs, positions, result, shuffler, two_units,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

DISTANCE_UM = 20.0        # neighbours: centres within about one and a half cell widths
BLOCK_UM = 100.0          # shuffling inside a block this wide keeps the tissue region fixed
PERMUTATIONS = 100        # enough for a stable mean and spread
MIN_CELLS = 30            # of each type
MIN_EXPECTED = 20         # pairs expected by chance; with fewer, a 25% excess is within noise
MIN_RATIO = 1.25          # at least a quarter more pairs than chance; small excesses follow from patchy tissue
NO_EXCESS = 1.10          # within 10% of chance counts as none
MIN_Z = 3.0               # excess over chance, in standard deviations of the shuffles

CARD = Card(
    id="chance_adjacency", version="2",
    question="Are these two cell types neighbours only because both are common in the same place?",
    analyses=("neighbourhood-analysis",), needs=("cells",),
    params={"unit": "one cluster (required)", "other": "the other cluster (required)",
            "distance_um": "how close counts as neighbours, in micrometres (default 20)"},
    cannot_answer="A type has fewer than 30 cells, or too few pairs are expected by chance, or the excess is small, or "
                  "nearly all the other cells around the first type are of the second.",
    can_mislead="Structures smaller than a 100 um block, such as a duct wall, can still look like adjacency. "
                "Where the second type is most of what lies around the first, adjacency is hard to see. "
                "It holds the first type still and shuffles the rest, so swapping the two can change a borderline "
                "answer. Being next to each other is not contact or interaction.",
    rates=Rates(planted=60, clean=60, caught=52, false_alarms=0, unable=8,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, other: Any, distance_um: Any = DISTANCE_UM) -> TestResult:
    unit, other = two_units(ctx, unit, other)
    subject, r = f"{unit} next to {other}", float(distance_um)
    if not 0 < r <= BLOCK_UM:
        raise CannotRun(f"distance_um must be above 0 and at most {BLOCK_UM:g}")
    if ctx.cells is None:
        return no_table(CARD, subject, "cell positions")
    lab, xy = ctx.cells["cluster"].astype(str).to_numpy(), positions(ctx.cells)
    a, b = lab == unit, lab == other
    n: dict[str, float] = {"unit_cells": int(a.sum()), "other_cells": int(b.sum()), "distance_um": r}
    settings = {"distance_um": r, "block_um": BLOCK_UM, "permutations": PERMUTATIONS, "seed": SEED,
                "min_ratio": MIN_RATIO, "no_excess": NO_EXCESS, "min_z": MIN_Z}
    if min(a.sum(), b.sum()) < MIN_CELLS:
        return cannot(CARD, subject, f"There are {int(a.sum())} {unit} and {int(b.sum())} {other} cells, too few to "
                      "judge.", f"at least {MIN_CELLS} cells of each type", numbers=n | {"min_cells": MIN_CELLS},
                      settings=settings)
    i, j, _ = pairs(xy, xy, r)
    i, j = i[i != j], j[i != j]
    block = pd.factorize(pd.MultiIndex.from_arrays(list((xy // BLOCK_UM).T)))[0]
    # ``unit`` stays where it is and every other cell is shuffled among the places left. Moving both
    # would let one type's own clumps count as avoidance of the other.
    free = np.flatnonzero(~a)
    near = np.searchsorted(free, j[a[i] & ~a[j]])            # cells beside a ``unit`` cell, as rows of ``free``
    draw, theirs, null = shuffler(block[free], np.random.default_rng(SEED)), b[free], []
    for _ in range(PERMUTATIONS):
        null.append(np.count_nonzero(theirs[draw()][near]))
    local, sd = float(np.mean(null)), float(np.std(null))
    got = int(np.count_nonzero(a[i] & b[j]))
    anywhere = len(near) * float(theirs.mean())              # the mean of a tissue-wide shuffle
    n |= {"pairs": got, "expected_anywhere": round(anywhere, 1), "expected_same_place": round(local, 1)}
    if max(anywhere, local) < MIN_EXPECTED:
        return cannot(CARD, subject, f"Chance alone would give only {n['expected_same_place']:g} neighbouring pairs, too "
                      "few to compare with.", "more cells of both types", numbers=n, settings=settings)
    # Two types that rarely share a block have no local chance to compare with; the tissue-wide one stands in.
    base, sd = (local, sd) if local >= MIN_EXPECTED else (anywhere, max(sd, anywhere ** 0.5))
    # The most pairs that a shuffle could give: inside a block without ``other`` it can give none.
    most = int(np.isin(block[free][near], block[b]).sum()) if local >= MIN_EXPECTED else len(near)
    ratio, z = got / base, (got - base) / max(sd, 1e-9)
    n |= {"ratio_anywhere": round(got / max(anywhere, 1e-9), 2), "ratio_same_place": round(ratio, 2), "z": round(z, 1)}
    text = (f"{unit} and {other} form {got} neighbouring pairs within {r:g} um. Shuffling the cells around {unit} inside the "
            f"same small area gives {n['expected_same_place']:g}; shuffling across the tissue gives {n['expected_anywhere']:g}.")
    if ratio >= MIN_RATIO and z >= MIN_Z:
        return result(CARD, subject, Outcome.ARGUES_AGAINST,
                      f"{text} They sit together more than sharing the area explains.", n, settings)
    if most < MIN_RATIO * base:
        return cannot(CARD, subject, f"{text} Nearly all the other cells there are {other}, so shuffling them could not show "
                      "a difference.", f"tissue where other cell types also lie around {unit}",
                      numbers=n | {"most_possible": most}, settings=settings)
    if ratio < NO_EXCESS:
        shared = got / max(anywhere, 1e-9) >= MIN_RATIO
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} " + (
            "Sharing the same area is enough to explain it." if shared else "That is no more than chance."), n, settings)
    return cannot(CARD, subject, f"{text} The excess is too small to call.",
                  "more cells of both types, or more samples", numbers=n, settings=settings)
