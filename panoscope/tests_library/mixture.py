"""Are two groups of cells mixed in this cluster?"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import (
    Expr, cannot, expressed, in_words, no_table, pct, result, two_units, unit_of, unusable,
)
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

N_GENES = 8               # genes per side taken from the data; more adds noise, fewer misses sparse cells
MIN_GAP = 0.10            # a separating gene differs by at least 10 points in detection
MIN_GENES = 3             # per side; two sparse genes cannot place a cell
MIN_CELLS = 50            # below this, 10% of a cluster is under five cells
SURE = 0.9                # a cell is counted only when it is placed this clearly
MIN_POWER = 0.5           # at least half of the other cluster's own cells must be recognisable
MIXED = 0.08              # above the few percent of stray cells every clustering has
NOT_MIXED = 0.05          # at or below that stray level
ALL_OTHER = 0.95          # nearly every cell looks like the other type: one population, not two
# Splitting the cluster with no other cluster to compare with. Each group must have genes of its own:
# depth, stress or the cell cycle add genes to one side only.
SPLIT_GENES = 3           # per side, as above
SPLIT_GAP = 0.30          # detected in at least 30 points more of its own group
SPLIT_LEFT = 0.40         # and in the other group at no more than 40% of that rate
AT_SOURCE = 0.80          # and as often as in any other cluster; bleed always arrives weaker than its source
STARTS = 3                # directions tried as a first guess at the split
SETTLED = 1e-4            # both searches stop when no cell's placing moves by more than this

CARD = Card(
    id="mixture", version="2",
    question="Does this cluster hold two separate groups of cells?",
    analyses=("marker-analysis",), needs=("cells", "expression"),
    params={"unit": "the cluster in doubt (required)",
            "other": "the cluster whose cells may be mixed in; without it, every other cluster is tried, and a "
                     "split of its own"},
    cannot_answer="Too few cells, or too few measured genes to tell the two groups apart, or the share found is "
                  "between the two limits. Asked about a cluster alone: any other cluster it cannot rule out.",
    can_mislead="Two states of one cell type can split as clearly as two types, so read the genes that separate "
                "the groups. A mixed-in group with fewer than three measured genes of its own, or under 8% of the "
                "cluster, is missed. A type that has no cluster of its own is often missed at 10% of the cells, and "
                "sometimes at 25%. Doublets that carry both sets of genes count as one population.",
    rates=Rates(planted=60, clean=60, caught=59, false_alarms=0, unable=1,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, other: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    if other is not None:
        unit, other = two_units(ctx, unit, other)
    subject = f"{unit} vs {other}" if other else unit
    if ctx.cells is None:
        return no_table(CARD, subject, "cell clusters")
    if ctx.expression is None:
        return no_table(CARD, subject, "expression per cell")
    e = expressed(ctx)
    genes = [g for g in e.x.columns if not unusable(ctx, g)]
    rate = e.rates(genes)
    alone = _split(e, rate, unit)
    if other is None:
        return _any_other(ctx, e, rate, unit, alone)
    named = _compare(e, rate, unit, other, subject)
    if alone.outcome is not Outcome.SUPPORTS or named.outcome is Outcome.SUPPORTS:
        return named
    # The question is about ``other``. A split of another kind is worth saying, and does not answer it.
    return _join(named, alone, f"{named.summary} Apart from that, {alone.summary}")


def _join(r: TestResult, also: TestResult, summary: str) -> TestResult:
    return replace(r, summary=summary, numbers=tuple((dict(also.numbers) | dict(r.numbers)).items()),
                   settings=tuple((dict(also.settings) | dict(r.settings)).items()))


def _any_other(ctx: TestContext, e: Expr, rate: pd.DataFrame, unit: str, alone: TestResult) -> TestResult:
    """A mixture can hide from a search for a split, so ask about every other cluster too."""
    size = pd.Series(e.unit).value_counts()
    big = [u for u in ctx.units if size.get(u, 0) >= MIN_CELLS]
    found = {u: _compare(e, rate, unit, u, unit) for u in big if u != unit} if unit in big else {}
    like = {u: dict(r.numbers).get("like_other_pct", 0.0) for u, r in found.items()}
    if mixed := [u for u, r in found.items() if r.outcome is Outcome.SUPPORTS]:
        r = found[max(mixed, key=lambda u: like[u])]
        return _join(alone, r, f"{alone.summary} {r.summary}") if alone.outcome is Outcome.SUPPORTS else r
    if alone.outcome is Outcome.SUPPORTS:
        return alone
    unsure = [u for u, r in found.items() if r.outcome is Outcome.CANNOT_TELL]
    if alone.outcome is Outcome.CANNOT_TELL or not found:
        return alone
    if unsure:
        return cannot(CARD, unit, f"{alone.summary} Cells of {in_words(unsure)} could be mixed in and go unseen.",
                      f"more measured genes that separate {unit} from {in_words(unsure)}",
                      numbers=dict(alone.numbers), settings=dict(alone.settings) | dict(found[unsure[0]].settings))
    top = max(like, key=lambda u: like[u])
    r = _join(found[top], alone, f"{alone.summary} At most {like[top]:g}% of them look like cells of any one of the "
              f"{len(found)} other clusters with enough cells to compare. A cell type with no such cluster here could "
              "still be missed.")
    return replace(r, numbers=(*r.numbers, ("clusters_compared", float(len(found)))))


def _split(e: Expr, rate: pd.DataFrame, unit: str) -> TestResult:
    """Two free groups inside ``unit``: does each have genes of its own?"""
    a = e.unit == unit
    n: dict[str, float] = {"unit_cells": int(a.sum())}
    settings = {"split_genes": SPLIT_GENES, "split_gap": SPLIT_GAP, "split_left": SPLIT_LEFT,
                "at_source": AT_SOURCE, "mixed_at": MIXED, "starts": STARTS}
    if a.sum() < MIN_CELLS:
        return cannot(CARD, unit, f"There are {int(a.sum())} measured {unit} cells, too few to look for two groups.",
                      f"at least {MIN_CELLS} measured cells in {unit}",
                      numbers=n | {"min_cells": MIN_CELLS}, settings=settings)
    vary = [g for g in rate.columns if 0.03 <= rate.at[unit, g] <= 0.97]
    if len(vary) < 2 * SPLIT_GENES:
        return cannot(CARD, unit, f"Only {len(vary)} measured genes vary between {unit} cells.",
                      "more measured genes that vary inside the cluster", numbers=n | {"varying_genes": len(vary)},
                      settings=settings)
    seen = (e.x.loc[a, vary] > 0).to_numpy()
    elsewhere = rate[vary].drop(unit).max().fillna(0).to_numpy()
    # First guesses: the main directions along which cells of like depth differ.
    depth = pd.Series(e.depth[a]).rank(pct=True).mul(10).clip(upper=9.99).astype(int).to_numpy()
    z = seen - pd.DataFrame(seen.astype(float)).groupby(depth).transform("mean").to_numpy()
    z /= np.maximum(z.std(0), 1e-9)
    ways = np.linalg.eigh(z.T @ z / len(z))[1]
    best: tuple[int, list[str], list[str], float] = (-1, [], [], 0.0)
    for k in range(1, STARTS + 1):
        in_1 = 1.0 * (z @ ways[:, -k] > 0)
        for _ in range(60):
            w, before = float(np.clip(in_1.mean(), 0.01, 0.99)), in_1
            p1, p0 = (np.clip((m @ seen + 0.5) / (m.sum() + 1), 0.02, 0.98) for m in (in_1, 1.0 - in_1))
            in_1 = _posterior(seen, (p0, p1, w))
            if np.abs(in_1 - before).max() < SETTLED:
                break
        own = [[vary[g] for g in np.argsort(q - p, kind="stable")
                if p[g] - q[g] >= SPLIT_GAP and q[g] <= SPLIT_LEFT * p[g] and p[g] >= AT_SOURCE * elsewhere[g]]
               for p, q in ((p1, p0), (p0, p1))]
        share = float((in_1 > 0.5).mean())
        if share > 0.5:                                      # the smaller group first
            own, share = own[::-1], 1 - share
        if share >= MIXED and min(map(len, own)) > best[0]:
            best = (min(map(len, own)), own[0], own[1], share)
    score, small, large, share = best
    n |= {"smaller_group_pct": pct(share), "smaller_group_cells": round(share * a.sum()),
          "smaller_group_genes": len(small), "larger_group_genes": len(large)}
    if score >= SPLIT_GENES:
        return result(CARD, unit, Outcome.SUPPORTS,
                      f"{unit} splits into two groups with different genes: {n['smaller_group_pct']:g}% of cells "
                      f"({n['smaller_group_cells']} of {n['unit_cells']}) carry {in_words(small)}, and the rest carry "
                      f"{in_words(large)}.", n, settings)
    if score > 0:
        return cannot(CARD, unit, f"{unit} may split into two groups, but too few measured genes mark each one "
                      f"({len(small)} and {len(large)}).", "more measured genes that differ inside the cluster",
                      numbers=n, settings=settings)
    return result(CARD, unit, Outcome.ARGUES_AGAINST, f"The {n['unit_cells']} measured {unit} cells do not split into "
                  "two groups that each have genes of their own.", n, settings)


def _compare(e: Expr, rate: pd.DataFrame, unit: str, other: str, subject: str) -> TestResult:
    """How many ``unit`` cells look like cells of the named cluster?"""
    a, b = e.unit == unit, e.unit == other
    n: dict[str, float] = {"unit_cells": int(a.sum()), "other_cells": int(b.sum())}
    settings = {"sure": SURE, "mixed_at": MIXED, "not_mixed_at": NOT_MIXED, "min_power": MIN_POWER,
                "genes_per_side": N_GENES, "min_gap": MIN_GAP}
    if min(a.sum(), b.sum()) < MIN_CELLS:
        return cannot(CARD, subject, f"There are {int(a.sum())} measured {unit} cells and {int(b.sum())} "
                      f"{other} cells, too few to look for two groups.",
                      f"at least {MIN_CELLS} measured cells in each cluster",
                      numbers=n | {"min_cells": MIN_CELLS}, settings=settings)
    gap = (rate.loc[other] - rate.loc[unit]).sort_values(kind="stable")
    own = [g for g in gap.index if -gap[g] >= MIN_GAP][:N_GENES]
    theirs = [g for g in gap.index[::-1] if gap[g] >= MIN_GAP][:N_GENES]
    n |= {"unit_genes": len(own), "other_genes": len(theirs)}
    if min(len(own), len(theirs)) < MIN_GENES:
        return cannot(CARD, subject, f"Too few measured genes separate {unit} from {other} "
                      f"({len(own)} and {len(theirs)}).", f"more measured genes that differ between {unit} and "
                      f"{other}", numbers=n, settings=settings)

    seen = (e.x[own + theirs] > 0).to_numpy()
    like, fit = _place(seen[a], seen[b])
    found = float((like > SURE).mean())
    # Could a mixture worth reporting have been seen? Ask as if that many cells were mixed in.
    power = float((_posterior(seen[b], (*fit[:2], max(fit[2], MIXED))) > SURE).mean())
    both = float(((seen[a][:, :len(own)].mean(1) >= 0.3) & (seen[a][:, len(own):].mean(1) >= 0.3)).mean())
    n |= {"like_other_pct": pct(found), "like_other_cells": int((like > SURE).sum()),
          "recognised_pct": pct(power), "both_pct": pct(both)}
    if power < MIN_POWER:
        return cannot(CARD, subject, f"The measured genes recognise only {n['recognised_pct']:g}% of {other}'s own "
                      f"cells, so a group of them inside {unit} could be missed.",
                      f"more measured genes that separate {unit} from {other}", numbers=n, settings=settings)
    text = (f"{n['like_other_pct']:g}% of {unit} cells ({n['like_other_cells']} of {n['unit_cells']}) look like "
            f"{other} cells: they carry its genes ({in_words(theirs, 3)}) without those of {unit} "
            f"({in_words(own, 3)}).")
    if found > ALL_OTHER:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} That is nearly all of them, so the question "
                      "is whether the two clusters are one type, not a mixture.", n, settings)
    if found >= MIXED:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} They form a separate group.", n, settings)
    if found <= NOT_MIXED:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} That is no more than the stray cells any "
                      "clustering has.", n, settings)
    return cannot(CARD, subject, f"{text} That is too small to separate from stray cells.",
                  f"more measured {unit} cells, or a finer clustering", numbers=n, settings=settings)


def _posterior(seen: np.ndarray, fit: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    mine, theirs, w = fit
    llr = (seen * np.log(theirs / mine) + ~seen * np.log((1 - theirs) / (1 - mine))).sum(1)
    return 1 / (1 + np.exp(-np.clip(llr + np.log(w / (1 - w)), -50, 50)))


def _place(unit: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, float]]:
    """Two groups in ``unit``: one fixed to the other cluster's detection rates, one free (EM)."""
    theirs = np.clip(other.mean(0), 0.02, 0.98)
    mine, w = np.clip(unit.mean(0), 0.02, 0.98), 0.2
    like = np.zeros(len(unit))
    for _ in range(60):
        before, like = like, _posterior(unit, (mine, theirs, w))
        w = float(np.clip(like.mean(), 0.001, 0.999))
        mine = np.clip(((1 - like) @ unit + 0.5) / ((1 - like).sum() + 1), 0.02, 0.98)
        if np.abs(like - before).max() < SETTLED:
            break
    return like, (mine, theirs, w)
