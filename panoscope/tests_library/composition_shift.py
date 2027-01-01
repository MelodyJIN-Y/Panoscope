"""Did the mixture of cells change, rather than the gene?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panoscope.tests_library._spatial import arms, cannot, counts, no_table, pct, result, spelled, unit_of
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

MIN_SAMPLES = 2           # per condition, to have any idea of the spread
MIN_CHANGE = 0.25         # log2 units, about a fifth; a smaller change leaves nothing to explain
MIN_Z = 2.0               # and it must exceed twice its standard error
EXPLAINS = 0.60           # the mixture could account for at least this share of the change
DOES_NOT = 0.40           # or at most this share

CARD = Card(
    id="composition_shift", version="1",
    question="Could a change in which cells are present explain this gene's change in the cluster?",
    analyses=("differential-expression",), needs=("per-sample mean levels", "cell counts per sample"),
    params={"gene": "the gene (required)", "unit": "the cluster (required)",
            "condition": "the condition of interest", "reference": "the condition it is compared with"},
    cannot_answer="Per-sample mean levels or cell counts are missing, the values are effects rather than levels, "
                  "or the gene hardly changes.",
    can_mislead="It assumes stray signal grows in step with how much of the gene other cell types supply. It "
                "cannot see subtypes shifting inside the cluster itself. When the mixture and the gene both "
                "change, it can only say the mixture is large enough to matter.",
    rates=Rates(planted=60, clean=60, caught=56, false_alarms=1, unable=5,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, gene: Any, unit: Any, condition: Any = None, reference: Any = None) -> TestResult:
    unit, subject = unit_of(ctx, unit), f"{gene} in {unit}"
    if ctx.by_sample is None:
        return no_table(CARD, subject, "per-sample mean levels")
    if ctx.abundance is None:
        return no_table(CARD, subject, "cell counts per sample")
    t = ctx.by_sample
    gene = spelled(gene, t["gene"].unique())
    both = arms(t, condition, reference)
    if both is None:
        return cannot(CARD, subject, "It is not clear which two conditions to compare.", "the two conditions to compare")
    v = t[t["gene"] == gene].pivot_table(index="sample", columns="unit", values="value")
    k, cond = counts(ctx)
    v = v.reindex([s for s in k.index if s in v.index])
    others = [u for u in v.columns if u != unit and u in k]
    if unit not in v or not others:
        return cannot(CARD, subject, f"There are no per-sample levels of {gene} for {unit} and the other clusters.",
                      f"per-sample mean levels of {gene} in every cluster")
    if (v < 0).any().any():
        return cannot(CARD, subject, "The per-sample values are effects, not mean levels.",
                      "per-sample mean levels in every cluster")
    settings = {"min_change": MIN_CHANGE, "min_z": MIN_Z, "explains": EXPLAINS, "does_not": DOES_NOT,
                "condition": both[0], "reference": both[1]}
    share = k.div(k.sum(axis=1), axis=0).loc[v.index]
    level = v[others].mean()
    tiny = max(float(v.max().max()) * 1e-3, 1e-9)
    supply = np.log2((share[others] * level).sum(axis=1) + tiny)      # only the mixture moves here
    mine = np.log2(v[unit] + tiny).dropna()
    is_a, is_b = cond.reindex(mine.index) == both[0], cond.reindex(mine.index) == both[1]
    n: dict[str, float] = {f"samples_{both[0]}": int(is_a.sum()), f"samples_{both[1]}": int(is_b.sum())}
    if min(is_a.sum(), is_b.sum()) < MIN_SAMPLES:
        return cannot(CARD, subject, f"There are {int(is_a.sum())} {both[0]} and {int(is_b.sum())} {both[1]} samples "
                      f"with {gene} in {unit}; at least {MIN_SAMPLES} of each are needed.",
                      f"at least {MIN_SAMPLES} samples in each condition", numbers=n | {"needed": MIN_SAMPLES},
                      settings=settings)
    change = float(mine[is_a].mean() - mine[is_b].mean())
    se = float(np.sqrt(mine[is_a].var() / is_a.sum() + mine[is_b].var() / is_b.sum()))
    mix = supply.reindex(mine.index)
    moved = float(mix[is_a].mean() - mix[is_b].mean())
    n |= {"gene_fold": round(2 ** change, 2), "mixture_fold": round(2 ** moved, 2)}
    if abs(change) < max(MIN_CHANGE, MIN_Z * se):
        return cannot(CARD, subject, f"{gene} does not change clearly in {unit} ({n['gene_fold']:g}-fold), so there is "
                      "nothing for the mixture to explain.", "a clear change, or more samples per condition",
                      numbers=n, settings=settings)
    d_share = (share[is_a.reindex(share.index, fill_value=False)].mean()
               - share[is_b.reindex(share.index, fill_value=False)].mean())
    src = str((d_share[others] * level * np.sign(moved or 1)).idxmax())
    explained = moved / change
    n |= {"explained_pct": pct(np.clip(explained, 0, 1)), "source_share_change_pts": pct(d_share[src])}
    if level.max() < v[unit].mean():
        return result(CARD, subject, Outcome.ARGUES_AGAINST,
                      f"{gene} changes {n['gene_fold']:g}-fold in {unit}, and no other cell type carries more of it, so "
                      "a change in the mixture is not a likely source.", n, settings)
    text = (f"{gene} changes {n['gene_fold']:g}-fold in {unit}. The change in cell mixture alone alters how much of it "
            f"the other cell types supply {n['mixture_fold']:g}-fold, mostly through {src}.")
    if explained >= EXPLAINS:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} The mixture could explain most of the change.", n, settings)
    if explained <= DOES_NOT:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} The mixture is too small to explain it.", n, settings)
    return cannot(CARD, subject, f"{text} The mixture could explain part of it.",
                  f"{gene} measured in {unit} cells away from {src}", numbers=n, settings=settings)
