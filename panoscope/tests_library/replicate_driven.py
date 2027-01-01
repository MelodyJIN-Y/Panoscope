"""Does one sample cause the difference between conditions?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panoscope.tests_library._spatial import arms, cannot, counts, no_table, pct, result, spelled, unit_of
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

MIN_SAMPLES = 3           # per condition: with two, leaving one out leaves no comparison
FALLS = 0.50              # driven: without one sample, under half of the difference is left
STAYS = 0.60              # not driven: at least this much is left whichever sample is dropped

CARD = Card(
    id="replicate_driven", version="1",
    question="Does the difference between conditions come from one sample?",
    analyses=("differential-expression", "differential-abundance"),
    needs=("per-sample values", "three samples per condition"),
    params={"unit": "the cluster (required)", "gene": "the gene; leave out to check the cluster's abundance",
            "condition": "the condition of interest", "reference": "the condition it is compared with"},
    cannot_answer="A condition has fewer than three samples, or there are more than two conditions and none was "
                  "chosen, or the drop is borderline.",
    can_mislead="With only three samples a condition, a real but uneven change can look driven by one sample. A "
                "change that is only noise also depends on single samples. It cannot separate condition from "
                "batch when every sample of a condition came from one batch.",
    rates=Rates(planted=60, clean=60, caught=53, false_alarms=0, unable=6,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, gene: Any = None, condition: Any = None, reference: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    table = ctx.by_sample if gene is not None else ctx.abundance
    subject = f"{gene} in {unit}" if gene is not None else f"abundance of {unit}"
    if table is None:
        return no_table(CARD, subject, "per-sample values" if gene is not None else "cell counts per sample")
    both = arms(table, condition, reference)
    if both is None:
        return cannot(CARD, subject, "It is not clear which two conditions to compare.", "the two conditions to compare")
    if gene is not None:
        gene = spelled(gene, table["gene"].unique())
        t = table[(table["gene"] == gene) & (table["unit"] == unit)].dropna(subset=["value"])
        v, cond = t.groupby("sample")["value"].mean(), t.groupby("sample")["condition"].first().astype(str)
    else:
        k, cond = counts(ctx)
        mine = k[unit] if unit in k else 0 * k.sum(axis=1)
        v = np.log((mine + 0.5) / (k.sum(axis=1) - mine + 0.5))       # share, on a scale where halving = doubling
    a, b = (v[cond.reindex(v.index) == c] for c in both)
    n = {f"samples_{both[0]}": len(a), f"samples_{both[1]}": len(b)}
    settings = {"min_samples": MIN_SAMPLES, "falls": FALLS, "stays": STAYS, "condition": both[0], "reference": both[1]}
    if min(len(a), len(b)) < MIN_SAMPLES:
        return cannot(CARD, subject, f"There are {len(a)} {both[0]} and {len(b)} {both[1]} samples; at least "
                      f"{MIN_SAMPLES} of each are needed.", f"at least {MIN_SAMPLES} samples in each condition",
                      numbers=n | {"needed": MIN_SAMPLES}, settings=settings)
    full = float(a.mean() - b.mean())
    if abs(full) < 1e-9:
        return cannot(CARD, subject, f"{subject} does not differ between {both[0]} and {both[1]}.",
                      "a difference to explain", numbers=n, settings=settings)
    left = {s: float(a.drop(s, errors="ignore").mean() - b.drop(s, errors="ignore").mean()) / full
            for s in sorted([*a.index, *b.index], key=str)}
    worst = min(left, key=left.get)            # type: ignore[arg-type]
    n |= {"difference": round(full, 3), "kept_pct": pct(left[worst])}
    text = (f"The difference between {both[0]} and {both[1]} is {n['difference']:g}. Leaving out sample {worst} "
            + (f"leaves {n['kept_pct']:g}% of it" if left[worst] >= 0 else "reverses it")
            + ", the largest effect of any one sample.")
    if left[worst] < FALLS:
        return result(CARD, subject, Outcome.SUPPORTS, text, n, settings)
    if left[worst] >= STAYS:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, text, n, settings)
    return cannot(CARD, subject, f"{text} That is borderline.", "more samples in each condition",
                  numbers=n, settings=settings)
