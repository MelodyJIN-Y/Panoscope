"""Is a change in share only another type's change?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panoscope.tests_library._spatial import arms, cannot, counts, no_table, result, unit_of
from panoscope.tests_library.base import Card, Outcome, Rates, TestContext, TestResult

MIN_SAMPLES = 2           # per condition, to have any idea of the spread
MIN_TYPES = 4             # the reference is the typical other type; with fewer there is none
MIN_CHANGE = 0.25         # log2 units, about a fifth; a smaller change in share needs no explaining
MIN_Z = 2.0               # and it must exceed twice its standard error
FALLS = 0.40              # shared total: under this part of the change is left against the reference
STAYS = 0.60              # its own change: at least this part is left

CARD = Card(
    id="shared_total", version="1",
    question="Did this cell type's share change only because another type grew or shrank?",
    analyses=("differential-abundance",), needs=("cell counts per sample",),
    params={"unit": "the cluster (required)", "condition": "the condition of interest",
            "reference": "the condition it is compared with"},
    cannot_answer="There are fewer than four clusters or two samples per condition, or the share hardly changes.",
    can_mislead="It assumes most cell types did not change. If half or more did, the reference moves with them "
                "and the answer can be backwards. It never gives absolute cell numbers.",
    rates=Rates(planted=60, clean=60, caught=52, false_alarms=0, unable=7,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any, condition: Any = None, reference: Any = None) -> TestResult:
    unit = unit_of(ctx, unit)
    subject = f"abundance of {unit}"
    if ctx.abundance is None:
        return no_table(CARD, subject, "cell counts per sample")
    both = arms(ctx.abundance, condition, reference)
    if both is None:
        return cannot(CARD, subject, "It is not clear which two conditions to compare.", "the two conditions to compare")
    k, cond = counts(ctx)
    n: dict[str, float] = {"clusters": k.shape[1]}
    n |= {f"samples_{c}": int((cond == c).sum()) for c in both}
    settings = {"min_types": MIN_TYPES, "min_change": MIN_CHANGE, "min_z": MIN_Z, "falls": FALLS, "stays": STAYS,
                "condition": both[0], "reference": both[1], "compared_with": "median of the other clusters"}
    if k.shape[1] < MIN_TYPES or min((cond == c).sum() for c in both) < MIN_SAMPLES or unit not in k:
        return cannot(CARD, subject, f"There are counts for {k.shape[1]} clusters in {int((cond == both[0]).sum())} "
                      f"{both[0]} and {int((cond == both[1]).sum())} {both[1]} samples, too few to tell one type's "
                      "change from another's.",
                      f"counts for {unit} among at least {MIN_TYPES} clusters, in {MIN_SAMPLES} samples per condition",
                      numbers=n, settings=settings)
    share = np.log2((k + 0.5).div((k + 0.5).sum(axis=1), axis=0))

    def change(t):
        a, b = t[cond == both[0]], t[cond == both[1]]
        return a.mean() - b.mean(), np.sqrt(a.var() / len(a) + b.var() / len(b))

    every, _ = change(share)
    full, se = float(every[unit]), float(change(share[unit])[1])
    typical = float(every.drop(unit).median())         # how the typical other type's share moved
    own = full - typical
    mover = str((every.drop(unit) - typical).abs().idxmax())
    n |= {"share_fold": round(2 ** full, 2), "against_typical_fold": round(2 ** own, 2)}
    if abs(full) < max(MIN_CHANGE, MIN_Z * se):
        return cannot(CARD, subject, f"The share of {unit} does not change clearly ({n['share_fold']:g}-fold).",
                      "a clear change in share, or more samples per condition", numbers=n, settings=settings)
    n["mover_fold"] = round(2 ** float(every[mover]), 2)
    text = (f"The share of {unit} changes {n['share_fold']:g}-fold. Measured against the typical other cell type it "
            f"changes {n['against_typical_fold']:g}-fold.")
    kept = own / full
    if kept < FALLS:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} The other shares moved with it, while {mover} changed "
                      f"{n['mover_fold']:g}-fold.", n, settings)
    if kept >= STAYS:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} The change is mostly its own.", n, settings)
    return cannot(CARD, subject, f"{text} Part of the change is its own and part is shared.",
                  "absolute cell counts per area of tissue", numbers=n, settings=settings)
