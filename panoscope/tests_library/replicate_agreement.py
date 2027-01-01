"""Does the result hold in each sample?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import cannot, in_words, no_table, result, spelled, unit_of
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

MIN_SAMPLES = 3           # two samples can agree by luck half of the time
MATERIAL = 0.25           # a sample agrees when its effect is at least a quarter of the largest
PRESENT = 0.20            # a group is present in a sample at a fifth or more of its best share
MIN_CELLS = 50            # cells a sample needs before a group missing from it means anything
HOLDS = 0.75              # agrees in at least three quarters of samples
FAILS = 0.60              # agrees in fewer than this share

CARD = Card(
    id="replicate_agreement", version="1",
    question="Does this result fail to hold when each sample is looked at alone?",
    # Not for a change between conditions: samples of the other condition would count as failures to agree.
    analyses=("marker-analysis", "gene-set-analysis", "neighbourhood-analysis", "cell-communication",
              "gene-coexpression", "spatial-domains", "spatially-variable-genes"),
    needs=("several samples",),
    params={"unit": "a cluster", "gene": "a gene reported in that cluster",
            "domain": "a tissue region, instead of a cluster"},
    cannot_answer="There are fewer than three samples, or agreement is between the two limits.",
    can_mislead="Samples from one patient or one slide are not independent, so they agree too easily. A real "
                "difference between patients looks like a failure to replicate.",
    rates=Rates(planted=60, clean=60, caught=58, false_alarms=0, unable=0,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, unit: Any = None, gene: Any = None, domain: Any = None) -> TestResult:
    unit = unit_of(ctx, unit) if unit is not None else None
    if (unit is None) == (domain is None) or (gene is not None and unit is None):
        raise CannotRun("replicate_agreement needs a unit (with or without a gene), or a domain")
    settings = {"min_samples": MIN_SAMPLES, "material": MATERIAL, "present": PRESENT, "holds": HOLDS,
                "fails": FAILS, "min_cells": MIN_CELLS}
    if gene is not None:
        subject, t = f"{gene} in {unit}", ctx.by_sample
        if t is None:
            return no_table(CARD, subject, "per-sample values")
        gene = spelled(gene, t["gene"].unique())
        v = t[t["gene"] == gene].pivot_table(index="sample", columns="unit", values="value")
        if unit not in v:
            return cannot(CARD, subject, f"There are no per-sample values for {gene} in {unit}.",
                          f"per-sample values for {gene} in {unit}")
        # A mean needs the other clusters to say which way it points; a lone effect carries its sign.
        rest = v.drop(columns=unit)
        effect = (v[unit] - rest.mean(axis=1) if rest.shape[1] else v[unit]).dropna()
        way = np.sign(effect.mean()) or 1.0
        holds = effect * way >= max(MATERIAL * float((effect * way).max()), 1e-12)
        said = "points the same way, by a comparable amount,"
    else:
        subject = str(unit or domain)
        share = _shares(ctx, unit, domain)
        if isinstance(share, str):
            return no_table(CARD, subject, share)
        holds = share >= max(PRESENT * float(share.max() if len(share) else 0), 1e-12)
        said = "is present at a comparable share"
    k, m = int(holds.sum()), len(holds)
    n = {"samples": m, "holds_in": k}
    if m < MIN_SAMPLES:
        return cannot(CARD, subject, f"There are {m} usable samples; at least {MIN_SAMPLES} are needed.",
                      f"at least {MIN_SAMPLES} samples", numbers=n | {"needed": MIN_SAMPLES}, settings=settings)
    text = f"{subject} {said} in {k} of {m} samples."
    if k < m:
        text += f" Not in {in_words(map(str, holds.index[~holds]))}."
    if k / m >= HOLDS:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, text, n, settings)
    if k / m < FAILS:
        return result(CARD, subject, Outcome.SUPPORTS, text, n, settings)
    return cannot(CARD, subject, f"{text} That is neither consistent nor clearly inconsistent.",
                  "more samples", numbers=n, settings=settings)


def _shares(ctx: TestContext, unit: str | None, domain: Any) -> pd.Series | str:
    """Share of each sample's cells that belong to the cluster or region; or the missing table."""
    if unit is not None and ctx.abundance is not None:
        a = ctx.abundance
        total = a.groupby("sample")["n_cells"].sum()
        mine = a[a["unit"] == unit].groupby("sample")["n_cells"].sum().reindex(total.index, fill_value=0)
    else:
        c = ctx.cells
        if c is None or "sample" not in c:
            return "cells with a sample column"
        if domain is not None:
            if ctx.domains is None:
                return "tissue regions"
            if str(domain) not in set(ctx.domains["domain"].astype(str)):
                raise CannotRun(f"unknown region {domain!r}")
            c = c.merge(ctx.domains, on="cell_id")
        is_mine = c["domain"].astype(str) == str(domain) if domain is not None else c["cluster"].astype(str) == unit
        total = c.groupby("sample").size()
        mine = is_mine.groupby(c["sample"]).sum()
    return (mine / total)[total >= MIN_CELLS]
