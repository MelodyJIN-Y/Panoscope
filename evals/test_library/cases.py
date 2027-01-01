"""Synthetic planted (the doubt is true) and clean (it is not) cases for every approved test.

One generator per test: ``fn(rng, planted, level) -> (TestContext, params)``, with level 0 easy,
1 middling, 2 hard. The truth is how the data were made, never what a threshold says about them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
import pandas as pd

from panoscope.tests_library._spatial import pairs
from panoscope.tests_library.base import TestContext

N_MARKERS = 8
TYPES = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")
UNITS = tuple(f"c{i + 1}" for i in range(len(TYPES)))
DENSITY = 0.004           # cells per square micrometre, as in the demo section


def markers(t: int) -> list[str]:
    return [f"{TYPES[t][0]}{k}" for k in range(N_MARKERS)]


HOUSE = [f"H{k}" for k in range(12)]
GENES = [g for t in range(len(TYPES)) for g in markers(t)] + HOUSE


def field(rng, xy, wave=300.0, n=6):
    """A smooth random surface, roughly unit variance, varying over ``wave`` micrometres."""
    k = rng.normal(0, 2 * np.pi / wave, (n, 2)) * 0.7
    return np.sqrt(2 / n) * np.cos(xy @ k.T + rng.uniform(0, 2 * np.pi, n)).sum(1)


@dataclass
class World:
    """Tissue whose hidden cell types, clusters and rates can be edited before counting."""

    rng: Any
    xy: np.ndarray
    kind: np.ndarray            # hidden type index
    cluster: np.ndarray         # the cluster a cell was given
    rate: pd.DataFrame          # type x gene, mean transcripts per cell
    bleed: float                # share of each touching neighbour's transcripts that lands here
    boost: np.ndarray | None = None      # cell x gene multiplier
    haze: np.ndarray | None = None       # cell x gene transcripts that drifted in from further away

    @classmethod
    def make(cls, rng, n=3000, blur=0.6, wave=300.0, bleed=None, weights=None):
        side = np.sqrt(n / DENSITY)
        xy = rng.uniform(0, side, (n, 2))
        k = len(TYPES)
        pull = np.column_stack([field(rng, xy, wave) for _ in range(k)]) + blur * rng.gumbel(size=(n, k))
        kind = (pull + np.log(weights if weights is not None else np.ones(k))).argmax(1)
        rate = pd.DataFrame(rng.uniform(0.01, 0.06, (k, len(GENES))), index=range(k), columns=GENES)
        for t in range(k):
            rate.loc[t, markers(t)] = rng.uniform(0.4, 2.0, N_MARKERS)
        rate[HOUSE] = rng.uniform(0.3, 1.2, len(HOUSE))
        return cls(rng, xy, kind, kind.copy(), rate, rng.uniform(0.02, 0.06) if bleed is None else bleed)

    def context(self, measured=0.7, **more) -> TestContext:
        rng, n = self.rng, len(self.xy)
        depth = rng.lognormal(0, 0.35, n)
        mean = self.rate.to_numpy()[self.kind] * (self.boost if self.boost is not None else 1.0)
        i, j, _ = pairs(self.xy, self.xy, 13.0)
        i, j = i[i != j], j[i != j]
        spill = np.zeros_like(mean)
        np.add.at(spill, i, mean[j])
        stray = self.bleed * spill + (0 if self.haze is None else self.haze)
        count = rng.poisson((mean + stray) * depth[:, None])
        value = np.log1p(count / np.maximum(count.sum(1, keepdims=True), 1) * 5000.0)
        ids = np.arange(1, n + 1)
        cells = pd.DataFrame({"cell_id": ids, "cluster": np.array(UNITS)[self.cluster],
                              "x": self.xy[:, 0], "y": self.xy[:, 1]})
        keep = np.sort(rng.choice(n, int(measured * n), replace=False))      # a subsample, as in the demo
        expr = pd.DataFrame(value[keep], columns=GENES)
        expr.insert(0, "cell_id", ids[keep])
        return TestContext(**({"units": UNITS, "cells": cells, "expression": expr,
                               "labels": dict(zip(UNITS, TYPES)),
                               "canonical": {t: tuple(markers(k)[:6]) for k, t in enumerate(TYPES)}} | more))


# --- one generator per test -------------------------------------------------
def panel_capability(rng, planted, level):
    w = World.make(rng, 1200)
    what = ("gene", "cell_type", "gene_set")[rng.integers(3)]
    lost: dict[str, str] = {}
    mine = markers(0)[:6]
    if what == "gene":
        g = mine[0]
        if planted and level < 2:
            lost[g] = ("off_panel", "no_signal")[level]
        elif planted:
            w.rate[g] = 0.0                                  # a failed probe nobody flagged
        else:
            w.rate.loc[0, g] = (1.0, 0.2, 0.06)[level]       # works, but sparse
        params: dict[str, Any] = {"gene": g}
    else:
        usable = (rng.integers(0, 2) if planted else (6, 4, 3)[level])
        for g in mine[usable:]:
            lost[g] = ("off_panel", "no_signal")[rng.integers(2)]
        params = {what: "Alpha" if what == "cell_type" else "SET"}
    ctx = w.context(gene_sets={"SET": tuple(mine)},
                    detail=lambda g: lost.get(g, "observed_in:c1" if g in GENES else "off_panel"))
    return ctx, params


def neighbour_bleed(rng, planted, level):
    """Planted: c1 makes none of the gene. Clean: it makes most of what is seen in it."""
    w = World.make(rng, 5000, blur=(0.5, 0.6, 0.7)[level])
    g = markers(1)[0]
    w.rate.loc[1, g] = 3.0
    w.rate.loc[0, g] = 0.0 if planted else (1.0, 0.5, 0.3)[level]
    w.bleed = (0.25, 0.15, 0.08)[level] if planted else (0.02, 0.03, 0.05)[level]
    if planted and level == 2 and rng.random() < 0.5:        # a strong gene, seen in most cells and drifting far
        w.rate.loc[1, g] = 20.0
        i, j, d = pairs(w.xy, w.xy[w.kind == 1], 150.0)
        w.haze = np.zeros((len(w.xy), len(GENES)))
        np.add.at(w.haze[:, GENES.index(g)], i, 20.0 * 0.004 * np.exp(-d / 60.0))
    return w.context(), {"gene": g, "unit": "c1"}


def mixture(rng, planted, level):
    w = World.make(rng, 4000, bleed=(0.02, 0.05, 0.10)[level])
    if level == 2:                                           # related types: half of the markers shared
        w.rate.loc[1, markers(0)[:4]] = w.rate.loc[0, markers(0)[:4]]
        w.rate[markers(0) + markers(1)] *= 0.6                # and sparser counts
    n_a = int((w.kind == 0).sum())
    others = np.flatnonzero(w.kind == 1)
    if planted:
        lo, hi = ((0.35, 0.5), (0.2, 0.3), (0.1, 0.15))[level]
        f = rng.uniform(lo, hi)
        w.cluster[rng.choice(others, min(int(n_a * f / (1 - f)), len(others) // 2), replace=False)] = 0
    else:
        if level == 1:                                       # one population that carries both sets of genes
            w.rate.loc[0, markers(1)[:4]] = 0.6 * w.rate.loc[1, markers(1)[:4]]
        w.cluster[rng.choice(others, int(n_a * (0.0, 0.01, 0.03)[level]), replace=False)] = 0
    if rng.random() < 0.5:
        return w.context(), {"unit": "c1", "other": "c2"}
    if planted and rng.random() < 0.5:                       # the mixed-in type has no cluster of its own
        left = (w.kind == 1) & (w.cluster == 1)
        w.rate.loc[2] = np.where(np.isin(GENES, markers(2)), w.rate.loc[2], w.rate.loc[1] * 0 + 0.03)
        w.kind[left], w.cluster[left] = 2, 2
    return w.context(), {"unit": "c1"}


def rival_markers(rng, planted, level):
    w = World.make(rng, 2000, bleed=(0.02, 0.05, 0.10)[level])
    if planted:                                              # the cluster really carries the rival's markers
        k = (6, 5, 4)[level]
        w.rate.loc[0, markers(1)[:k]] = rng.uniform(0.7, 1.3, k) * w.rate.loc[1, markers(1)[:k]].to_numpy()
    lost = set(rng.choice(markers(1)[:6], (0, 2, 3)[level], replace=False))
    ctx = w.context(detail=lambda g: "off_panel" if g in lost or g not in GENES else "observed_in:c1")
    seen = (ctx.expression[GENES] > 0).groupby(
        ctx.cells.set_index("cell_id")["cluster"].reindex(ctx.expression["cell_id"]).to_numpy()).mean()
    top = seen.idxmax()
    return replace(ctx, state=lambda g, u: "never_measured" if g in lost or g not in GENES else
                   "observed" if top[g] == u else "tested_absent"), {"unit": "c1", "rival": "Beta"}


def same_cell(rng, planted, level):
    w = World.make(rng, 4000)
    use = markers(0)[: rng.integers(4, 7)]
    if not planted:                                          # a program that varies between cells of one type
        sd = (1.0, 0.7, 0.45)[level]
        w.boost = np.ones((len(w.xy), len(GENES)))
        w.boost[:, [GENES.index(g) for g in use]] = rng.lognormal(-sd ** 2 / 2, sd, len(w.xy))[:, None]
    w.rate[use] *= (1.0, 0.7, 0.5)[level]
    return w.context(), {"genes": ",".join(use)} | ({"unit": "c1"} if rng.random() < 0.5 else {})


def _samples(n):
    return [f"s{i + 1}" for i in range(n)]


def replicate_agreement(rng, planted, level):
    n = int(rng.integers(3, 9))
    hold = max(1, int(n * (0.25, 0.35, 0.5)[level])) if planted else n
    good = set(rng.permutation(n)[:hold])
    if rng.random() < 0.5:                                   # a gene, as per-sample means in every cluster
        noise = (0.1, 0.2, 0.3)[level]
        t = [{"sample": s, "condition": "all", "unit": u, "gene": "G",
              "value": 1 + (1.0 if u == "c1" and i in good else 0) + rng.normal(0, noise)}
             for i, s in enumerate(_samples(n)) for u in UNITS]
        return TestContext(UNITS, by_sample=pd.DataFrame(t)), {"unit": "c1", "gene": "G"}
    size = 400                                               # a region, present in some samples or in all
    share = [rng.uniform(0.15, 0.3) * (1 if i in good else (0, 0.02, 0.06)[level]) for i in range(n)]
    cells = pd.DataFrame({"cell_id": range(n * size), "sample": np.repeat(_samples(n), size),
                          "cluster": rng.choice(UNITS, n * size)})
    inside = rng.random(n * size) < np.repeat(share, size)
    return (TestContext(UNITS, cells=cells, domains=pd.DataFrame(
        {"cell_id": cells["cell_id"], "domain": np.where(inside, "D1", "D2")})), {"domain": "D1"})


def few_genes_drive_it(rng, planted, level):
    w = World.make(rng, 2500)
    members = markers(2) + HOUSE[:4]                         # none of them belongs to c1
    if planted:
        w.rate.loc[0, members[: rng.integers(1, 3)]] = rng.uniform(1.5, 3.0)
        w.rate.loc[0, members[3:]] *= (1.0, 1.1, 1.25)[level]
        w.rate.loc[2, members[:8]] = 0.05
    else:
        up = members[: (12, 9, 7)[level]]
        w.rate.loc[0, up] = w.rate.loc[1, up] + rng.uniform(0.4, 1.4, len(up))
    return w.context(gene_sets={"SET": tuple(members)}), {"unit": "c1", "gene_set": "SET"}


def set_overlap(rng, planted, level):
    n = int(rng.integers(4, 13))
    lo, hi = (((0.8, 1.0), (0.65, 0.8), (0.55, 0.65)) if planted else ((0, 0.05), (0.05, 0.15), (0.15, 0.25)))[level]
    k = int(np.ceil(n * rng.uniform(lo, hi))) if planted else int(n * rng.uniform(lo, hi))
    a = [f"A{i}" for i in range(n)]
    b = a[:k] + [f"B{i}" for i in range(int(rng.integers(3, 12)))]
    t = pd.DataFrame({"unit": "c1", "gene_set": ["S1", "S2", "S3"], "score": [3.0, 2.5, -1.0],
                      "leading_edge": [tuple(a), tuple(b), tuple(a)]})      # S3 is not enriched: never counts
    return TestContext(UNITS, set_scores=t), {"gene_set": "S1", "unit": "c1"}


def _design(rng, low=3, high=6):
    n = [int(rng.integers(low, high)) for _ in range(2)]
    return _samples(sum(n)), ["ref"] * n[0] + ["treated"] * n[1]


def replicate_driven(rng, planted, level):
    s, cond = _design(rng)
    noise = (0.1, 0.2, 0.3)[level]
    treated = [i for i, c in enumerate(cond) if c == "treated"]
    odd = rng.choice(treated)
    effect = [(3.0 if i == odd else (0, 0.2, 0.5)[level] * (c == "treated")) if planted else (1.0 if c == "treated" else 0.0) for i, c in enumerate(cond)]
    v = 2 + np.array(effect) + rng.normal(0, noise, len(s))
    if rng.random() < 0.5:
        return TestContext(UNITS, by_sample=pd.DataFrame(
            {"sample": s, "condition": cond, "unit": "c1", "gene": "G", "value": v})), {"unit": "c1", "gene": "G"}
    rows = [{"sample": x, "condition": c, "unit": u, "n_cells": rng.poisson(200 * (np.exp(v[i] - 2) if u == "c1" else 1))}
            for i, (x, c) in enumerate(zip(s, cond)) for u in UNITS]
    return TestContext(UNITS, abundance=pd.DataFrame(rows)), {"unit": "c1"}


def composition_shift(rng, planted, level):
    s, cond = _design(rng)
    treated = np.array([c == "treated" for c in cond])
    noise, fold = (0.05, 0.12, 0.2)[level], rng.uniform(1.8, 3.0)
    n = pd.DataFrame(rng.lognormal(0, 0.1, (len(s), 5)) * 400, index=s, columns=UNITS)
    n["c2"] *= np.where(treated, fold * 1.3 if planted else (1.0, 1.15, 1.3)[level], 1.0)
    n = n.round()
    p = n.div(n.sum(axis=1), axis=0)
    level_in = {"c1": 0.0, "c2": 5.0, "c3": 0.2, "c4": 0.1, "c5": 0.1}
    v = pd.DataFrame({u: x * rng.lognormal(0, noise, len(s)) for u, x in level_in.items()}, index=s)
    stray = 0.15 * (p * v).sum(axis=1)                       # stray signal follows what neighbours supply
    own = (0.0, 0.05, 0.1)[level] if planted else 0.5 * np.where(treated, fold, 1.0)
    v["c1"] = (stray + own) * rng.lognormal(0, noise, len(s))
    long = lambda t, name: t.rename_axis("sample").reset_index().melt("sample", var_name="unit", value_name=name).assign(
        condition=lambda d: d["sample"].map(dict(zip(s, cond))))
    return (TestContext(UNITS, by_sample=long(v, "value").assign(gene="G"), abundance=long(n, "n_cells")),
            {"gene": "G", "unit": "c1", "condition": "treated", "reference": "ref"})


def shared_total(rng, planted, level):
    s, cond = _design(rng)
    treated = np.array([c == "treated" for c in cond])
    noise = (0.08, 0.15, 0.25)[level]
    n = rng.lognormal(0, noise, (len(s), 5)) * np.array([300, 500, 300, 200, 200])
    if planted:
        n[treated, 1] *= rng.uniform(3, 6)
        n[treated, 2] *= (1.0, 1.0, 1.4)[level]
    else:
        n[treated, 0] *= rng.uniform(2, 3) ** rng.choice((-1, 1))
        n[treated, 1] *= (1.0, 1.3, 1.6)[level]
    rows = [{"sample": s[i], "condition": cond[i], "unit": u, "n_cells": int(n[i, j])}
            for i in range(len(s)) for j, u in enumerate(UNITS)]
    return (TestContext(UNITS, abundance=pd.DataFrame(rows)),
            {"unit": "c1", "condition": "treated", "reference": "ref"})


def chance_adjacency(rng, planted, level):
    n = 5000
    xy = rng.uniform(0, np.sqrt(n / DENSITY), (n, 2))
    area = field(rng, xy, wave=(600, 450, 350)[level])       # both types prefer the same area, in either case
    want = 1 / (1 + np.exp(-2 * area)) * 0.3
    kind = np.where(rng.random(n) < want, 1, np.where(rng.random(n) < want, 2, 3 + (rng.random(n) < 0.5)))
    if not planted:                                          # some c2 cells sit beside a c1 cell
        i, j, _ = pairs(xy, xy, 15.0)
        i, j = i[i != j], j[i != j]
        beside = np.unique(j[(kind[i] == 1) & (kind[j] != 1)])
        kind[beside[rng.random(len(beside)) < (0.7, 0.5, 0.35)[level]]] = 2
        if level == 2 and rng.random() < 0.5:                # or c2 lines solid nests of c1, as around a duct
            nest = field(rng, xy, 300)
            kind = np.where(nest > 0.8, 1, 3 + (rng.random(n) < 0.5))
            kind[(nest <= 0.8) & (nest > 0.5) & (rng.random(n) < 0.6)] = 2
    cells = pd.DataFrame({"cell_id": range(n), "cluster": np.array(UNITS)[kind - 1], "x": xy[:, 0], "y": xy[:, 1]})
    return TestContext(UNITS, cells=cells), {"unit": "c1", "other": "c2"}


def within_reach(rng, planted, level):
    n = 4000
    side = np.sqrt(n / DENSITY)
    xy = rng.uniform(0, side, (n, 2))
    left, right = xy[:, 0] < side * 0.4, xy[:, 0] > side * 0.6
    kind = np.full(n, 3)
    if planted:                                              # opposite sides of the tissue, with a few strays
        kind[left & (rng.random(n) < 0.5)] = 1
        kind[right & (rng.random(n) < 0.5)] = 2
        kind[right & (rng.random(n) < (0, 0.002, 0.004)[level])] = 1
    else:                                                    # the sender grows rarer but stays among receivers
        kind[left & (rng.random(n) < 0.4)] = 2
        kind[left & (rng.random(n) < (0.3, 0.08, 0.03)[level])] = 1
        kind[right & (rng.random(n) < (0, 0.03, 0.08)[level])] = 1
    cells = pd.DataFrame({"cell_id": range(n), "cluster": np.array(UNITS)[kind - 1], "x": xy[:, 0], "y": xy[:, 1]})
    return TestContext(UNITS, cells=cells), {"source": "c1", "target": "c2"}


def label_sensitivity(rng, planted, level):
    s, cond = _design(rng)
    treated = np.array([c == "treated" for c in cond])
    noise, fold = (0.08, 0.15, 0.25)[level], rng.uniform(2, 3)
    n = rng.lognormal(0, noise, (len(s), 5)) * np.array([300, 300, 600, 600, 600])
    n[treated, 0] *= fold
    if planted:                                              # the doubtful cluster moves the other way
        n[:, 1] *= (2.0, 1.5, 1.2)[level]
        n[treated, 1] /= fold
    else:                                                    # small, or moving the same way
        n[:, 1] *= (0.05, 0.15, 0.3)[level]
        n[treated, 1] *= rng.choice((1.0, fold))
    rows = [{"sample": s[i], "condition": cond[i], "unit": u, "n_cells": int(n[i, j])}
            for i in range(len(s)) for j, u in enumerate(UNITS)]
    return (TestContext(UNITS, abundance=pd.DataFrame(rows), doubtful=frozenset({"c2"})),
            {"unit": "c1", "condition": "treated", "reference": "ref"})


def pattern_within_type(rng, planted, level):
    w = World.make(rng, 5000)
    g = markers(0)[0]
    w.rate.loc[0, g] = (1.2, 0.7, 0.4)[level]
    if not planted:                                          # the gene follows a gradient inside its type
        w.boost = np.ones((len(w.xy), len(GENES)))
        w.boost[:, GENES.index(g)] = np.exp((1.0, 0.8, 0.6)[level] * field(rng, w.xy, 400))
    return w.context(), {"gene": g}


def domain_or_cell_type(rng, planted, level):
    w = World.make(rng, 3000)
    kind, n = w.kind, len(w.kind)
    if planted:                                              # the region is the type, with ragged edges
        lost, extra = ((0.05, 0.02), (0.15, 0.04), (0.3, 0.05))[level]
        inside = np.where(kind == 0, rng.random(n) > lost, rng.random(n) < extra)
    else:                                                    # a place with several types in it
        inside = field(rng, w.xy, 500) > 0.5
        inside &= (kind != 0) | (rng.random(n) < 0.9)
        inside &= (kind == 0) | (rng.random(n) < (1.0, 0.6, 0.35)[level])
    cells = pd.DataFrame({"cell_id": range(n), "cluster": np.array(UNITS)[kind], "x": w.xy[:, 0], "y": w.xy[:, 1]})
    return (TestContext(UNITS, cells=cells, domains=pd.DataFrame(
        {"cell_id": range(n), "domain": np.where(inside, "D1", "D2")})), {"domain": "D1"})


GENERATORS: dict[str, Callable] = {f.__name__: f for f in (
    panel_capability, neighbour_bleed, mixture, rival_markers, same_cell, replicate_agreement,
    few_genes_drive_it, set_overlap, replicate_driven, composition_shift, shared_total, chance_adjacency,
    within_reach, label_sensitivity, pattern_within_type, domain_or_cell_type)}
