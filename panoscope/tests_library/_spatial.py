"""Shared by the tests: name lookup, table joins, a grid neighbour search, result building.

numpy only: scipy is not a declared dependency of this project.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Callable, Iterable, Mapping, NamedTuple

import numpy as np
import pandas as pd

from panoscope.tests_library.base import CannotRun, Card, Outcome, TestContext, TestResult

SEED = 20261224          # every random step uses it, and every result that did records it

_WHY = {"off_panel": "{g} is not on the panel", "no_signal": "{g} was measured, but jazzPanda gave it to no cluster",
        "control": "{g} is a control probe, not a gene"}


# --- names -----------------------------------------------------------------
def unit_of(ctx: TestContext, name: Any, what: str = "cluster") -> str:
    """A cluster ID. A cell type is not one: finding its cluster would give away a label that may be hidden."""
    s = str(name).strip()
    if s in ctx.units:
        return s
    raise CannotRun(f"unknown {what} {s!r}; known: {', '.join(ctx.units)}")


def two_units(ctx: TestContext, a: Any, b: Any) -> tuple[str, str]:
    a, b = unit_of(ctx, a), unit_of(ctx, b)
    if a == b:
        raise CannotRun(f"{a} cannot be compared with itself")
    return a, b


def split(genes: Any) -> tuple[str, ...]:
    """A list, or one string separated by commas or spaces; blanks and repeats dropped."""
    parts = genes.replace(",", " ").split() if isinstance(genes, str) else genes
    return tuple(dict.fromkeys(str(g).strip() for g in parts if str(g).strip()))


def spelled(gene: Any, known: Iterable[str]) -> str:
    """The table's own spelling of ``gene`` when only the case differs."""
    g, known = str(gene).strip(), list(known)
    if not g:
        raise CannotRun("the gene name is blank")
    return g if g in known else next((k for k in known if str(k).casefold() == g.casefold()), g)


def unusable(ctx: TestContext, gene: str) -> str:
    """Why ``gene`` can say nothing here, or "". Unmeasured is never evidence either way, and neither is a gene without a cluster."""
    d = ctx.detail(gene) if ctx.detail else ""
    if d not in _WHY and ctx.expression is not None and gene not in ctx.expression.columns:
        d = "off_panel" if not d else "absent"
        if d == "absent":
            return f"{gene} is not in the expression table"
    return _WHY[d].format(g=gene) if d in _WHY else ""


def in_words(names: Iterable[str], most: int = 4) -> str:
    n = list(names)
    return ", ".join(n[:most]) + (" and others" if len(n) > most else "")


# --- results ---------------------------------------------------------------
def pct(x: float) -> float:
    return round(100 * float(x), 1)


def result(card: Card, subject: str, outcome: Outcome, summary: str, numbers: Mapping[str, float] = {},
           settings: Mapping[str, Any] = {}, missing: Iterable[str] = ()) -> TestResult:
    return TestResult(card.id, card.version, subject, outcome, summary,
                      tuple((k, float(v)) for k, v in numbers.items()), tuple(missing),
                      tuple((k, str(v)) for k, v in settings.items()))


def cannot(card: Card, subject: str, summary: str, *missing: str, numbers: Mapping[str, float] = {},
           settings: Mapping[str, Any] = {}) -> TestResult:
    return result(card, subject, Outcome.CANNOT_TELL, summary, numbers, settings, missing)


def no_table(card: Card, subject: str, what: str) -> TestResult:
    return cannot(card, subject, f"This study has no {what}, so this cannot be checked.", what)


# --- tables ----------------------------------------------------------------
def positions(cells: pd.DataFrame) -> np.ndarray:
    """x, y with samples laid side by side, so cells of two sections are never neighbours."""
    xy = cells[["x", "y"]].to_numpy(float)
    if "sample" in cells and len(xy):
        code = pd.factorize(cells["sample"])[0]
        xy = xy.copy()
        xy[:, 0] += code * (np.ptp(xy[:, 0]) + 10_000.0)
    return xy


class Expr(NamedTuple):
    """Expression rows whose cell has a cluster and a position."""

    x: pd.DataFrame          # one column per gene
    unit: np.ndarray
    xy: np.ndarray
    depth: np.ndarray        # genes detected per cell

    def seen(self, gene: str) -> np.ndarray:
        return self.x[gene].to_numpy() > 0

    def rates(self, genes: Iterable[str]) -> pd.DataFrame:
        """Share of cells in which each gene is detected; one row per cluster."""
        return (self.x[list(genes)] > 0).groupby(self.unit).mean()


def expressed(ctx: TestContext) -> Expr:
    c, e = ctx.cells, ctx.expression
    at = pd.Series(np.arange(len(c)), index=c["cell_id"].to_numpy()).reindex(e["cell_id"]).to_numpy()
    ok = ~np.isnan(at)
    at = at[ok].astype(int)
    x = e.loc[ok, [k for k in e.columns if k != "cell_id"]].reset_index(drop=True)
    return Expr(x, c["cluster"].astype(str).to_numpy()[at], positions(c)[at],
                (x.to_numpy() > 0).sum(1))


def arms(table: pd.DataFrame, condition: Any = None, reference: Any = None) -> tuple[str, str] | None:
    """(condition, reference), or None when the table does not settle which two to compare."""
    have = sorted(table["condition"].dropna().astype(str).unique()) if "condition" in table else []
    for c in (condition, reference):
        if c is not None and str(c) not in have:
            raise CannotRun(f"unknown condition {c!r}; known: {', '.join(have) or 'none'}")
    if condition is not None and reference is None and len(have) == 2:
        reference = next(h for h in have if h != str(condition))
    if reference is not None and condition is None and len(have) == 2:
        condition = next(h for h in have if h != str(reference))
    if condition is None and reference is None and len(have) == 2:
        reference, condition = have
    if condition is None or reference is None:
        return None
    if str(condition) == str(reference):
        raise CannotRun("the two conditions are the same")
    return str(condition), str(reference)


def counts(ctx: TestContext) -> tuple[pd.DataFrame, pd.Series]:
    """(samples x clusters cell counts, condition of each sample)."""
    a = ctx.abundance
    return (a.pivot_table(index="sample", columns="unit", values="n_cells", aggfunc="sum", fill_value=0),
            a.groupby("sample")["condition"].first().astype(str))


# --- space -----------------------------------------------------------------
def pairs(q: np.ndarray, r: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every (i, j, distance) with q[i] within ``radius`` of r[j]. A grid index."""
    none = np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    if not len(q) or not len(r):
        return none
    lo = np.minimum(q.min(0), r.min(0))
    gq, gr = ((q - lo) // radius).astype(np.int64) + 1, ((r - lo) // radius).astype(np.int64) + 1
    wide = max(gq[:, 1].max(), gr[:, 1].max()) + 2
    key = gr[:, 0] * wide + gr[:, 1]
    order = np.argsort(key, kind="stable")
    key = key[order]
    out = []
    for dx, dy in product((-1, 0, 1), repeat=2):
        k = (gq[:, 0] + dx) * wide + gq[:, 1] + dy
        a = np.searchsorted(key, k, "left")
        n = np.searchsorted(key, k, "right") - a
        i = np.repeat(np.arange(len(q)), n)
        j = order[np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(a, n)]
        d = np.sqrt(((q[i] - r[j]) ** 2).sum(1))
        near = d <= radius
        out.append((i[near], j[near], d[near]))
    return tuple(np.concatenate(p) for p in zip(*out))  # type: ignore[return-value]


def nearest(q: np.ndarray, r: np.ndarray, cap: float) -> np.ndarray:
    """Distance from each q to its nearest r; ``inf`` beyond ``cap``."""
    out = np.full(len(q), np.inf)
    i, _, d = pairs(q, r, cap)
    np.minimum.at(out, i, d)
    return out


def shuffler(groups: np.ndarray, rng: np.random.Generator) -> Callable[[], np.ndarray]:
    """Each call gives a new permutation that only moves items inside their own group (0, 1, 2...)."""
    order = np.argsort(groups, kind="stable")

    def draw() -> np.ndarray:
        out = np.empty(len(groups), int)
        out[order] = np.argsort(groups + rng.random(len(groups)))
        return out
    return draw
