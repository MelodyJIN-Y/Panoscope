"""The marker tests on real cells: the breast demo, with cells of one cluster moved into another on purpose.

    python -m evals.test_library.real        # about a minute; writes real.json and the table in README.md

Three of the four parts have a known answer. The fourth, one cell type's markers seen in another type's
cluster, has only a likely one (bleed), so it is reported and not scored.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ["PANOSCOPE_CONTEXT_DIR"] = tempfile.mkdtemp()       # nobody's notes or calls play a part

import numpy as np                                              # noqa: E402

from panoscope import tests_library as T                        # noqa: E402
from panoscope.agents.evidence import Book                      # noqa: E402
from panoscope.cases.bench import Bench                         # noqa: E402
from panoscope.data.study import Study                          # noqa: E402

STUDY, SEED, SHARES, EVERY = "xenium_hbreast_sample1", 7, (0.10, 0.25, 0.40), 2
SPLIT = ("c6", "c8")            # these two hold two groups of their own, so nothing is mixed into them
RESULTS = Path(__file__).with_name("real.json")
README = Path(__file__).with_name("README.md")


@lru_cache(1)
def demo():
    book = Book(Study.open(STUDY))
    ctx = replace(Bench(book.study, book).context(book.units[0]), labels={})
    return book, ctx, {u: b.label.cell_type for u, b in book.builds.items()}


def mixes() -> list[tuple[str, str, float, int, int]]:
    book, ctx, _ = demo()
    n = ctx.cells.loc[ctx.cells["cell_id"].isin(set(ctx.expression["cell_id"])), "cluster"].value_counts()
    out = [(a, b, f, int(n[a] * f / (1 - f))) for a in book.units if a not in SPLIT for b in book.units for f in SHARES
           if a != b and 15 <= int(n[a] * f / (1 - f)) <= 0.8 * n[b]]
    return [(*m, i) for i, m in enumerate(out)][::EVERY]


def one_mix(m: tuple[str, str, float, int, int]) -> tuple[float, str, str, str]:
    """Move ``k`` cells of ``b`` into ``a``. Ask about ``a`` alone, against ``b``, and when ``b`` has no cluster."""
    a, b, f, k, i = m
    _, ctx, _ = demo()
    own = ctx.cells["cluster"].to_numpy()
    can = np.flatnonzero((own == b) & ctx.cells["cell_id"].isin(set(ctx.expression["cell_id"])).to_numpy())
    now = own.copy()
    now[np.random.default_rng([SEED, i]).choice(can, k, replace=False)] = a
    c = replace(ctx, cells=ctx.cells.assign(cluster=now))
    lost = replace(ctx, cells=c.cells[now != b])
    return (f, *(T.run("mixture", x, unit=a, **p).outcome.value for x, p in ((c, {}), (c, {"other": b}), (lost, {}))))


def one_cluster(u: str) -> dict[str, list[tuple[str, str]]]:
    book, ctx, kind = demo()
    out: dict[str, list[tuple[str, str]]] = {"alone": [(u, T.run("mixture", ctx, unit=u).outcome.value)]}
    out["named"] = [(f"{u} {o}", T.run("mixture", ctx, unit=u, other=o).outcome.value) for o in book.units if o != u]
    fits = {t: T.run("rival_markers", ctx, unit=u, rival=t).outcome.value for t in book.reference}
    out["own_type"] = [(u, fits[kind[u]])]
    out["other_type"] = [(f"{u} {t}", o) for t, o in fits.items() if t != kind[u]]
    of: dict[str, list[str]] = {}
    for t, genes in book.reference.items():
        for g in genes:
            of.setdefault(g, []).append(t)
    out["own_marker"], out["other_marker"] = [], []
    for g, ts in sorted(of.items()):
        if len(ts) == 1 and book.where(g).startswith("observed_in"):
            o = T.run("neighbour_bleed", ctx, gene=g, unit=u)
            if "too few" not in o.summary or "sit" in o.summary:           # the gene is seen in this cluster
                out["own_marker" if ts[0] == kind[u] else "other_marker"].append((f"{g} {u}", o.outcome.value))
    return out


def main() -> None:
    book = demo()[0]
    with ProcessPoolExecutor(4) as pool:
        got_mix, got = pool.map(one_mix, mixes(), chunksize=2), list(pool.map(one_cluster, book.units))
        got_mix = list(got_mix)
    res = {"study": STUDY, "seed": SEED, "mixtures": {f"{f:.0%}": {
        how: dict(Counter(m[i] for m in got_mix if m[0] == f)) for i, how in ((1, "alone"), (2, "named"), (3, "no_cluster"))}
        for f in SHARES}}
    for part in got[0]:
        rows = [r for g in got for r in g[part]]
        res[part] = {"answers": dict(Counter(o for _, o in rows)), "supports": [k for k, o in rows if o == "supports"]
                     if part != "other_marker" else []}
    RESULTS.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    write_table(README, "real", table(res))
    print(table(res))


def table(res: dict) -> str:
    def row(what: str, right: str, a: dict[str, int]) -> str:
        return f"| {what} | {right} | {' | '.join(str(a.get(o, 0)) for o in ('supports', 'argues_against', 'cannot_tell'))} |"

    how = {"named": "`mixture`, naming the cluster they came from", "alone": "`mixture`, asked about the cluster alone",
           "no_cluster": "`mixture`, alone, when their type has no cluster of its own"}
    out = ["| Asked | Right answer | Yes | No | Cannot tell |", "|---|---|---|---|---|"]
    out += [row(f"{f} foreign cells: {how[h]}", "yes", res["mixtures"][f][h]) for h in how for f in res["mixtures"]]
    calm = lambda part: Counter({k: v for k, v in res[part]["answers"].items()})
    out += [row("Clusters as they are: `mixture`, alone", "not known", calm("alone")),
            row("Clusters as they are: `mixture`, naming another", "no", calm("named")),
            row("`rival_markers`: the cluster's own type", "yes", calm("own_type")),
            row("`rival_markers`: another type", "no", calm("other_type")),
            row("`neighbour_bleed`: the cluster's own marker", "no", calm("own_marker")),
            row("`neighbour_bleed`: another type's marker", "most likely yes", calm("other_marker"))]
    return "\n".join(out)


def write_table(path: Path, name: str, text: str) -> None:
    """Put a table between its two marks, so nobody types a number. A copy without the write-up keeps the results alone."""
    if not path.exists():
        return
    s = path.read_text(encoding="utf-8")
    a, b = f"<!-- {name}: written by code -->\n", f"\n<!-- end {name} -->"
    head, rest = s.split(a)
    path.write_text(head + a + text + b + rest.split(b, 1)[1], encoding="utf-8")


if __name__ == "__main__":
    main()
