"""Stage: aggregates -- the values a figure would otherwise compute while drawing.

Plots render, they do not derive (interface design). Three figures used to sum or
average the study's viz frames at draw time; this stage does it once, at build, so
the page only reads. Deterministic, offline, a pure function of ``viz/`` and the
enrichment records. Written under ``viz/aggregates/``:

    set_density_{bin}um.parquet   cluster, gene_set, hx, hy, count, density
                                  (sum of the leading-edge genes' hex frames)
    set_expr.parquet              cell_id + one column per "cluster|gene_set"
                                  (mean of the leading-edge genes' expression)
    dotplot.parquet               gene, cluster, mean, pct, n_cells

A gene with no frame or no expression column is skipped, never faked; the figure's
conditionality line already counts how many contributed. A study with no viz frames
gets no table, and the figure says the view is unavailable.
"""
from __future__ import annotations

import re
from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from panoscope.agent import config as cfg
from panoscope.agent import data
from panoscope.agent import enrichment as agent_enrichment
from panoscope.pipeline import paths

DIR = "aggregates"


def set_column(cluster: str, gene_set: str) -> str:
    """The ``set_expr`` column for one unit's program. One place, read and write."""
    return f"{cluster}|{gene_set}"


def _sets() -> list[tuple[str, str, tuple[str, ...]]]:
    """(cluster, gene_set, leading edge) for every tested program that names genes."""
    try:
        ces = agent_enrichment.all_enrichments()
    except FileNotFoundError:
        return []                      # no enrichment result: no set figure to feed
    return [(ce.cluster, p.gene_set, tuple(p.leading_edge))
            for ce in ces for p in ce.all_tested if p.leading_edge]


def _bins() -> list[int]:
    """The bin sizes this study has frames for, read off the frame names."""
    found = {int(m.group(1)) for p in data._density_dir().glob("*um.parquet")
             if (m := re.search(r"_(\d+)um\.parquet$", p.name))}
    return sorted(found)


def _genes() -> tuple[str, ...]:
    try:
        return data.expr_genes()
    except FileNotFoundError:
        return ()


def _set_density(sets, bin_um: int) -> list[pd.DataFrame]:
    out = []
    for cluster, gene_set, genes in sets:
        frames = []
        for g in genes:
            try:
                frames.append(data.get_density(g, bin_um)[["hx", "hy", "count", "density"]])
            except FileNotFoundError:
                continue               # no frame for this gene: skipped, never faked
        if not frames:
            continue
        summed = pd.concat(frames, ignore_index=True).groupby(
            ["hx", "hy"], as_index=False).agg(count=("count", "sum"), density=("density", "sum"))
        summed.insert(0, "gene_set", gene_set)
        summed.insert(0, "cluster", cluster)
        out.append(summed)
    return [pd.concat(out, ignore_index=True)] if out else []


def _set_expr(sets, genes: tuple[str, ...]) -> Iterator[pd.DataFrame]:
    """A piece of the cells at a time, because a large panel with all its cells does not fit in memory."""
    held = {set_column(c, s): have for c, s, wanted in sets if (have := [g for g in wanted if g in genes])}
    if not held:
        return
    columns = ["cell_id", *dict.fromkeys(chain(*held.values()))]
    path = data._expr_parquet()
    for expr in data.in_pieces(path, columns) if path.exists() else (data.expr(columns[1:]),):
        yield pd.concat([expr[["cell_id"]], pd.DataFrame(
            {name: expr[have].mean(axis=1).astype("float32") for name, have in held.items()})], axis=1)


def _dotplot(genes: tuple[str, ...]) -> list[pd.DataFrame]:
    try:
        cells = data.load_cells()[["cell_id", "cluster"]]
    except FileNotFoundError:
        return []
    at, order = data.expr().reset_index().merge(cells, on="cell_id", how="inner"), cfg.CLUSTER_ORDER
    if at.empty:
        return []
    rows = []
    for i in range(0, len(genes), 100):      # a hundred genes at a time, for the same reason
        some = list(genes[i:i + 100])
        x, cluster = data.expr(some)[some].iloc[at["index"]], at["cluster"].to_numpy()
        by = x.groupby(cluster)
        n, mean, pct = by.size(), by.mean(), x.gt(0).groupby(cluster).mean() * 100.0
        rows += [(g, c, float(mean.at[c, g]), float(pct.at[c, g]), int(n.at[c])) for g in some for c in order if c in n.index]
    return [pd.DataFrame(rows, columns=["gene", "cluster", "mean", "pct", "n_cells"])]


def run_aggregates(dataset_id: str | None = None, root: Optional[Path] = None) -> list[Path]:
    """Write the plot aggregates for the active study; return the files written."""
    dataset_id = dataset_id or cfg.DATASET_ID
    out = paths.viz_dir(dataset_id, root) / DIR
    sets, genes = _sets(), _genes()
    tables: dict[str, Iterable[pd.DataFrame]] = {f"set_density_{b}um.parquet": _set_density(sets, b) for b in (_bins() if sets else [])}
    if genes:
        tables |= {"set_expr.parquet": _set_expr(sets, genes), "dotplot.parquet": _dotplot(genes)}
    written = []
    for name, pieces in tables.items():
        rows = (pa.Table.from_pandas(p, preserve_index=False) for p in pieces)
        if (first := next(rows, None)) is None:
            continue
        out.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(out / name, first.schema, compression="zstd") as f:  # tracked: keep it small
            for piece in chain([first], rows):
                f.write_table(piece)
        written.append(out / name)
    return written
