"""Pure loader for Panoscope tidy data.

This module is the single interface every downstream module reads through. It
touches ONLY tidy files under ``data/`` (never the raw ``.Rds``/``.csv.gz``
sources) and it NEVER computes a new statistic — percentiles, counts, and
densities are all precomputed by sibling prep steps. Its job is to hand back
exactly what is on disk, plus the one grounding primitive the whole app leans
on: :func:`panel_contains` (the panel-absence source of truth).

Grounding discipline:
- ``panel_contains`` is the SOLE absence source; it derives a frozenset FROM the
  loaded panel file (never a literal), case-insensitively.
- A different ``bin_um`` returns a different precomputed frame, never a
  recomputed value.
- Loaders fail loudly (named ``FileNotFoundError``) when a required tidy file is
  missing, naming the prep step that produces it, rather than faking a view.
"""

from __future__ import annotations

import re
from functools import wraps
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd
import pyarrow.parquet as pq

from panoscope.agent import config as cfg
from panoscope.data.study import per_build
from panoscope.platforms.base import as_text
from panoscope.platforms.xenium import (
    is_control_annotation, is_control_probe,
)

# --------------------------------------------------------------------------- #
# Tidy file locations (all under data/)
# --------------------------------------------------------------------------- #
# Per-dataset pipeline tree (data/studies/<id>/). Each artifact is resolved
# tree-first, at call time, with a fall back to the legacy flat path for the
# bundled demo only -- those flat files are the demo's.
def resolved(tree_rel: str, legacy_rel: str) -> Path:
    """The current study's tree path (resolved per call); legacy flat path for the demo only.

    Any other study gets its own missing path back, so loaders name it rather than
    serving the demo's measured values under another study.
    """
    study = cfg.current_study()
    cand = study.dir / tree_rel
    if cand.exists() or study.id != cfg.BUNDLED_DEMO_ID:
        return cand
    return cfg.DATA_DIR_PATH / legacy_rel


def _markers_top() -> Path:
    return resolved("inputs/markers_top.csv", "jazzpanda/markers_top.csv")


def _panel_parquet() -> Path:
    return resolved("inputs/panel.parquet", "panels/panel.parquet")


def _cluster_key_json() -> Path:
    return resolved("inputs/cluster_key.json", "cluster_key.json")


def _cells_parquet() -> Path:
    return resolved("viz/cells.parquet", "cells/cells.parquet")


def _cells_csv() -> Path:
    return resolved("viz/cells.csv", "cells/cells.csv")


def _umap_parquet() -> Path:
    return resolved("viz/umap.parquet", "embeddings/umap.parquet")


def _umap_csv() -> Path:
    return resolved("viz/umap.csv", "embeddings/umap.csv")


def _expr_parquet() -> Path:
    return resolved("viz/expr.parquet", "embeddings/marker_expr.parquet")


def _expr_csv() -> Path:
    return resolved("viz/expr.csv", "embeddings/marker_expr.csv")


def _density_dir() -> Path:
    return resolved("viz/hexbin", "density")

_MARKERS_TOP_COLS = [
    "gene",
    "top_cluster",
    "glm_coef",
    "pearson",
    "max_gg_corr",
    "max_gc_corr",
]  # no ``cell_type``: a label, and a fresh study has none (labels live in the annotation)
_PANEL_COLS = ["gene", "ensembl_id", "annotation"]


def _per_study(fn):
    """Cache a zero-arg reader keyed on the current study and its build, so neither two studies nor two builds share a slot."""
    cached = per_build(16)(lambda _study: fn())

    @wraps(fn)
    def wrapper():
        return cached(cfg.current_study())

    wrapper.cache_clear = cached.cache_clear
    return wrapper


def _require(path, produced_by: str):
    """Fail loudly if a tidy file is missing, naming the prep step."""
    if not path.exists():
        raise FileNotFoundError(
            f"[data] required tidy file missing: {path} — produced by {produced_by}. "
            f"Run the prep step before loading."
        )
    return path


#: The columns that name a cell, its sample and its cluster.
_NAMES = ("cell_id", "sample", "donor", "cluster")

#: What pandas calls labels of its own once they are a column. No gene has such a name.
_LABELS = re.compile(r"index|level_\d+|__index_level_\d+__|Unnamed: \d+")


def by_place(table: pd.DataFrame, *names: str) -> pd.DataFrame:
    """A table with its rows as they lie in the file. pandas may have saved labels of its own beside them: those are no gene,
    and they do not say where a row is. ``cell_id``, and what else is in ``names``, may have been saved as labels only."""
    kept = [n for n in table.index.names if n in ("cell_id", *names) and n not in table]
    table = table.reset_index(level=kept).reset_index(drop=True)
    return table.drop(columns=[c for c in table if _LABELS.fullmatch(str(c))])


def by_name(table: pd.DataFrame) -> pd.DataFrame:
    """The same table, ready to be joined with another: an ID is a name (:func:`as_text`), so the 1 of one is the "1" of the other."""
    for c in _NAMES:
        if c in table:
            table[c] = as_text(table[c]).reindex(table.index)
    return table


def read_table(parquet_path, csv_path, produced_by: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Read a tidy table as parquet if present, else csv; fail loudly if neither.

    The R prep writes ``.csv`` (no ``arrow`` package in R). Preferring parquet
    lets a later optional conversion speed loads without changing callers.
    """
    if not (parquet_path.exists() or csv_path.exists()):
        raise FileNotFoundError(
            f"[data] required tidy file missing: {parquet_path} (or .csv) — "
            f"produced by {produced_by}. Run the prep step before loading."
        )
    held = (pd.read_parquet(parquet_path, columns=columns) if parquet_path.exists()
            else pd.read_csv(csv_path, usecols=columns, dtype=dict.fromkeys(_NAMES, str)))
    return by_name(by_place(held, *_NAMES))[columns or slice(None)]


def cell_names(parquet: Path, csv: Path) -> pd.DataFrame:
    """``cell_id``, ``sample`` and ``donor``, as far as the table has them, for every row of a table of cells or of their genes."""
    held = pq.read_schema(parquet).names if parquet.exists() else pd.read_csv(csv, nrows=0).columns
    return read_table(parquet, csv, "", [c for c in ("cell_id", "sample", "donor") if c in held])


# --------------------------------------------------------------------------- #
# Markers
# --------------------------------------------------------------------------- #
@_per_study
def load_markers() -> pd.DataFrame:
    """Return the jazzPanda top-marker table (incl. NoSig), controls excluded.

    Columns: gene, top_cluster, glm_coef, pearson, max_gg_corr, max_gc_corr.
    Cached; callers must not mutate the returned frame.

    Control probes are dropped from the reader (never the file) by :func:`is_control`,
    the same rule ``XeniumAdapter._detectable_genes`` uses.
    """
    path = _require(_markers_top(), "scripts prep (markers_top.csv)")
    df = pd.read_csv(path, dtype={"top_cluster": str})
    missing = set(_MARKERS_TOP_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"[data] markers_top.csv missing columns {missing}")
    df = df[~df["gene"].astype(str).map(is_control)]
    return df[_MARKERS_TOP_COLS].reset_index(drop=True)


def get_cluster_markers(cluster: str) -> pd.DataFrame:
    """Return one cluster's assigned markers, sorted by glm_coef descending.

    Raises KeyError for an unknown cluster id. NoSig rows never belong to a
    real cluster (NoSig is its own top_cluster label), so an assigned cluster's
    frame is always signal rows only.
    """
    if cluster not in cfg.KNOWN_CLUSTERS:
        raise KeyError(
            f"[data] unknown cluster {cluster!r}; known clusters: "
            f"{sorted(cfg.KNOWN_CLUSTERS)}"
        )
    df = load_markers()
    sub = df[df["top_cluster"] == cluster]
    return sub.sort_values("glm_coef", ascending=False).reset_index(drop=True)


def get_marker(gene: str) -> pd.Series | None:
    """Return the marker row for ``gene`` (case-insensitive), or None."""
    df = load_markers()
    hit = df[df["gene"].astype(str).str.upper() == gene.upper()]
    if hit.empty:
        return None
    return hit.iloc[0]


# --------------------------------------------------------------------------- #
# Cluster key
# --------------------------------------------------------------------------- #
@_per_study
def load_cluster_key() -> dict[str, dict]:
    """Return cluster -> {cell_type, cell_type_short, category, lineage}.

    Delegates to ``Study.unit_labels``, the one resolver for this fact. Asserts no
    entry count: cluster count is per study.
    """
    key = cfg.current_study().unit_labels
    if not key:
        raise FileNotFoundError(
            f"[data] study {cfg.current_study().id!r} has no unit labels: neither "
            f"interp/annotation.json nor inputs/cluster_key.json under "
            f"{cfg.current_study().dir}. Run the annotate stage before loading."
        )
    return key


def cell_type_for(cluster: str) -> str:
    """Return the cell type label for a cluster id ("not yet called" when unlabelled).
    KeyError if unknown."""
    if cluster not in cfg.KNOWN_CLUSTERS:
        raise KeyError(f"[data] unknown cluster {cluster!r}")
    return cfg.current_study().label_for(cluster)


# --------------------------------------------------------------------------- #
# Panel (the absence primitive)
# --------------------------------------------------------------------------- #
def is_control(gene: str) -> bool:
    """True if ``gene`` is a control probe, by vendor name or by its panel annotation.

    Controls are excluded from every gene frame (never a member, never in a
    denominator). The lattice still reads them NEVER_MEASURED, so callers that speak
    about one branch on this and :func:`control_annotation` instead.
    """
    if is_control_probe(gene):
        return True
    # The annotation half: names change between panel versions, the annotation
    # column does not. Same join as ``XeniumAdapter._panel_genes``.
    return str(gene).strip().upper() in _annotated_control_names()


@_per_study
def _annotated_control_names() -> frozenset[str]:
    """Panel names whose ``annotation`` marks them control probes, upper-cased, per study.

    Empty (not an error) when the panel is unreadable; the name rule still answers.
    """
    try:
        df = _panel_table()
    except (FileNotFoundError, ValueError, KeyError):
        return frozenset()
    return frozenset(
        str(g).strip().upper()
        for g, note in zip(df["gene"], df["annotation"])
        if is_control_annotation(note)
    )


@_per_study
def _panel_table() -> pd.DataFrame:
    """``panel.parquet`` exactly as the vendor wrote it: panel genes AND controls. The single read."""
    path = _require(_panel_parquet(), "scripts prep (panel.parquet)")
    df = pd.read_parquet(path)
    if "gene" not in df.columns:
        raise ValueError("[data] panel.parquet has no column called gene")
    return df.reindex(columns=_PANEL_COLS, fill_value="")            # the others are optional, as pipeline/stages/prep.py says


@_per_study
def load_panel() -> pd.DataFrame:
    """Return the panel GENES: gene, ensembl_id, annotation. Controls excluded.

    Controls would inflate every coverage denominator; they stay in the file and
    remain nameable via :func:`is_control` / :func:`control_annotation`.
    """
    df = _panel_table()
    genes = df["gene"].astype(str)
    return df.loc[~genes.map(is_control), _PANEL_COLS].reset_index(drop=True)


@_per_study
def _panel_gene_set() -> frozenset[str]:
    """Panel gene names, stripped and upper-cased, derived FROM the file."""
    return frozenset(load_panel()["gene"].astype(str).str.strip().str.upper())


def panel_contains(gene: str) -> bool:
    """True iff ``gene`` is on the panel (stripped, case-insensitive).

    THE absence primitive, derived FROM the panel file. The absence of a gene NOT on
    the panel is never evidence against a cell type. Normalised exactly as
    ``Frame.contains`` (strip + upper) so both engines agree.
    """
    return str(gene).strip().upper() in _panel_gene_set()


def panel_annotation(gene: str) -> str | None:
    """Return the panel Annotation for ``gene`` (case-insensitive), or None off-panel."""
    df = load_panel()
    hit = df[df["gene"].astype(str).str.upper() == gene.upper()]
    if hit.empty:
        return None
    return str(hit.iloc[0]["annotation"])


def control_annotation(gene: str) -> str | None:
    """The panel file's annotation for a CONTROL probe, or None if ``gene`` is not one.

    Lets callers say what a control is instead of "never measured". None also for a
    control not in the file; callers branch on :func:`is_control`, not this.
    """
    if not is_control(gene):
        return None
    df = _panel_table()
    hit = df[df["gene"].astype(str).str.upper() == str(gene).strip().upper()]
    if hit.empty:
        return None
    return str(hit.iloc[0]["annotation"])


# --------------------------------------------------------------------------- #
# Spatial readers (files produced by sibling agents — pure readers only)
# --------------------------------------------------------------------------- #
@_per_study
def load_cells() -> pd.DataFrame:
    """Return per-cell coordinates + cluster labels (cell_id, cluster, x, y).

    Reads data/cells/cells.parquet (produced by the R prep step). Fails loudly
    with a named FileNotFoundError if the file is missing.
    """
    return read_table(_cells_parquet(), _cells_csv(), "scripts/prep_data.R (cells.parquet/.csv)")


def get_cluster_cells(cluster: str) -> pd.DataFrame:
    """Return only the cells belonging to ``cluster``. KeyError if unknown id."""
    if cluster not in cfg.KNOWN_CLUSTERS:
        raise KeyError(
            f"[data] unknown cluster {cluster!r}; known: {sorted(cfg.KNOWN_CLUSTERS)}"
        )
    cells = load_cells()
    return cells[cells["cluster"] == cluster].reset_index(drop=True)


@_per_study
def load_umap() -> pd.DataFrame:
    """Return UMAP coordinates per cell (cell_id, umap_1, umap_2, cluster).

    Reads data/embeddings/umap.parquet (produced by the R prep step).
    """
    return read_table(_umap_parquet(), _umap_csv(), "scripts/prep_data.R (umap.parquet/.csv)")


_EXPR_BY = "scripts/prep_expr.py (expr.parquet/.csv)"


def genes_of(table: Path) -> tuple[str, ...]:
    """The genes of a parquet table that has a row for each cell. Labels of pandas are none (:func:`by_place`)."""
    schema = pq.read_schema(table)
    if "cell_id" not in schema.names:
        return ()
    labels = {*_NAMES, *map(str, (schema.pandas_metadata or {}).get("index_columns", ()))}
    return tuple(c for c in schema.names if c not in labels and not _LABELS.fullmatch(c))


@_per_study
def expr_genes() -> tuple[str, ...]:
    """The genes with a value for each exported cell."""
    if (path := _expr_parquet()).exists():
        return genes_of(path)
    names = list(read_table(path, _expr_csv(), _EXPR_BY))
    return tuple(c for c in names if c not in _NAMES) if "cell_id" in names else ()


def expr(genes: Iterable[str] = ()) -> pd.DataFrame:
    """Every exported cell (``cell_id``), with its value of these genes. Say which: a table of 5,000 genes and all cells
    needs more memory than a laptop has."""
    return read_table(_expr_parquet(), _expr_csv(), _EXPR_BY, ["cell_id", *genes])


def in_pieces(path: Path, columns: Optional[list[str]] = None, values: int = 50_000_000) -> Iterator[pd.DataFrame]:
    """A table of cells and genes, a piece of the cells at a time, each of about ``values`` numbers. A row keeps the number that it
    has in the whole table."""
    table, before = pq.ParquetFile(path), 0
    for rows in table.iter_batches(max(1, values // len(columns or table.schema.names)), columns=columns):
        piece = by_place(rows.to_pandas())
        piece.index += before
        before += len(piece)
        yield piece


@_per_study
def in_cells() -> dict[str, dict[str, tuple[float, float]]]:
    """Gene, in upper case -> cluster -> (its mean, the share of cells with any of it), over the exported cells. The build
    counted both for the dot plot. Empty when no expression was exported."""
    path = cfg.current_study().viz / "aggregates" / "dotplot.parquet"
    if not path.is_file():
        return {}
    df = pd.read_parquet(path, columns=["gene", "cluster", "mean", "pct"])
    return {str(g).upper(): dict(zip(d["cluster"], zip(d["mean"], d["pct"] / 100))) for g, d in df.groupby("gene")}


def holds_more(gene: str, cluster: str, than: Iterable[str]) -> bool:
    """Whether a cluster's exported cells hold more of a gene, on average, than those of every cluster in ``than``.

    A method may give each gene to one cluster only. "Not a marker here" then does not mean that these cells lack it."""
    cells, than = in_cells().get(gene.upper(), {}), tuple(than)
    return bool(than) and cluster in cells and all(cells[cluster][0] > cells.get(c, (0.0, 0.0))[0] for c in than)


def get_density(gene: str, bin_um: int = 50) -> pd.DataFrame:
    """Return precomputed hex-bin density for one marker at one bin size.

    Reads data/density/{gene}_{bin_um}um.parquet (produced by
    scripts/precompute_density.py). A different ``bin_um`` reads a different
    precomputed frame — this reader NEVER re-bins. FileNotFoundError names the
    missing frame so the caller can fall back to the cell map.
    """
    path = _density_dir() / f"{gene}_{int(bin_um)}um.parquet"
    _require(path, "scripts/precompute_density.py (density hexbins)")
    return pd.read_parquet(path)
