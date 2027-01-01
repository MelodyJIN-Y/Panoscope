"""R4, with pixels: no conditionality record, no plot.

Every figure on the spatial stage goes through :func:`render_panel`, which raises
:class:`UndrawableFigure` for a panel that cannot say what it drew, over what
denominator, under what transform, and what it is **not**.

The builders below are pure functions of numbers the caller already has plus the
study manifest and the density ``_index.json``. Nothing here computes a statistic
or asserts a constant the data can answer: the panel denominator is read from the
panel file, and the display downsample is stated, never hidden.
"""

from __future__ import annotations

import html
import json
from typing import Any, Optional

from panoscope.agent import config as cfg
from panoscope.agent.data import _per_study
from panoscope.types.uispec import Conditionality, UndrawableFigure
from panoscope.ui import data_access as da


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #
def render_panel(fig: Any, cond: Conditionality, *, config: Optional[dict] = None,
                 key: Optional[str] = None, small: bool = False) -> None:
    """Draw ``fig`` with its two-line conditionality caption, or raise.

    The caption is :meth:`Conditionality.caption`, cut to its first lines until it is
    clicked; the full record is the hover. Under a ``small`` picture there is room for
    what it holds and no more.
    """
    if not isinstance(cond, Conditionality):
        raise UndrawableFigure(
            f"figure passed to render_panel with {type(cond).__name__} instead of a "
            "Conditionality. A plot with no conditionality record does not draw."
        )

    import streamlit as st

    # Explicit stable key: two identical figures would otherwise raise
    # StreamlitDuplicateElementId and abort the script.
    st.plotly_chart(fig, width="stretch", config=config, key=key)
    title, (line1, line2) = html.escape(_full_record(cond)), map(html.escape, cond.caption())
    st.markdown(f'<div class="plegend" title="{title}">{html.escape(cond.unit_scope)}</div>' if small else
                f'<details class="plegend" title="{title}"><summary><span>{line1}</span><span>{line2}</span></summary></details>',
                unsafe_allow_html=True)


def _full_record(cond: Conditionality) -> str:
    """Every populated field, labelled — the hover expansion of the caption."""
    fields = ("drawn", "denominator", "transform", "not_this", "unit_scope",
              "exclusions", "scale", "rendering", "provenance")
    return "\n".join(
        f"{name.replace('_', ' ')}: {getattr(cond, name)}"
        for name in fields
        if getattr(cond, name)
    )


# --------------------------------------------------------------------------- #
# Grounded fragments (read from files; never asserted)
# --------------------------------------------------------------------------- #
@_per_study
def _read_density_index() -> dict:
    """The density precompute index, parsed and cached per study. Raises if it
    cannot be read, so a failure is never memoised; ``_density_index`` answers ``{}``."""
    return json.loads(da._density_index().read_text(encoding="utf-8"))


def _density_index() -> dict:
    """The parsed index, or ``{}`` — an absent index just means no exclusions line."""
    try:
        return _read_density_index()
    except Exception:  # noqa: BLE001 - see _read_density_index: failures are not cached
        return {}


def _sha(artifact: str) -> str:
    """``viz/cells.csv sha256 219a4588`` — provenance, or '' if unknown."""
    # Study.manifest: cached per study, so a caption never carries another study's digest.
    rec = (cfg.current_study().manifest.get("artifacts") or {}).get(artifact) or {}
    digest = str(rec.get("sha256", ""))
    return f"{artifact} sha256 {digest[:8]}" if digest else ""


def _panel_scope() -> str:
    """How many genes could have been drawn, read from the panel file every time."""
    try:
        n = len(da.panel_names())
    except Exception:  # noqa: BLE001 - an unreadable panel is still a denominator
        return "a targeted panel of unknown size, NOT whole-transcriptome"
    # A targeted panel holds up to 6,175 genes, a whole-transcriptome one far more.
    return f"a {n:,}-gene targeted panel, NOT whole-transcriptome" if n < 10_000 else f"the {n:,} genes that were measured"


def _density_exclusions() -> str:
    idx = _density_index()
    qv, prefixes = idx.get("qv_min"), idx.get("control_prefixes")
    if qv is None or not prefixes:
        return ""
    return f"qv >= {qv:g} · {'/'.join(prefixes)} probes removed"


def _thinning(n_bg_drawn: int, n_bg_total: int, unit: str) -> str:
    """The display downsample, stated. '' when nothing was thinned."""
    if n_bg_drawn >= n_bg_total:
        return ""
    return (
        f"background thinned to {n_bg_drawn:,} of {n_bg_total:,} for rendering; "
        f"{unit} drawn in full"
    )


def _exported(n_expr: int, n_total: int) -> str:
    """How many of the cells the expression was exported for. The breast demo has a subsample; a converted study has all."""
    return (f"expression of all {n_total:,} cells" if n_expr >= n_total else
            f"expression exported for {n_expr:,} of {n_total:,} cells (cluster-stratified subsample)")


def _unit_scope(cluster: str, n_selected: int, n_total: int, sample: str = "") -> str:
    if sample:
        return f"{sample} · {cluster} = {n_selected:,} of {n_total:,} cells"
    return (
        f"{cfg.DATASET_ID} · {cluster} = {n_selected:,} of {n_total:,} cells "
        f"· {len(cfg.CLUSTER_ORDER)} clusters"
    )


def _all_cells_scope(n_total: int) -> str:
    """Scope for a panel coloured by a value: the embedding size, not a draw count
    (what was drawn is the ``rendering`` field's job)."""
    return (
        f"{cfg.DATASET_ID} · every cluster included · {n_total:,} cells in the "
        f"embedding"
    )


# --------------------------------------------------------------------------- #
# The five figures
# --------------------------------------------------------------------------- #
def cell_map_cond(
    *, cluster: str, n_total: int, n_selected: int, n_bg_drawn: int, n_bg_total: int, sample: str = ""
) -> Conditionality:
    """Row 1 left — cell centroids at tissue coordinates, coloured by cluster. ``sample``: the one that is drawn, where
    the study has several."""
    return Conditionality(
        drawn="cell centroids at tissue coordinates, coloured by cluster",
        denominator=(
            f"cluster labels derived from {_panel_scope()}; "
            f"{n_total:,} segmented cells"
        ),
        transform="no transform · tissue um, 1:1 aspect lock, y reversed",
        not_this=(
            "centroids, NOT segmentation boundaries; colour is the cluster label, "
            "not a measured value"
        ),
        unit_scope=_unit_scope(cluster, n_selected, n_total, sample),
        rendering=_thinning(n_bg_drawn, n_bg_total, cluster),
        provenance=_sha("viz/cells.csv"),
    )


def cluster_umap_cond(
    *, cluster: str, n_total: int, n_selected: int, n_in_none: int, n_bg_drawn: int, n_bg_total: int
) -> Conditionality:
    """Row 1 right — the cluster UMAP. A UMAP is a layout: gaps are not distances. It can hold cells that the cell map does
    not, because they are in no cluster (``n_in_none``)."""
    return Conditionality(
        drawn="UMAP embedding, coloured by cluster",
        denominator=(
            f"{n_total:,} embedded cells"
            + (f", {n_in_none:,} of them in no cluster and drawn with the other clusters" if n_in_none else "")
            + f"; layout computed from {_panel_scope()}"
        ),
        transform="UMAP layout from the prep step, 1:1 unit lock",
        not_this=(
            "a layout, NOT a measurement · between-cluster distances are not "
            "interpretable and no statistic is drawn"
        ),
        unit_scope=_unit_scope(cluster, n_selected, n_total),
        rendering=_thinning(n_bg_drawn, n_bg_total, cluster),
        provenance=_sha("viz/umap.csv"),
    )


def feature_umap_cond(
    *, gene: str, n_expr_cells: int, n_total: int, n_bg_drawn: int, n_bg_total: int
) -> Conditionality:
    """A marker row, right — the UMAP recoloured by one gene's expression."""
    return Conditionality(
        drawn=f"{gene} log-normalised per-cell expression on the UMAP",
        denominator=(
            f"{_exported(n_expr_cells, n_total)}; {gene} is 1 gene on {_panel_scope()}"
        ),
        transform=(
            "sqrt colour on expression; cells at or below zero drawn grey beneath"
        ),
        not_this=(
            "not glm_coef, not pearson, not a test · this panel carries no "
            "statistic and no confidence"
        ),
        unit_scope=_all_cells_scope(n_total),
        scale="independent scale · this gene's own maximum; panels are NOT comparable",
        # Only the selected cluster is kept whole; expressing cells outside it thin.
        rendering=_thinning(n_bg_drawn, n_bg_total, "the selected cluster"),
        provenance=_sha("viz/expr.parquet"),
    )


def by_cell_cond(*, what: str, step: float, n_drawn: int, n_total: int, sample: str = "") -> Conditionality:
    """A gene, or a gene set, in the place of each cell: for a study whose transcripts cannot be drawn."""
    return Conditionality(
        drawn=f"{what}, log-normalised expression of each cell, where the cell lies",
        denominator=f"{_exported(n_drawn, n_total)}; {_panel_scope()}",
        transform=(
            f"sqrt colour on expression; each cell is a dot of {step:.0f} um, the highest value on top where "
            "dots meet; cells at or below zero grey"
        ),
        not_this="transcripts that were given to no cell are missing here · not the marker statistic, not a test",
        unit_scope=f"{sample} · {n_drawn:,} of {n_total:,} cells drawn" if sample else "",
        scale="the same colour is the same value in every sample; pictures of different genes are NOT comparable",
        provenance=_sha("viz/expr.parquet"),
    )


def _density_shape(hb: Any, bin_um: int, densest: Any = None) -> tuple[str, str, str]:
    """(transform, scale, rendering) shared by both density panels. ``densest``: the frame that sets a shared scale."""
    n_bins = 0 if hb is None or hb.empty else len(hb)
    dmax = 0.0 if not n_bins else float((hb if densest is None else densest)["density"].max())
    norm = _density_index().get("normalization", "density = count / bin area")
    return (
        f"{bin_um} um square bins, area-normalised ({norm}), sqrt colour; "
        "colourbar ticks labelled in per-bin transcript count",
        f"independent scale · max {dmax:.4g} tx/um2 in this panel; "
        "panels are NOT comparable" if densest is None else
        f"shared scale · the same colour is the same density in every panel, up to {dmax:.4g} tx/um2; "
        "a gene that the probes catch better still looks denser",
        f"{n_bins:,} occupied bins drawn; empty bins transparent",
    )


def gene_density_cond(*, gene: str, hb: Any, bin_um: int, densest: Any = None) -> Conditionality:
    """A marker row, left — one gene's precomputed transcript density."""
    transform, scale, rendering = _density_shape(hb, bin_um, densest)
    return Conditionality(
        drawn=f"{gene} transcript detections, pre-segmentation",
        denominator=_panel_scope(),
        transform=transform,
        not_this="not per-cell expression, not a statistic · no test and no q-value",
        exclusions=_density_exclusions(),
        scale=scale,
        rendering=rendering,
        provenance=f"viz/hexbin/{gene}_{bin_um}um.parquet",
    )


def set_density_cond(
    *, program: str, hb: Any, bin_um: int, n_genes: int, n_drawn: int, densest: Any = None
) -> Conditionality:
    """Pathways row — the leading-edge set's summed transcript density.
    ``n_drawn`` of ``n_genes`` states the genes the sum skipped."""
    transform, scale, rendering = _density_shape(hb, bin_um, densest)
    return Conditionality(
        drawn=(
            f"{program} leading-edge transcript detections · the SUM of "
            f"{n_drawn} of {n_genes} driving genes' densities, pre-segmentation"
        ),
        denominator=_panel_scope(),
        transform=transform,
        not_this=(
            "not the enrichment score and not its q-value · a sum of measured "
            "densities, not a test"
        ),
        exclusions=_density_exclusions(),
        scale=scale,
        rendering=rendering,
        provenance=f"viz/hexbin/*_{bin_um}um.parquet ({n_drawn} frames summed)",
    )


def leading_edge_umap_cond(
    *, program: str, n_genes: int, n_drawn: int, n_expr_cells: int,
    n_total: int, n_bg_drawn: int, n_bg_total: int,
) -> Conditionality:
    """Pathways row, right — leading-edge activity on the UMAP."""
    return Conditionality(
        drawn=(
            f"{program} leading-edge activity · the MEAN per-cell expression of "
            f"{n_drawn} of {n_genes} driving genes, on the UMAP"
        ),
        denominator=(
            f"{_exported(n_expr_cells, n_total)}; driving genes drawn from {_panel_scope()}"
        ),
        transform=(
            "mean across the drawn genes, then sqrt colour; cells at or below "
            "zero drawn grey beneath"
        ),
        not_this=(
            "not the enrichment score, not its q-value, and not a per-cell "
            "activity test"
        ),
        unit_scope=_all_cells_scope(n_total),
        scale="independent scale · this program's own maximum; panels are NOT comparable",
        # Only the selected cluster is kept whole; expressing cells outside it thin.
        rendering=_thinning(n_bg_drawn, n_bg_total, "the selected cluster"),
        provenance=_sha("viz/expr.parquet"),
    )


def gene_set_plane_cond(*, cluster: str, n_drawn: int, n_sets: int) -> Conditionality:
    """The gene sets of one cluster: how strongly each is enriched, against how much of it the panel can see."""
    return Conditionality(
        drawn=f"{n_drawn} of the {n_sets} gene sets that the result holds for {cluster}: those with a number",
        denominator=f"genes of a set counted among {_panel_scope()}",
        transform="the method's own z, and a count of genes; nothing is worked out for the figure",
        not_this="a set in the grey strip could not be judged, which is not the same as not enriched",
    )


def dotplot_cond(
    *, genes_drawn: int, genes_selected: int, n_clusters: int,
    n_expr_cells: int, n_total: int, of: str = "selected genes",
    silent: str = "a gene with no exported expression has no row here",
) -> Conditionality:
    """The across-cluster dot plot. Its mean and percentage were counted by the build
    (``pipeline/stages/aggregates.py``), and its ``transform`` says so."""
    return Conditionality(
        drawn=(
            f"mean per-cell expression (colour) and % of cells expressing (dot "
            f"area) for {genes_drawn} of {genes_selected} {of} "
            f"across {n_clusters} clusters"
        ),
        denominator=(
            f"{_exported(n_expr_cells, n_total)}; genes from {_panel_scope()}"
        ),
        transform=(
            "mean and % expressing (value > 0) counted from the exported per-cell "
            "values when the study was built; sqrt colour on the mean, colourbar "
            "labelled in real mean units"
        ),
        not_this=(
            "not the marker statistic · no glm_coef, no pearson, no significance "
            f"test; {silent}"
        ),
        provenance=_sha("viz/expr.parquet"),
    )
