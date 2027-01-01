"""The spatial stage: a fixed grid of linked Plotly views for the selected markers.

Public entry point: ``render_spatial_stage(cluster)``. Row 1 is the cluster cell
map beside the cluster UMAP, with the study's other samples small under them; then
one density | feature-UMAP row per selected marker, or the marker cell by cell where the transcripts cannot be drawn; then a
dot plot across clusters.

Every control here is a viewing control: the bin size picks a precomputed,
area-normalized frame and the selection picks genes; neither changes a value.
Tissue panels lock a 1:1 aspect. A missing frame renders a placeholder, never a
faked plot. Streamlit and Plotly are imported lazily.
"""


from __future__ import annotations

import html
from panoscope.agent import config as cfg
from typing import Any, Optional

import numpy as np
import pandas as pd

from panoscope.cases.store import Case
from panoscope.data.study import natural_key
from panoscope.types.measured import MeasuredState
from panoscope.ui import conditionality as cnd
from panoscope.ui import data_access as da
from panoscope.ui import format as fmt
from panoscope.ui import nav, state, surface

# --------------------------------------------------------------------------- #
# Constants — all purely cosmetic (viewing only)
# --------------------------------------------------------------------------- #
# Display-only cap on BACKGROUND points; the selected cluster is always drawn in full.
_MAX_BG_POINTS = 45_000

_FADE_COLOR = "#D3D8DC"        # non-selected cells on the cell map (muted grey)
# Plasma ramp (higher = brighter), shared by density, feature UMAP and dot plot.
# Values are sqrt-transformed where drawn so sparse signal stays visible.
_PLASMA = [
    [0.0, "#0D0887"],
    [0.2, "#7E03A8"],
    [0.4, "#CC4778"],
    [0.6, "#F1605D"],
    [0.8, "#FCA636"],
    [1.0, "#F0F921"],
]

# Panel heights; paired panels share one so a row's two columns line up.
_PLOT_HEIGHT = 300          # UMAP (abstract space — free ratio)
_TISSUE_HEIGHT = 300        # cell map / density (ratio-locked tissue image)
_VIOLIN_HEIGHT = 340        # full-width grouped violin
_SMALL_HEIGHT = 130         # one of the other samples, under the map
K_ONE_SCALE = "density_one_scale"
_PLOT_BG = "#FFFFFF"


# --------------------------------------------------------------------------- #
# Small lazy-import helpers (keep the module import-safe with no server)
# --------------------------------------------------------------------------- #
def _st() -> Any:
    import streamlit as st

    return st


# --------------------------------------------------------------------------- #
# Stage-local styling (theme custom properties).
# --------------------------------------------------------------------------- #
_STAGE_CSS = """
.ptitle {
  font-family: var(--mono, ui-monospace, monospace); font-size: 11px;
  color: var(--faint, #9AA3AB); margin: 2px 0 2px; letter-spacing: .02em;
}
.ptitle b { color: var(--accent, #0F7B87); font-weight: 600; }
.ctrl-lbl {
  font-family: var(--mono, ui-monospace, monospace); font-size: 11px;
  color: var(--faint, #9AA3AB); text-transform: uppercase; letter-spacing: .06em;
  margin: 0; line-height: 1; transform: translateY(-5px);
}
/* Bin control: put the label and the radio on one baseline. Center the row and
   drop the radio's reserved (collapsed) label space so nothing pushes it down. */
div[class*="st-key-pano_binctl"] [data-testid="stHorizontalBlock"] { align-items: center; }
div[class*="st-key-pano_binctl"] [data-testid="stRadio"] > label { display: none; }
div[class*="st-key-pano_binctl"] [data-testid="stRadio"] { margin: 0; }
div[class*="st-key-pano_binctl"] [data-testid="stRadio"] [role="radiogroup"] { align-items: center; }
.pempty {
  display: flex; align-items: center; justify-content: center; text-align: center;
  font-family: var(--mono, ui-monospace, monospace); font-size: 12px;
  color: var(--muted, #606A73); background: var(--hair2, #EEF0F2);
  border: 1px dashed var(--hair, #E4E7EA); border-radius: 10px; padding: 0 24px;
}
"""


def _inject_stage_css() -> None:
    """Inject stage-local CSS on EVERY run: Streamlit drops elements not re-emitted."""
    _st().markdown(f"<style>{_STAGE_CSS}</style>", unsafe_allow_html=True)


def _go() -> Any:
    import plotly.graph_objects as go

    return go


# --------------------------------------------------------------------------- #
# Shared Plotly layouts
# --------------------------------------------------------------------------- #
def _base_layout(
    go_mod: Any, *, showlegend: bool, height: int = _PLOT_HEIGHT, equal_aspect: bool = False
) -> Any:
    """A shared, chrome-light Plotly layout with hidden axes. ``equal_aspect`` locks
    1:1 scaling so an embedding keeps its shape."""
    axis = dict(
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        ticks="",
        visible=False,
        fixedrange=True,   # view locked — no zoom/pan (hover still works)
    )
    yaxis = dict(axis)
    if equal_aspect:
        yaxis.update(scaleanchor="x", scaleratio=1)
    return go_mod.Layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor=_PLOT_BG,
        plot_bgcolor=_PLOT_BG,
        xaxis=axis,
        yaxis=yaxis,
        showlegend=showlegend,
        font=dict(family="Space Grotesk, system-ui, sans-serif"),
        dragmode=False,
    )


def _tissue_layout(go_mod: Any, *, height: int = _TISSUE_HEIGHT) -> Any:
    """Layout for a true tissue image (cell map / density): 1:1 micron aspect, y
    reversed so the map reads like the slide."""
    lay = _base_layout(go_mod, showlegend=False, height=height, equal_aspect=True)
    lay.yaxis.autorange = "reversed"  # tissue reads top-down like the slide
    return lay


# Plotly display config: the view is LOCKED (no zoom, pan or toolbar); hover stays on.
_PLOT_CONFIG: dict[str, Any] = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def _panel_title(html: str) -> None:
    """A small mono title above a panel (e.g. the gene name for a small-multiple)."""
    st = _st()
    st.markdown(f'<div class="ptitle">{html}</div>', unsafe_allow_html=True)


def _empty_panel(message: str, *, height: int = _PLOT_HEIGHT) -> None:
    """Render the honest empty state (never a faked plot)."""
    st = _st()
    st.markdown(
        f'<div class="pempty" style="height:{height}px">{message}</div>',
        unsafe_allow_html=True,
    )


def _legend_line(html: str) -> None:
    """A small mono caption under a view (the plegend row from the wireframe)."""
    st = _st()
    st.markdown(f'<div class="plegend">{html}</div>', unsafe_allow_html=True)


def _fmt_val(v: float) -> str:
    """Format a colorbar tick value with magnitude-appropriate precision."""
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 100:
        return f"{v:.0f}"
    if av >= 1:
        return f"{v:.1f}"
    if av >= 0.01:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _colorbar(tickvals: list, ticktext: list, title: str) -> dict:
    """A compact right-edge colorbar with explicit tick positions + labels."""
    return dict(
        title=dict(
            text=title, side="right",
            font=dict(family="IBM Plex Mono, monospace", size=9, color="#606A73"),
        ),
        thickness=7,
        len=0.62,
        x=1.0,
        xpad=3,
        outlinewidth=0,
        tickvals=tickvals,
        ticktext=ticktext,
        tickfont=dict(family="IBM Plex Mono, monospace", size=8, color="#606A73"),
    )


def _sqrt_colorbar(vmax: float, title: str) -> dict:
    """Colorbar for a sqrt-mapped value: tick POSITIONS on the sqrt scale, LABELS
    in real units. Three ticks (0, mid, max) keep it legible in a small panel."""
    vmax = float(vmax) if vmax and vmax > 0 else 1.0
    orig = [0.0, vmax * 0.5, vmax]
    return _colorbar([v ** 0.5 for v in orig], [_fmt_val(v) for v in orig], title)


def _count_colorbar(dmax: float, count_max: float) -> dict:
    """Colorbar for the density panel, labelled in bin counts.

    Colour stays sqrt(area-normalized density) so a coarser bin never looks hotter;
    within one bin size count is proportional to density, so the labels map exactly.
    """
    dmax = float(dmax) if dmax and dmax > 0 else 1.0
    dens_ticks = [0.0, dmax * 0.5, dmax]
    count_ticks = [0.0, count_max * 0.5, count_max]
    return _colorbar(
        [d ** 0.5 for d in dens_ticks],
        [f"{int(round(c)):,}" for c in count_ticks],
        "count",
    )


# --------------------------------------------------------------------------- #
# Display-only downsample of a background frame (never touches selected cluster)
# --------------------------------------------------------------------------- #
def _downsample_bg(df: pd.DataFrame, keep_mask: pd.Series, bg_cap: int) -> pd.DataFrame:
    """Return ``df`` with every ``keep_mask`` row kept in full plus at most
    ``bg_cap`` background rows (fixed seed). Display only, never a value."""
    keep = df[keep_mask]
    rest = df[~keep_mask]
    if len(rest) > bg_cap:
        rest = rest.sample(n=bg_cap, random_state=0)
    return pd.concat([keep, rest], axis=0)


# --------------------------------------------------------------------------- #
# Cell-type labels for hover (read the authoritative key; never computes a value)
# --------------------------------------------------------------------------- #
def _cluster_celltype_map() -> dict:
    """Map each cluster id to its displayed cell-type label (override-aware) for
    hover; blank reads as ``unassigned``."""
    from panoscope.ui import data_access as _da
    from panoscope.ui.review import revealed

    # An unrevealed cluster's label is still only a proposal: hover shows its id.
    labels = {
        c: _da.display_cell_type(c).replace("_", " ") if revealed(c) else c
        for c in cfg.CLUSTER_ORDER
    }
    labels[""] = "unassigned"
    return labels


# --------------------------------------------------------------------------- #
# Declared views — what this study's manifest says was never prepped
# --------------------------------------------------------------------------- #
# A view the manifest declares unavailable refuses to draw and names the prep step
# that would produce it. Guarded in the renderers, which enrichment_spatial reuses.
_VIEW_SOURCE: dict[str, str] = {
    "cell_map": "viz/cells.parquet · the position and the cluster of each cell",
    "umap": "viz/umap.parquet · a UMAP of the cells",
    "density": "viz/hexbin/ · the position of each transcript",
    "expr": "viz/expr.parquet · the counts of each cell",
}
_VIEW_LABEL: dict[str, str] = {
    "cell_map": "cell map",
    "umap": "UMAP",
    "density": "transcript density",
    "expr": "per-cell expression",
}


def _unavailable(*views: str) -> Optional[str]:
    """The first of ``views`` this study declares unavailable, or None to draw.

    The manifest may only veto a view; unknown or unreadable reads as available and
    the loader stays the backstop. Density is stored for all samples together, and each
    sample has its own coordinates, so with several samples there is none to draw.
    """
    try:
        declared = cfg.current_study().views_available
    except Exception:  # noqa: BLE001 - no readable manifest is not a veto
        return None
    return next((v for v in views if not declared.get(v, True) or (v == "density" and _samples())), None)


def _unavailable_panel(view: str, *, height: int = _PLOT_HEIGHT) -> None:
    """State the absent view plainly: what is missing, and what would produce it."""
    _empty_panel(
        f"{_VIEW_LABEL.get(view, view)} not prepared for this study"
        f'<br><span style="color:var(--muted,#606A73)">'
        f"would come from {_VIEW_SOURCE.get(view, view)}</span>",
        height=height,
    )


def _no_figure(gene: str, what: str) -> str:
    """Why this gene has no figure. Never measured, and not prepared, are two different facts."""
    from panoscope.agent import data

    try:
        measured = data.panel_contains(gene)
    except Exception:  # noqa: BLE001 - no readable panel: claim nothing about what was measured
        measured = True
    return f"{gene}: {what} not prepared for this study" if measured else f"{gene} was never measured: it is not on this study's panel"


# --------------------------------------------------------------------------- #
# Samples: one on the map, the others small beneath it (interface-design §4)
# --------------------------------------------------------------------------- #
def _samples() -> list[str]:
    """The samples whose cells have a place, in name order, or none when there is one: then nothing has to be chosen."""
    try:
        cells = da.cells_df()
    except (FileNotFoundError, ValueError):
        return []
    names = sorted(map(str, cells["sample"].dropna().unique()), key=natural_key) if "sample" in cells else []
    return names if len(names) > 1 else []


def _on_the_map(cluster: str) -> str:
    """Which sample the map of this cluster shows. Kept for each cluster: a choice made on another one, an hour ago and
    out of sight, must not decide what a call here rests on (interface-design §4.7)."""
    names, chosen = _samples(), _st().session_state.get(f"sample_on_map_{cluster}")
    return chosen if chosen in names else names[0] if names else ""


def _render_other_samples(cluster: str, what: str = "", expr: Any = None) -> None:
    """The other samples, small: where the cluster lies, each under a button that puts it on the map, or ``what`` in the
    colours of its large picture. What is chosen in the table stays chosen."""
    shown = _on_the_map(cluster)
    others = [s for s in _samples() if s != shown]
    if not others or (what and expr is None):
        return
    st, go, cells = _st(), _go(), da.cells_df()
    _panel_title(f"{html.escape(what)} in the other samples, in the same colours" if what else
                 f"{cluster} in the other samples <span style='color:var(--faint)'>· this shows where they differ; that they "
                 "look alike proves nothing</span>")
    for i in range(0, len(others), 4):
        for col, name in zip(st.columns(4, gap="small"), others[i:i + 4]):
            with col:
                if what:
                    _render_by_cell(expr, what, name, small=True)
                    continue
                st.button(name, key=f"sample_{name}_{cluster}", width="stretch", help="Put this sample on the map",
                          on_click=st.session_state.__setitem__, args=(f"sample_on_map_{cluster}", name))
                here = cells[cells["sample"] == name]
                mine, step = here["cluster"] == cluster, _dot_um(here, _SMALL_HEIGHT)
                fig = go.Figure(layout=_tissue_layout(go, height=_SMALL_HEIGHT))
                for part, colour in ((here[~mine], _FADE_COLOR), (here[mine], fmt.cluster_color(cluster))):
                    _add_dots(fig, go, part, step, [[0, colour], [1, colour]])
                n, total = int(mine.sum()), len(here)
                cnd.render_panel(fig, cnd.cell_map_cond(cluster=cluster, n_total=total, n_selected=n, n_bg_drawn=total - n,
                                                        n_bg_total=total - n, sample=name),
                                 config=_PLOT_CONFIG, key=f"pano_sample_{name}_{cluster}", small=True)


def _dot_um(cells: pd.DataFrame, across: int) -> float:
    """How wide the dot of a cell is: one part in ``across`` of the tissue, and never less than half the usual distance
    between two cells, so that a sparse section can still be seen."""
    w, h = np.ptp(cells["x"]), np.ptp(cells["y"])
    return max(w / across, h / across, (w * h / max(len(cells), 1)) ** 0.5 / 2) or 1.0


def _add_dots(fig: Any, go: Any, cells: pd.DataFrame, step: float, colours: list, value: Any = 1.0, top: float = 1.0,
              **bar: Any) -> None:
    """Cells as one image: a dot of ``step`` um where each lies, the highest value on top. A browser keeps eight of the
    point pictures used elsewhere on this page and blanks the first when there are more, so what is drawn once for each
    sample is drawn like this."""
    if cells.empty:
        return
    ix, iy = (np.floor(cells[c].to_numpy() / step).astype(int) for c in ("x", "y"))
    x0, y0 = ix.min(), iy.min()
    z = np.full((iy.max() - y0 + 1, ix.max() - x0 + 1), np.nan, dtype="float32")
    np.fmax.at(z, (iy - y0, ix - x0), value)
    fig.add_trace(go.Heatmap(z=z, x0=(x0 + 0.5) * step, dx=step, y0=(y0 + 0.5) * step, dy=step, zmin=0, zmax=top,
                             colorscale=colours, hoverinfo="skip", **{"showscale": False, **bar}))


def _by_cell() -> bool:
    """True when where a gene lies can be shown cell by cell only, because the study's transcripts cannot be drawn."""
    return bool(_unavailable("density")) and not _unavailable("cell_map", "expr")


def _render_by_cell(expr: Any, what: str, sample: str = "", *, small: bool = False) -> None:
    """``what``, as (cell_id, value), in the place of each cell of one sample. Every sample has the same colours."""
    height = _SMALL_HEIGHT if small else _TISSUE_HEIGHT
    if expr is None:
        _empty_panel(_no_figure(what, "expression per cell"), height=height)
        return
    go, cells = _go(), da.cells_df()
    if sample:
        cells = cells[cells["sample"] == sample]
    at = cells.merge(expr, on="cell_id")            # a cell whose expression was not exported is left out: it is not a zero
    if at.empty:
        _empty_panel(f"no expression was exported for the cells of {html.escape(sample or 'this study')}", height=height)
        return
    on, step, top = at[at["value"] > 0], _dot_um(cells, height), float(expr["value"].clip(lower=0).max())
    fig = go.Figure(layout=_tissue_layout(go, height=height))
    _add_dots(fig, go, at, step, [[0, _FADE_COLOR], [1, _FADE_COLOR]])
    _add_dots(fig, go, on, step, _PLASMA, on["value"] ** 0.5, top ** 0.5,
              **({} if small else {"showscale": True, "colorbar": _sqrt_colorbar(top, "expr")}))
    cnd.render_panel(fig, cnd.by_cell_cond(what=what, step=step, n_drawn=len(at), n_total=len(cells), sample=sample),
                     config=_PLOT_CONFIG, key=f"pano_cells_{what}_{sample}", small=small)


def render_arms(gene: str, arms: dict[str, Any]) -> None:
    """A gene cell by cell on the tissue of each condition, all in the same colours. Never the difference between them:
    nobody measured that."""
    held, expr = _samples(), None if _unavailable("cell_map", "expr") else da.marker_expr_col(gene)
    if expr is None:
        return
    _inject_stage_css()
    for arm, names in arms.items():
        if here := [s for s in held if s in names]:
            _panel_title(f"<b>{html.escape(gene)}</b> in {html.escape(arm)} <span style='color:var(--faint)'>· "
                         f"{f'the first 4 of its {len(here)} samples' if len(here) > 4 else 'its samples'}, every picture in the same colours</span>")
            for col, name in zip(_st().columns(4, gap="small"), here):
                with col:
                    _render_by_cell(expr, gene, name, small=True)


def render_context(cluster: str) -> None:
    """Row 1 — cluster context: cell map (tissue) beside cluster UMAP (abstract), and the other samples under them."""
    st = _st()
    r1_left, r1_right = st.columns(2, gap="medium")
    with r1_left:
        shown = _on_the_map(cluster)
        _panel_title(f"Cell map <span style='color:var(--faint)'>· {f'sample {html.escape(shown)}' if shown else 'tissue'}</span>")
        _render_cell_map(cluster)
    with r1_right:
        _panel_title("UMAP <span style='color:var(--faint)'>· clusters</span>")
        _render_umap(cluster, feature=False)
    if not _unavailable("cell_map"):
        _render_other_samples(cluster)


# --------------------------------------------------------------------------- #
# View 1 — Cell map (tissue image; ratio-locked)
# --------------------------------------------------------------------------- #
def _render_cell_map(cluster: str) -> None:
    """Scattergl of the cells of one sample at tissue x/y; the selected cluster in
    colour, the rest faded to grey."""
    missing = _unavailable("cell_map")
    if missing:
        _unavailable_panel(missing, height=_TISSUE_HEIGHT)
        return

    go = _go()

    cells = da.cells_df()
    if cells.empty:
        _empty_panel("no cell coordinates available", height=_TISSUE_HEIGHT)
        return

    if shown := _on_the_map(cluster):
        cells = cells[cells["sample"] == shown]
    sel_mask = cells["cluster"] == cluster
    view = _downsample_bg(cells, sel_mask, _MAX_BG_POINTS)

    fig = go.Figure(layout=_tissue_layout(go))
    _selected_vs_rest(fig, go, view, cluster, "x", "y", bg_opacity=0.55)

    cnd.render_panel(
        fig,
        cnd.cell_map_cond(
            cluster=cluster,
            n_total=len(cells),
            n_selected=int(sel_mask.sum()),
            n_bg_drawn=int((view["cluster"] != cluster).sum()),
            n_bg_total=int((~sel_mask).sum()),
            sample=shown,
        ),
        config=_PLOT_CONFIG,
        key=f"pano_cellmap_{cluster}",
    )


# --------------------------------------------------------------------------- #
# View 2 — UMAP (cluster colour in Row 1; per-gene feature colour in gene rows)
# --------------------------------------------------------------------------- #
def _render_umap(cluster: str, *, feature: bool, gene: Optional[str] = None) -> None:
    """Scattergl in UMAP space.

    ``feature=False``: cluster-coloured. ``feature=True``: recoloured by ``gene``'s
    per-cell expression, falling back to cluster colour with a note when the gene
    has none exported.
    """
    # The feature recolour also needs the expression matrix, not just the embedding.
    missing = _unavailable("umap", "expr") if feature else _unavailable("umap")
    if missing:
        _unavailable_panel(missing)
        return

    go = _go()

    umap = da.umap_df()
    if umap.empty:
        _empty_panel("no UMAP embedding available")
        return

    expr = da.marker_expr_col(gene) if (feature and gene) else None

    sel_mask = umap["cluster"] == cluster
    view = _downsample_bg(umap, sel_mask, _MAX_BG_POINTS)
    n_sel = int(sel_mask.sum())
    n_bg_total = int((~sel_mask).sum())
    n_bg_drawn = len(view) - n_sel

    fig = go.Figure(layout=_base_layout(go, showlegend=False, equal_aspect=True))

    if feature and gene and expr is not None:
        _umap_feature(fig, go, view, expr, cluster)
        cnd.render_panel(
            fig,
            cnd.feature_umap_cond(
                gene=gene,
                n_expr_cells=len(expr),
                n_total=len(umap),
                n_bg_drawn=n_bg_drawn,
                n_bg_total=n_bg_total,
            ),
            config=_PLOT_CONFIG,
            key=f"pano_umap_feature_{cluster}_{gene}",
        )
        return

    # Cluster-coloured UMAP: Row 1, or a gene with no exported expression.
    _selected_vs_rest(fig, go, view, cluster)
    cnd.render_panel(
        fig,
        cnd.cluster_umap_cond(
            cluster=cluster,
            n_total=len(umap),
            n_selected=n_sel,
            n_in_none=int((umap["cluster"].isna() | (umap["cluster"] == "")).sum()),   # one without a marker is a cluster too
            n_bg_drawn=n_bg_drawn,
            n_bg_total=n_bg_total,
        ),
        config=_PLOT_CONFIG,
        # Distinct keys: Row 1 and a gene's fallback draw the same figure.
        key=(f"pano_umap_nofeature_{cluster}_{gene}" if feature and gene
             else f"pano_umap_clusters_{cluster}"),
    )
    if feature and gene and expr is None:
        _legend_line(
            f'<span style="color:var(--absent)">{_no_figure(gene, "expression per cell")}</span> · '
            "showing cluster colour instead"
        )


def _selected_vs_rest(
    fig: Any, go: Any, view: pd.DataFrame, cluster: str,
    x: str = "umap_1", y: str = "umap_2", *, bg_opacity: float = 0.5,
) -> None:
    """Grey out every other cluster and fill the selected one with its palette
    colour; hover shows the cell type. Shared by the cell map and cluster UMAP.
    The legend names the two layers, and a click on a name hides that one."""
    view = view.assign(
        cell_type=view["cluster"].map(_cluster_celltype_map()).fillna("unassigned")
    )
    sel = view[view["cluster"] == cluster]
    bg = view[view["cluster"] != cluster]
    # Two corners that nobody sees: with one layer hidden, the other must stay where it was.
    fig.add_scatter(x=[view[x].min(), view[x].max()], y=[view[y].min(), view[y].max()], mode="markers", marker=dict(opacity=0),
                    showlegend=False, hoverinfo="skip")
    fig.update_layout(showlegend=True, margin_t=28, legend=dict(orientation="h", x=0, y=1, yanchor="bottom", itemsizing="constant",
                                                                itemdoubleclick=False, font=dict(size=11, color="#606A73")))
    fig.add_trace(
        go.Scattergl(
            x=bg[x],
            y=bg[y],
            mode="markers",
            marker=dict(size=1.6, color=_FADE_COLOR, opacity=bg_opacity),
            customdata=bg["cell_type"],
            hovertemplate="%{customdata}<extra></extra>",
            name="other clusters",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=sel[x],
            y=sel[y],
            mode="markers",
            marker=dict(size=2.4, color=fmt.cluster_color(cluster), opacity=0.95),
            customdata=sel["cell_type"],
            hovertemplate="%{customdata}<extra></extra>",
            name=cluster,
        )
    )


def _umap_feature(
    fig: Any, go: Any, view: pd.DataFrame, expr: pd.DataFrame, cluster: str
) -> None:
    """Colour the UMAP by per-cell expression ``expr`` (cell_id, value): non-expressing
    cells as a grey base, expressing cells on top in sqrt plasma, brightest last."""
    merged = view.merge(expr, on="cell_id", how="left")
    vals = merged["value"]
    is_pos = vals > 0
    off = merged[~is_pos]
    pos = merged[is_pos].sort_values("value", ascending=True)

    # The gene's own maximum, not the thinned view's: a viewing control (which
    # cluster is selected) must never change the colourbar's value.
    gene_max = float(expr["value"].max()) if len(expr) else 0.0

    # Base: non-expressing cells, muted grey so they recede into the panel.
    fig.add_trace(
        go.Scattergl(
            x=off["umap_1"],
            y=off["umap_2"],
            mode="markers",
            marker=dict(size=1.8, color=_FADE_COLOR, opacity=0.5),
            hoverinfo="skip",
            showlegend=False,
            name="not expressing",
        )
    )
    # Expressing cells on top, plasma sqrt (higher = brighter) with a numeric colorbar.
    if not pos.empty:
        pos_sqrt = pos["value"].clip(lower=0) ** 0.5
        fig.add_trace(
            go.Scattergl(
                x=pos["umap_1"],
                y=pos["umap_2"],
                mode="markers",
                marker=dict(
                    size=2.4,
                    color=pos_sqrt,
                    colorscale=_PLASMA,
                    cmin=0.0,
                    cmax=float(gene_max ** 0.5) or float(pos_sqrt.max()),
                    opacity=0.92,
                    showscale=True,
                    colorbar=_sqrt_colorbar(gene_max or float(pos["value"].max()), "expr"),
                ),
                hoverinfo="skip",
                showlegend=False,
                name="expression",
            )
        )


# --------------------------------------------------------------------------- #
# View 3 — Density (precomputed, area-normalized hex-bins; tissue image)
# --------------------------------------------------------------------------- #
def _densest(frames: list) -> Any:
    """With one colour scale for all, the frame whose densest bin sets it; else nothing, and every panel has its own."""
    if not _st().session_state.get(K_ONE_SCALE):
        return None
    return max((f for f in frames if f is not None and not f.empty), key=lambda f: f["density"].max(), default=None)


def _frame(gene: str) -> Any:
    try:
        return da.hexbins(gene, state.get_bin_um())
    except Exception:  # noqa: BLE001 - its own panel says why it has none
        return None


def _render_density(gene: str, densest: Any = None) -> None:
    """Precomputed transcript density for ``gene`` at the global bin size, or a
    placeholder when no frame exists (never a synthesized field)."""
    missing = _unavailable("density")
    if missing:
        _unavailable_panel(missing, height=_TISSUE_HEIGHT)
        return

    bin_um = state.get_bin_um()
    try:
        hb = da.hexbins(gene, bin_um)
    except FileNotFoundError:
        _empty_panel(_no_figure(gene, "density"), height=_TISSUE_HEIGHT)
        return
    except Exception:
        _empty_panel(f"{gene}: density unavailable", height=_TISSUE_HEIGHT)
        return
    _render_density_frame(
        hb,
        bin_um,
        cond=cnd.gene_density_cond(gene=gene, hb=hb, bin_um=bin_um, densest=densest),
        key=f"pano_density_gene_{gene}_{bin_um}",
        empty=_no_figure(gene, "density"),
        densest=densest,
    )


def _render_density_frame(
    hb: Any, bin_um: int, *, cond: Any, empty: str = "density not prepared for this study",
    key: str | None = None, densest: Any = None,
) -> None:
    """Draw a hex-density frame (hx, hy, count, density) as a ratio-locked tissue
    image: colour sqrt(density), hover the real values, absent bins transparent.
    ``densest`` is the frame that sets the colours, when every panel shares one scale.

    ``cond`` is required: only the caller knows what the frame is (one gene, or a
    sum over a gene set).
    """
    go = _go()

    if hb is None or hb.empty:
        _empty_panel(empty, height=_TISSUE_HEIGHT)
        return

    dens = hb["density"]
    # Display-only sqrt for colour; hover shows the real values.
    dens_sqrt = (dens.clip(lower=0) ** 0.5).to_numpy(dtype="float64")
    top = hb if densest is None else densest
    cmax = float(top["density"].clip(lower=0).max() ** 0.5) if top["density"].notna().any() else 1.0

    # Data-coordinate cells: each tile is exactly bin_um wide; absent bins stay NaN.
    hx = hb["hx"].to_numpy(dtype="float64")
    hy = hb["hy"].to_numpy(dtype="float64")
    x0, y0 = hx.min(), hy.min()
    nx = int(round((hx.max() - x0) / bin_um)) + 1
    ny = int(round((hy.max() - y0) / bin_um)) + 1
    gx = x0 + np.arange(nx) * bin_um           # column centres, µm
    gy = y0 + np.arange(ny) * bin_um           # row centres, µm
    ix = np.round((hx - x0) / bin_um).astype(int)
    iy = np.round((hy - y0) / bin_um).astype(int)

    z = np.full((ny, nx), np.nan)              # sqrt-density per cell (colour)
    z[iy, ix] = dens_sqrt
    cd = np.full((ny, nx, 2), np.nan)          # hover: real count + real density
    cd[iy, ix, 0] = hb["count"].to_numpy(dtype="float64")
    cd[iy, ix, 1] = dens.to_numpy(dtype="float64")

    fig = go.Figure(layout=_tissue_layout(go))
    fig.add_trace(
        go.Heatmap(
            x=gx,
            y=gy,
            z=z,
            customdata=cd,
            colorscale=_PLASMA,
            zmin=0.0,
            zmax=cmax,
            zsmooth=False,
            xgap=0,
            ygap=0,
            hoverongaps=False,
            hovertemplate=(
                "count %{customdata[0]:.0f}<br>"
                "density %{customdata[1]:.4f} tx/µm²<extra></extra>"
            ),
            colorbar=_count_colorbar(
                float(top["density"].max()) if top["density"].notna().any() else 1.0,
                float(top["count"].max()) if top["count"].notna().any() else 0.0,
            ),
            name="density",
        )
    )

    cnd.render_panel(fig, cond, config=_PLOT_CONFIG, key=key)


# --------------------------------------------------------------------------- #
# View 4 — Dot plot (per-cell expression across clusters)
# --------------------------------------------------------------------------- #
def _render_dotplot(genes: list[str], cluster: str,
                    n_selected: int | None = None) -> None:
    """Dot plot of each selected gene across clusters: size = % of cells expressing,
    colour = mean per-cell expression, both read from the build's table."""
    # Needs both the expression matrix and the cell table's cluster labels.
    missing = _unavailable("expr", "cell_map")
    if missing:
        _unavailable_panel(missing, height=_VIOLIN_HEIGHT)
        return

    # Read from the build; a gene with no exported expression has no rows, never a fake.
    df = da.dotplot_stats(tuple(genes))
    if df is None or df.empty:
        _empty_panel(
            "no per-cell expression is stored for the markers you selected",
            height=_VIOLIN_HEIGHT,
        )
        return
    gene_order = list(dict.fromkeys(df["gene"]))
    fig = _dots(df, df["gene"], cluster, height=max(160, 74 + len(gene_order) * 46))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(gene_order)))   # first-selected gene reads at the top
    cnd.render_panel(
        fig,
        cnd.dotplot_cond(
            genes_drawn=len(gene_order),
            # The uncapped selection, so "N of M" names what the figure left out.
            genes_selected=(len(genes) if n_selected is None else n_selected),
            n_clusters=len(cfg.CLUSTER_ORDER),
            n_expr_cells=da.n_expr_cells(),
            n_total=len(da.cells_df()),
        ),
        config=_PLOT_CONFIG,
        key=f"pano_dotplot_{cluster}",
    )
    _legend_line("dot size = % of cells expressing · colour = mean expression")


def render_known(cluster: str, known: list[tuple[str, str, MeasuredState]]) -> None:
    """The known markers of a call and of its nearest alternative in every cluster, which is what separates the two.
    ``known``: a cell type, one of its markers, and what the method says of that marker here. A gene with no cells to
    draw keeps its place, hatched: without one, nobody would see that it is missing."""
    stats = None if _unavailable("expr", "cell_map") else da.dotplot_stats(tuple(g for _, g, _ in known))
    if not known or stats is None:
        return                                           # the stage below says what this study has no files for
    rows = pd.DataFrame(known, columns=["of", "gene", "state"])
    rows["name"] = [f"{html.unescape(surface._GLYPH[s][0])} {g}" for _, g, s in known]
    never, panel, left = rows["state"] == MeasuredState.NEVER_MEASURED, da.panel_names(), cfg.current_study().left_out
    silent = never & ~rows["gene"].isin(set(stats["gene"]) & set(panel))
    df = rows[~silent].merge(stats, on="gene")
    fig = _dots(df, [df["of"], df["name"]], cluster, height=80 + len(rows) * 28, max_px=18.0)
    # One bar for each row, and only a hatched one has a length, so the rows stay in the order given.
    fig.add_bar(x=silent.astype(int), y=[rows["of"], rows["name"]], orientation="h", xaxis="x2", width=0.8,
                marker=dict(color="#FFFFFF", pattern=dict(shape="/", fgcolor="#D3D8DC", size=7, solidity=0.35)),
                text=[(surface.NO_CLUSTER if g in panel else surface.LEFT_OUT if g.upper() in left else "not on the panel")
                      if s else "" for g, s in zip(rows["gene"], silent)],
                textposition="inside", insidetextanchor="middle", textfont=dict(size=11, color="#606A73"), hoverinfo="skip")
    fig.update_layout(xaxis2=dict(overlaying="x", range=[0, 1], visible=False, fixedrange=True))
    fig.update_yaxes(type="multicategory", autorange="reversed", dividercolor="#D3D8DC")
    _panel_title("Known markers in every cluster <span style='color:var(--faint)'>· of this call" +
                 (", and of what else its markers point at" if rows["of"].nunique() > 1 else "") + "</span>")
    cnd.render_panel(fig, cnd.dotplot_cond(
        genes_drawn=int((~silent).sum()), genes_selected=len(rows), n_clusters=len(cfg.CLUSTER_ORDER), of="known markers",
        n_expr_cells=da.n_expr_cells(), n_total=len(da.cells_df()),
        silent="a hatched gene has no cells to draw here, so nothing follows from its missing dots"), config=_PLOT_CONFIG, key=f"pano_known_{cluster}")
    _legend_line(f"dot size = % of cells expressing · colour = mean expression · {surface._GLYPH[MeasuredState.OBSERVED][0]} a marker of "
                 f"{cluster} · {surface._GLYPH[MeasuredState.TESTED_ABSENT][0]} measured, and not a marker of {cluster}"
                 + (f" · {surface._GLYPH[MeasuredState.NEVER_MEASURED][0]} with dots: {surface.NO_CLUSTER}" if (never & ~silent).any() else ""))


def _dots(df: pd.DataFrame, y: Any, cluster: str, *, height: int, max_px: float = 26.0) -> Any:
    """A dot for each gene in each cluster. The column of ``cluster`` is marked."""
    go, here = _go(), list(cfg.CLUSTER_ORDER).index(cluster)
    pct_max = max(1.0, float(df["pct"].max()))
    sizeref = 2.0 * pct_max / (max_px ** 2)
    mean_max = float(df["mean"].max())
    # Colour by sqrt(mean); the colourbar is labelled in real mean units.
    mean_sqrt = df["mean"].clip(lower=0) ** 0.5
    cmax_sqrt = float(mean_sqrt.max()) if mean_sqrt.notna().any() and mean_sqrt.max() > 0 else 1.0
    _bar_orig = [0.0, mean_max * 0.25, mean_max * 0.5, mean_max] if mean_max > 0 else [0.0, 1.0]
    _bar_tickvals = [v ** 0.5 for v in _bar_orig]
    _bar_ticktext = [f"{v:.1f}" for v in _bar_orig]

    fig = go.Figure(layout=_base_layout(go, showlegend=False, height=height))
    fig.add_vrect(x0=here - 0.5, x1=here + 0.5, fillcolor="#F1F3F4", line_width=0, layer="below")
    fig.add_trace(
        go.Scatter(
            x=df["cluster"],
            y=y,
            mode="markers",
            marker=dict(
                size=df["pct"],
                sizemode="area",
                sizeref=sizeref,
                sizemin=3,
                color=mean_sqrt,
                colorscale=_PLASMA,
                cmin=0.0,
                cmax=cmax_sqrt,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="mean",
                        side="right",
                        font=dict(family="IBM Plex Mono, monospace", size=9, color="#606A73"),
                    ),
                    thickness=8,
                    len=0.7,
                    tickvals=_bar_tickvals,
                    ticktext=_bar_ticktext,
                    tickfont=dict(family="IBM Plex Mono, monospace", size=9, color="#606A73"),
                ),
                line=dict(width=0),
            ),
            customdata=df[["pct", "mean", "gene"]].to_numpy(),
            hovertemplate=(
                "%{customdata[2]} · %{x}<br>%{customdata[0]:.0f}% expressing<br>"
                "mean %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        margin=dict(l=8, r=40, t=8, b=8),
        xaxis=dict(
            visible=True,
            showticklabels=True,
            ticks="outside",
            automargin=True,
            showgrid=True,
            gridcolor="#F1F3F4",
            zeroline=False,
            type="category",
            categoryorder="array",
            categoryarray=list(cfg.CLUSTER_ORDER),
            tickfont=dict(family="IBM Plex Mono, monospace", size=10, color="#606A73"),
        ),
        yaxis=dict(
            visible=True,
            showticklabels=True,
            automargin=True,
            showgrid=True,
            gridcolor="#F1F3F4",
            zeroline=False,
            type="category",
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color="#606A73"),
        ),
    )
    return fig


# --------------------------------------------------------------------------- #
# Global density bin control (one control for every density panel)
# --------------------------------------------------------------------------- #
def _render_density_controls() -> None:
    """The one global bin-size control for every density panel (viewing only)."""
    # No density frames -> no control; the panels below say what is missing.
    if _unavailable("density"):
        return

    st = _st()
    sizes = list(state.BIN_SIZES_UM)
    current = state.get_bin_um()
    idx = sizes.index(current) if current in sizes else sizes.index(state.DEFAULT_BIN_UM)

    with st.container(key="pano_binctl"):
        lbl_col, radio_col, scale_col = st.columns(
            [0.13, 0.45, 0.42], vertical_alignment="center"
        )
        with lbl_col:
            st.markdown('<div class="ctrl-lbl">Bin size</div>', unsafe_allow_html=True)
        with radio_col:
            picked = st.radio(
                "Density bin size (µm)",
                options=sizes,
                index=idx,
                format_func=lambda b: f"{b} µm",
                horizontal=True,
                label_visibility="collapsed",
                key="bin_um_global",
            )
        scale_col.toggle("One colour scale for all", key=K_ONE_SCALE,
                         help="On: the same colour is the same density in every picture. Off: each picture uses its own full range.")
    state.set_bin_um(picked)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def render_spatial_stage(cluster: str) -> None:
    """Render the fixed spatial grid for ``cluster`` (see the module docstring)."""
    st = _st()
    _inject_stage_css()

    render_context(cluster)
    markers = state.active_markers(cluster)

    if not markers:
        _empty_panel(
            "select a marker in the evidence table to see its transcript density, "
            "feature UMAP, and across-cluster distribution",
            height=140,
        )
        return

    st.markdown('<div style="height:22px"></div>', unsafe_allow_html=True)

    _render_density_controls()

    # One small-multiple row per selected marker: density (tissue) | feature UMAP.
    # Where the transcripts cannot be drawn, the cells carry the gene, and the other samples show it too.
    by_cell, densest = _by_cell(), _densest([_frame(g) for g in markers])
    for gene in markers:
        g_left, g_right = st.columns(2, gap="medium")
        with g_left:
            _panel_title(f"<b>{gene}</b> {'by cell' if by_cell else 'transcript detections'}")
            if by_cell:
                _render_by_cell(da.marker_expr_col(gene), gene, _on_the_map(cluster))
            else:
                _render_density(gene, densest)
        with g_right:
            _panel_title(f"<b>{gene}</b> feature UMAP")
            _render_umap(cluster, feature=True, gene=gene)
        if by_cell:
            _render_other_samples(cluster, gene, da.marker_expr_col(gene))

    # Dot plot: expression of the selected genes across all nine clusters.
    _panel_title("Expression across clusters")
    _render_dotplot(markers, cluster,
                    n_selected=len(state.get_selected_markers(cluster)))
    render_keep(cluster, "marker-analysis", markers)


def render_keep(cluster: str, analysis: str, drawn: list[str]) -> None:
    """One press keeps how these pictures are set with the case, so that a decision can point at them. A signed case is
    closed, so there is nothing to keep them with."""
    st, case = _st(), Case.latest(cfg.current_study().id, cluster, analysis)
    if case is not None and case.signed:
        return
    if st.button("Keep these pictures with the case", key=f"keep_view_{cluster}",
                 help="What is drawn and how it is set is written down, and not the pictures. The case can then show them again."):
        from panoscope.ui.conversation import in_words

        by_cell = bool(_unavailable("density"))
        with in_words(st):
            da.session().keep_view(cluster, {"view": "pathways" if analysis == "gene-set-analysis" else "markers", "subject": drawn,
                                             "bin_um": 0 if by_cell else state.get_bin_um(), "sample": _on_the_map(cluster),
                                             "one_scale": not by_cell and bool(st.session_state.get(K_ONE_SCALE))}, analysis)
            st.rerun()


def show_kept(cluster: str, kept: dict[str, Any]) -> None:
    """Set the pictures as they were when somebody kept them, and go to their page."""
    st, sets = _st(), kept["view"] == "pathways"
    state.set_selected_cluster(cluster)
    (state.set_selected_pathways if sets else state.set_selected_markers)(cluster, kept["subject"])
    if kept["bin_um"]:
        state.set_bin_um(kept["bin_um"])
        st.session_state["bin_um_global"], st.session_state[K_ONE_SCALE] = kept["bin_um"], kept["one_scale"]
    if kept["sample"]:
        st.session_state[f"sample_on_map_{cluster}"] = kept["sample"]
    nav.set_page(kept["view"])
