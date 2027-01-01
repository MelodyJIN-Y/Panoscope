"""Cached read layer between the UI and the pure agent modules.

Viewing controls rerun the script and re-read cached frames; they never
recompute a value. Notes and sign-offs are never cached (they mutate at
runtime). The Streamlit cache decorators go through a shim so the module
imports, uncached, without a running app.
"""

from __future__ import annotations

from panoscope.agent import config as cfg
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import pyarrow.parquet as pq

from panoscope.agent import compose
from panoscope.agent import data as agent_data
from panoscope.agent.types import ClusterVerdict, Note
from panoscope.data import spatial
from panoscope.data.study import seen

# Paths read directly; resolution (tree-first, legacy fallback) is agent.data.resolved.
def _density_index() -> Path:
    return agent_data.resolved("viz/hexbin/_index.json", "density/_index.json")


# --------------------------------------------------------------------------- #
# Streamlit-cache shim: the real decorator in the app, identity outside it.
# --------------------------------------------------------------------------- #
def _identity(*_dargs: Any, **_dkw: Any) -> Callable:
    """Return a decorator that leaves the function unchanged (no caching)."""

    def deco(fn: Callable) -> Callable:
        return fn

    return deco


def _cache_data(*dargs: Any, **dkw: Any) -> Callable:
    """``st.cache_data`` keyed on the current study's tree path and its build, else a no-op.

    The study key makes a cross-study cache hit unrepresentable (a path, not an
    id: two data roots may share an id), the build a value from before the last build. ``functools.wraps`` is load-bearing:
    Streamlit derives each function's cache namespace from it.
    """
    try:
        import streamlit as st
    except Exception:  # pragma: no cover - import-time fallback
        return _identity(*dargs, **dkw)

    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def keyed(_study: str, *args: Any, **kw: Any):
            return fn(*args, **kw)

        cached = st.cache_data(*dargs, **dkw)(keyed)

        @wraps(fn)
        def wrapper(*args: Any, **kw: Any):
            study = cfg.current_study()
            return cached(f"{study.dir} {seen(study)}", *args, **kw)

        wrapper.clear = cached.clear  # keep st.cache_data's public API
        return wrapper

    return deco


def _cache_resource(*dargs: Any, **dkw: Any) -> Callable:
    """``st.cache_resource`` if Streamlit is importable, else a no-op decorator."""
    try:
        import streamlit as st

        return st.cache_resource(*dargs, **dkw)
    except Exception:  # pragma: no cover - import-time fallback
        return _identity(*dargs, **dkw)


# --------------------------------------------------------------------------- #
# Marker / panel tables (small; cache forever within a session)
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def markers_df() -> pd.DataFrame:
    """The full jazzPanda top-marker table (280 rows). Cached copy; do not mutate."""
    return agent_data.load_markers()


def tissue_platform() -> tuple[str, str]:
    """(tissue, platform) off the active study's manifest (grounded, derived from the
    data); ``("", "")`` when it is unreadable."""
    try:
        m = cfg.current_study().manifest
        return str(m.get("tissue", "")).strip(), str(m.get("platform", "")).strip()
    except Exception:  # noqa: BLE001 - no manifest just means a plainer label
        return "", ""


@_cache_data(show_spinner=False)
def panel_names() -> list[str]:
    """Sorted list of panel gene names (for autocomplete / search)."""
    return sorted(agent_data.load_panel()["gene"].astype(str).tolist())


# --------------------------------------------------------------------------- #
# Spatial frames (large; the whole point of caching)
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def cells_df() -> pd.DataFrame:
    """All cell coordinates + cluster labels (cell_id, cluster, x, y) — 158k rows."""
    return agent_data.load_cells()


@_cache_data(show_spinner=False)
def cluster_cells_df(cluster: str) -> pd.DataFrame:
    """Cells for one cluster (cell_id, cluster, x, y). Cached per cluster."""
    return agent_data.get_cluster_cells(cluster)


@_cache_data(show_spinner=False)
def umap_df() -> pd.DataFrame:
    """UMAP coordinates per cell (cell_id, umap_1, umap_2, cluster)."""
    return agent_data.load_umap()


@_cache_data(show_spinner=False)
def hexbins(gene: str, bin_um: float = 50) -> pd.DataFrame:
    """Hex-bin density (hx, hy, count, density) for one marker at one bin size.

    SpatialData store first (any ``bin_um``), else the precomputed frames. Raises
    ``FileNotFoundError`` when neither has it, so the caller falls back to the cell map.
    """
    store = cfg.current_study().spatial
    if store.is_dir():
        try:
            return spatial.density(gene, float(bin_um), store)
        except spatial.StoreUnavailable:
            pass  # a directory that is not a readable store -- use the frames
    return agent_data.get_density(gene, int(bin_um))


# --------------------------------------------------------------------------- #
# Marker expression (per-cell, demo markers only; for UMAP feature coloring)
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def n_expr_cells() -> int:
    """How many cells the expression was exported for."""
    return len(agent_data.expr())


@_cache_data(show_spinner=False)
def marker_expr_col(gene: str) -> Optional[pd.DataFrame]:
    """Return (cell_id, value) for one marker, or None if not exported.

    ``value`` is the log-normalized expression column named exactly ``gene``
    (case-insensitive match). Returns None rather than raising when the gene has
    no exported expression, so the feature panel can show its empty state.
    """
    genes = agent_data.expr_genes()
    col = gene if gene in genes else {c.upper(): c for c in genes}.get(gene.upper())
    return None if col is None else agent_data.expr([col])[["cell_id", col]].rename(columns={col: "value"})


@_cache_data(show_spinner=False)
def available_expr_markers() -> list[str]:
    """Gene names with per-cell expression exported (feature-UMAP / violin) —
    all panel genes now, minus the ``cell_id`` key."""
    return list(agent_data.expr_genes())


@_cache_data(show_spinner=False)
def expr_by_cluster(gene: str) -> Optional[pd.DataFrame]:
    """Return (value, cluster) per cell for one gene, for the across-cluster
    violin. Joins the gene's expression onto the authoritative cluster labels
    (``cells_df`` on ``cell_id``). None if the gene has no exported expression.
    """
    col = marker_expr_col(gene)
    if col is None:
        return None
    cl = cells_df()[["cell_id", "cluster"]]
    return col.merge(cl, on="cell_id", how="inner")


# --------------------------------------------------------------------------- #
# Plot aggregates: read from the build (``pipeline/stages/aggregates.py``), never
# computed here. A table the build did not write reads as None, and the figure
# says the view is unavailable.
# --------------------------------------------------------------------------- #
def _aggregate(name: str, columns: Optional[list[str]] = None) -> Optional[pd.DataFrame]:
    from panoscope.pipeline.stages import aggregates

    path = cfg.current_study().viz / aggregates.DIR / name
    if not path.is_file() or set(columns or ()) - set(pq.read_schema(path).names):
        return None
    return agent_data.by_name(pd.read_parquet(path, columns=columns))


@_cache_data(show_spinner=False)
def leading_edge_density(cluster: str, gene_set: str,
                         bin_um: int = 50) -> Optional[pd.DataFrame]:
    """The built set density (hx, hy, count, density) for one unit's program at one
    bin size; None when the build wrote none (no frames, or not this bin size)."""
    df = _aggregate(f"set_density_{int(bin_um)}um.parquet")
    if df is None:
        return None
    got = df[(df["cluster"] == cluster) & (df["gene_set"] == gene_set)]
    return got[["hx", "hy", "count", "density"]].reset_index(drop=True) if len(got) else None


@_cache_data(show_spinner=False)
def leading_edge_expr(cluster: str, gene_set: str) -> Optional[pd.DataFrame]:
    """The built per-cell (cell_id, value) for one unit's program; None when the
    build wrote none."""
    from panoscope.pipeline.stages import aggregates

    col = aggregates.set_column(cluster, gene_set)
    df = _aggregate("set_expr.parquet", ["cell_id", col])
    return None if df is None else df.rename(columns={col: "value"})


@_cache_data(show_spinner=False)
def dotplot_stats(genes: tuple[str, ...]) -> Optional[pd.DataFrame]:
    """The built (gene, cluster, mean, pct) rows for ``genes``, in the order given;
    a gene with no exported expression has no rows. None when the build wrote none."""
    df = _aggregate("dotplot.parquet")
    if df is None:
        return None
    got = df[df["gene"].isin(genes)]
    order = {g: i for i, g in enumerate(genes)}
    return got.sort_values("gene", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Grounded per-gene biology notes, each live-cited. Read only; never generated here.
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def gene_notes() -> dict:
    """This study's grounded gene notes as ``{cluster: {gene: note}}`` (``{}`` if none).

    No fallback: another study's notes would cite its biology against these clusters.
    """
    from panoscope.pipeline import store

    return store.load_gene_notes()


def gene_note(cluster: str, gene: str) -> Optional[dict]:
    """The precomputed grounded note for ``(cluster, gene)``, or None if absent."""
    return gene_notes().get(cluster, {}).get(gene)


# --------------------------------------------------------------------------- #
# Verdicts — computed ONCE, cached. Viewing controls never touch these.
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def verdict_for(cluster: str) -> ClusterVerdict:
    """Verdict for one cluster: the persisted pipeline verdict, else built live
    through ``pipeline.v1_verdicts`` (the same engine)."""
    from panoscope.pipeline import store, v1_verdicts

    persisted = store.load_verdict(cluster)
    return persisted if persisted is not None else v1_verdicts.verdict_for(cluster)


@_cache_data(show_spinner=False)
def all_verdicts() -> list[ClusterVerdict]:
    """Verdicts for every cluster, computed once and cached; none for a study with no
    marker result (enrichment- or DE-only), which has no label space to call."""
    if not cfg._active_markers_csv().exists():
        return []
    return [verdict_for(c) for c in cfg.CLUSTER_ORDER]


def _excluded_clusters() -> set:
    """Clusters excluded with a call, or by an older `exclude` note. Applied at composition only; the
    verdict on disk is never mutated. Study-gated: cluster ids repeat across studies."""
    from panoscope.agent import memory
    from panoscope.pipeline.decisions import excluded

    out = set(excluded(decisions()))
    try:
        return out | {
            n.scope_ref.cluster
            for n in memory.notes_in_study()
            if getattr(n, "type", "") == "exclude" and n.scope == "cluster" and n.scope_ref.cluster
        }
    except Exception:  # noqa: BLE001 - a malformed note must never break the export
        return out


def _biologist_assessment(cluster: str, label: str):
    """``decisions.assessments`` on ``label`` (a core Verdict), or None with no build."""
    from panoscope.pipeline import decisions as D
    from panoscope.reference import view as ref_view
    from panoscope.ui import evidence_table as et

    built = et.unit_build(cluster)
    if built is None:
        return None
    return D.assessments(built, label, ref_view.for_study(cfg.current_study())).biologist


def composed_verdicts() -> list[ClusterVerdict]:
    """``all_verdicts()`` with exclude notes, cell-type overrides (with the band and
    verify of the biologist's label) applied. A sign-off never clears ``verify``: that
    comes only from the rubric. Returns new objects (the cached verdicts are never mutated); not cached."""
    excluded = _excluded_clusters()
    overrides = compose.own_calls()
    if not excluded and not overrides:
        return all_verdicts()
    import dataclasses

    from panoscope.core.compat import SCORE_MAP
    from panoscope.data.study import NOT_YET_CALLED

    out: list[ClusterVerdict] = []
    for v in all_verdicts():
        ov = overrides.get(v.cluster)
        changes: dict = {}
        if ov is not None:
            old, v = v.notes if v.cell_type != NOT_YET_CALLED else "", compose.compose_verdict(v, ov)
            changes["notes"] = f"Supplied call, replaced: {old}" if old else ""
            # The biologist's label carries its own band: the same rubric on that label.
            if (b := _biologist_assessment(v.cluster, v.cell_type)) is not None:
                changes.update(confidence=b.band, confidence_score=SCORE_MAP.get(b.band),
                               verify=b.verify)
        if v.cluster in excluded:
            changes["exclude"] = True
        out.append(dataclasses.replace(v, **changes) if changes else v)
    return out


def effective_call(cluster: str) -> Optional[str]:
    """The biologist's call (:func:`decision`); None while OPEN or DEFERRED. It unlocks
    the downstream workflows for this cluster."""
    from panoscope.pipeline import decisions

    return decisions.call({cluster: decision(cluster)}, cluster)


def display_cell_type(cluster: str) -> str:
    """The cell type to SHOW for a cluster: the biologist's call if there is one, else
    the computed call. Reflects a call across the marker rail + Pathways tabs."""
    from panoscope.data.study import NOT_YET_CALLED

    return effective_call(cluster) or (verdict_for(cluster).cell_type if all_verdicts() else NOT_YET_CALLED)


def display_verdict_for(cluster: str) -> ClusterVerdict:
    """``verdict_for`` with the confirmed override applied (cell type + lineage/category)
    for the marker header. Not cached (notes are runtime); the numbers are never mutated."""
    return compose.composed_verdict_for(cluster)


def anchored_notes(cluster: str) -> dict:
    """In-scope notes indexed by their anchor, for rendering next to the driver row:
    ``{"gene": {GENE: [note,...]}, "gene_set": {HALLMARK_X: [note,...]}}``. A note on markers or
    on a gene set stands beside every gene and every set that it names. One from another study says so, and what is
    different here.
    Routes through ``apply_notes`` (the fail-closed scope gate), so a c2 note never
    shows on c3."""
    import dataclasses

    from panoscope.agent import memory
    from panoscope.knowledge import applies

    genes: dict = {}
    sets: dict = {}
    try:
        notes, here = memory.apply_notes(cluster), applies.Here(cfg.current_study())
        twice = applies.repeated(notes)
        for n in notes:
            if n.id not in twice and getattr(n, "type", "") in ("marker_reinterpretation", "marker_convention", "program_reinterpretation"):
                if where := here.noted_elsewhere(n):
                    n = dataclasses.replace(n, claim=f"{n.claim} · {where}")
                for g in getattr(n, "subject_markers", ()):
                    genes.setdefault(g, []).append(n)
                for gs in getattr(n, "subject_gene_sets", ()):
                    sets.setdefault(gs, []).append(n)
    except Exception:  # noqa: BLE001 - a bad note never breaks a table
        pass
    return {"gene": genes, "gene_set": sets}


def reported_verdicts() -> list[ClusterVerdict]:
    """``composed_verdicts()`` as a report gives them: a call nobody has asked to see is not in it. Whether the fixed rules ask
    for a re-check stays: the app shows it before the call, and it names nothing."""
    import dataclasses

    from panoscope.data.study import NOT_YET_CALLED

    unseen, none = hidden(), dict.fromkeys(("category", "lineage", "confidence", "notes"), "")
    return [dataclasses.replace(v, cell_type=NOT_YET_CALLED, cell_type_short=NOT_YET_CALLED, confidence_score=None,
                                offpanel_notes=(), **none,
                                opening=dataclasses.replace(v.opening, driving_markers=()))
            if v.cluster in unseen else v for v in composed_verdicts()]


def verdict_csv() -> str:
    """The calls as a table: the locked columns (``core/export``), then who decided each one, and why."""
    import csv
    import io

    from panoscope.cases.store import Case
    from panoscope.core.export import to_csv
    from panoscope.core.record import SPEC_VERSION
    from panoscope.types.outputs import TaskKind

    head, *rows = csv.reader(io.StringIO(to_csv(TaskKind.ASSIGNMENT, reported_verdicts()).value))
    done, signed = decisions(), {(c.subject, c.entries[-1].at): c.id for c in Case.all(cfg.current_study().id) if c.signed}
    out = io.StringIO()
    write = csv.writer(out).writerow
    write([*head, "decided_by", "decided_at", "decision", "reason_codes", "decision_id", "spec_version"])
    for unit, *row in rows:
        d = done.get(unit, {})
        write([unit, *row, d.get("by", ""), d.get("at", ""), d.get("state", "OPEN").lower(), ";".join(d.get("reason_codes", ())),
               signed.get((unit, d.get("at")), ""), SPEC_VERSION])
    return out.getvalue()


def cells_csv() -> str:
    """One row a cell: its cluster, the call a person made for that cluster, and whether they excluded it, for squidpy or
    napari. A cluster that was put off has no call. With several samples, each cell comes with its own."""
    from panoscope.pipeline.decisions import call

    cells, done, out = cells_df(), decisions(), _excluded_clusters()
    keep = ["cell_id", *(["sample"] if "sample" in cells and cells["sample"].nunique() > 1 else []), "cluster"]
    return cells[keep].assign(call=cells["cluster"].map(lambda u: call(done, u) or ""),
                              exclude=cells["cluster"].map(lambda u: str(u in out).upper())).to_csv(index=False)


@_cache_data(show_spinner=False)
def celltype_notes() -> dict:
    """Per-cluster cell-type notes ``{cluster: {cell_type, summary, pmid, citation,
    verify}}`` (``{}`` if the notes stage has not run). Read one through
    :func:`celltype_note_for`."""
    from panoscope.pipeline import store

    return store.load_celltype_notes()


def celltype_note_for(verdict: Any) -> dict:
    """This verdict's cell-type note, or ``{}`` when the note describes another call.

    Matched against the verdict being rendered; the guard is
    ``report._celltype_note_for``.
    """
    from panoscope.ui import report

    return report._celltype_note_for(celltype_notes(), verdict)


def holistic(unseen: frozenset[str] = frozenset()):
    """The cross-cluster holistic review with confirmed call overrides applied, the supplied calls of
    ``unseen`` left out, and the clusters somebody put off named.

    Not cached (decisions arrive at runtime); with none of these it returns the
    cached computed review.
    """
    import dataclasses

    from panoscope.pipeline import decisions as D

    overrides, put_off = compose.own_calls(), [c for c, d in decisions().items() if d["state"] == D.DEFERRED]
    if not overrides and not unseen and not put_off:
        return _holistic_computed()
    from panoscope.agent import holistic as agent_holistic
    from panoscope.data.study import NOT_YET_CALLED

    # Calls only: ``exclude`` is not applied, so cell counts and denominators hold.
    metas = {c: {"cell_type": v.cell_type, "category": v.category}
             for c in overrides for v in [compose.composed_verdict_for(c)]
             } | {c: {"cell_type": NOT_YET_CALLED, "category": NOT_YET_CALLED} for c in unseen}
    got = agent_holistic.holistic_review(metas)
    return dataclasses.replace(got, coherence_notes=(
        *got.coherence_notes, *([f"Left undecided (deferred): {', '.join(put_off)}."] if put_off else [])))


@_cache_data(show_spinner=False)
def _holistic_computed():
    """The cross-cluster holistic review as computed: persisted first, else live."""
    from panoscope.agent import holistic as agent_holistic

    from panoscope.pipeline import store

    persisted = store.load_holistic()
    return persisted if persisted is not None else agent_holistic.holistic_review()


# --------------------------------------------------------------------------- #
# Gene-set enrichment — tree-first readers. No result means no Pathways slice.
# --------------------------------------------------------------------------- #
@_cache_data(show_spinner=False)
def enrichment_for(cluster: str):
    """Enrichment verdict for one cluster (persisted tree first, else live)."""
    from panoscope.agent import enrichment as agent_enrichment

    return agent_enrichment.load_or_compute(cluster)


@_cache_data(show_spinner=False)
def all_enrichments() -> list:
    """Enrichment verdicts for all nine clusters (cached)."""
    return [enrichment_for(c) for c in cfg.CLUSTER_ORDER]


@_cache_data(show_spinner=False)
def pathway_themes():
    """Cross-cluster pathway themes (persisted tree first, else live)."""
    from panoscope.agent import enrichment_themes

    from panoscope.pipeline import store

    persisted = store.load_pathway_themes()
    return persisted if persisted is not None else enrichment_themes.pathway_themes()


@_cache_data(show_spinner=False)
def enrichment_available() -> bool:
    """True iff this dataset has an enrichment slice (a result to interpret)."""
    try:
        return bool(all_enrichments())
    except Exception:  # noqa: BLE001 - no result -> no Pathways tab
        return False


def pathway_notes(cluster: str) -> dict[str, dict]:
    """``{gene set: note}`` for one cluster: the stored, live-cited biology notes, each as its row may show it (``checked``).
    One that was written for another cell type than the call shown now is left out."""
    from panoscope.pipeline import store
    from panoscope.pipeline.stages.notes import checked

    call, book = display_cell_type(cluster), session().book
    rows = {p.gene_set: p for p in enrichment_for(cluster).all_tested}
    return {g: checked(n, rows[g], book.against_call(call, rows[g])[0]) for g, n in (store.load_pathway_notes().get(cluster) or {}).items()
            if g in rows and str(n.get("cell_type") or call).casefold() == call.casefold()}


# --------------------------------------------------------------------------- #
# Notes — NOT cached (mutate on save). Always a fresh read.
# --------------------------------------------------------------------------- #
def read_notes() -> list[Note]:
    """This study's notes (plus lab-scoped ones), fresh from disk, never cached.

    Study-gated here so every caller gets the gate. Unscoped notes are surfaced by
    :func:`withheld_notes`."""
    from panoscope.agent import memory

    return memory.notes_in_study()


def withheld_notes() -> list[Note]:
    """Stored notes this study must NOT apply because they name no study (fail-closed).

    Returned so the UI can say so; each is a real Note, so it still clicks back."""
    from panoscope.agent import memory

    return [n for n in memory.read_notes() if not n.scope_ref.dataset and n.scope != "lab"]


# --------------------------------------------------------------------------- #
# The study open for work: conversation, cases and background runs
# --------------------------------------------------------------------------- #
@_cache_resource(show_spinner="Opening the study…", max_entries=8)
def _session(study_id: str, root: str, built: tuple[int, ...], context: str) -> Any:
    from panoscope.cases.session import Session
    from panoscope.data.study import Study

    return Session(Study(id=study_id, data_root=Path(root)))


def session() -> Any:
    """One per study and build, shared by every page, so a rebuilt study gets a new one. The build is the one that this page
    found when it began: a new one that is ready half-way through would get a session made of what was read before."""
    from panoscope.cases.store import cases_dir

    study = cfg.current_study()
    if not study.exists:
        raise FileNotFoundError("it has no manifest.json, so nothing says what was measured or how")
    return _session(study.id, str(study.data_root), seen(study) or study.stamp, str(cases_dir(study.id)))


def hidden() -> frozenset[str]:
    """Clusters whose supplied call nobody has asked to see."""
    from panoscope.cases.view import hidden_now

    return hidden_now(cfg.current_study())


# --------------------------------------------------------------------------- #
# The biologist's decisions, never a computed value. Not cached.
# --------------------------------------------------------------------------- #
def decision(cluster: str) -> dict:
    """One cluster's decision (``pipeline.decisions.current``); ``{}`` reads OPEN."""
    return decisions().get(cluster, {})


def decisions() -> dict:
    """Every decided cluster's record; a cluster left out reads OPEN."""
    from panoscope.pipeline import decisions as D

    return {c: d for c, d in D.current().items() if c in cfg.CLUSTER_ORDER}


def summary_edits(dataset_id: str) -> tuple[dict, dict]:
    """The biologist's saved Summary-page edits ``{region: text}`` ({} if none), and the draft each was typed over."""
    from panoscope.pipeline import store

    return store.load_summary_edits(dataset_id)


def save_summary_edits(edits: dict, over: dict, dataset_id: str, saved_at: str = "") -> None:
    """Persist the Summary-page edits. The UI's one route to that file."""
    from panoscope.pipeline import store

    store.save_summary_edits(edits, over, dataset_id, saved_at=saved_at)
