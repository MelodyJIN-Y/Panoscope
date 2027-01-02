"""Pathways page — gene-set enrichment interpretation (second workflow).

The center stage is ``ui/surface.py`` rendering ``workflows/enrichment.py``'s
``UISpec``: a ``CensusHeader`` with no band slot (CHARACTERISATION has no label
space), and every tested set as a row under the state that produced it, so an
untestable program is visible rather than missing. This module only adapts
``PathwayEvidence`` into ``SurfaceRow``\\s. Selecting pathways is a viewing control;
nothing here computes a value or generates biology text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from textwrap import wrap
from typing import Any

import streamlit as st

from panoscope.agent import config as cfg
from panoscope.agent.types import ClusterEnrichment, PathwayEvidence
from panoscope.agents.evidence import NO_SETS, pretty_set, to_no_cluster
from panoscope.types.measured import MeasuredState
from panoscope.types.subject import gene_set, subject
from panoscope.workflows import enrichment as enrichment_workflow

from panoscope.ui import case_panel
from panoscope.ui import cluster_rail
from panoscope.ui import conditionality as cnd
from panoscope.ui import conversation
from panoscope.ui import data_access as da
from panoscope.ui import enrichment_spatial
from panoscope.ui import format as fmt
from panoscope.ui import results_page
from panoscope.ui import state
from panoscope.ui import surface
from panoscope.ui.theme import TOKENS


# --------------------------------------------------------------------------- #
# Styling (reuses theme tokens + the global .cf-* confidence pills)
# --------------------------------------------------------------------------- #
_ENR_CSS = """
.pano-enr-empty { font-family: var(--mono); font-size: 12px; color: var(--faint); padding: 16px 4px;
  border: 1px dashed var(--hair); border-radius: 10px; text-align: center; }
/* a program's whole name, on as many lines as it takes */
div[class*="st-key-sfrow_"] button * { white-space: normal !important; overflow-wrap: anywhere; }
.pano-enr-all { width: 100%; border-collapse: collapse; font-size: 12px; margin: 6px 0; }
.pano-enr-all th, .pano-enr-all td { padding: 4px 6px; border-bottom: 1px solid var(--hair2); text-align: right; font-weight: 400; }
.pano-enr-all th:first-child, .pano-enr-all td:first-child { text-align: left; }
.pano-enr-all b { color: var(--accent); }
"""

# --------------------------------------------------------------------------- #
# The adapter: PathwayEvidence -> SurfaceRows. Values and state are read, never computed.
# --------------------------------------------------------------------------- #
def _reason(p: PathwayEvidence, mstate: MeasuredState) -> str:
    """Why this row is in this state (the hatch hover). The counts are the method's own. Only the floor is stricter, and
    then the sentence names the genes that it leaves out."""
    if mstate is MeasuredState.UNDERPOWERED:
        return (f"{p.genes_scored} of {p.set_size_full} set genes analysed, {len(p.drivers)} of them driving"
                f"{to_no_cluster(p.left_out, ', and ')}: below the capability floor ({cfg.MIN_PANEL_HITS} genes, "
                f"{cfg.MIN_LEADING_EDGE} of them driving), so its absence here argues nothing.")
    if mstate is MeasuredState.TESTED_ABSENT:
        return (f"scored on {p.genes_scored} of {p.set_size_full} set "
                f"genes and not reported for this unit (q at or above "
                f"{cfg.SUGGESTIVE_Q_MAX}); absence IS evidence here.")
    return p.panel_scope_caveat.replace(p.gene_set, pretty_set(p.gene_set))


def _key_of(p: PathwayEvidence) -> str:
    """The click-back anchor: the same ``Subject.key`` reconciliation joins on."""
    return subject("gene_set", set=gene_set(p.gene_set)).key


def _cite_value(note: dict | None, anchored: list | None = None):
    """The CITATION cell: ``(prose, url, what the paper says)`` from the pipeline's live-cited
    note, plus any lab note anchored to this gene set with its literature tension. No note, no
    sentence."""
    note = note or {}
    bits: list[str] = []
    if note.get("summary"):
        bits.append(str(note["summary"]) + ("" if note.get("pmid") else "  (no paper)"))
    for n in (anchored or [])[:2]:
        t = n.tension
        tension = (f" · {len(t.dissent)} lit. dissent" if t.dissent
                   else f" · {len(t.agree)} lit. agree" if t.agree else "")
        bits.append(f"⚑ note: {n.claim} [note:{n.id[:6]}]{tension}")
    text = "  ".join(bits)
    return (text, *surface.paper(note)) if text else ""


def rows_for(ce: ClusterEnrichment) -> list[surface.SurfaceRow]:
    """Every tested program in this unit, adapted; the declared blocks decide placement."""
    anchored, notes = da.anchored_notes(ce.cluster).get("gene_set", {}), da.pathway_notes(ce.cluster)
    book, call = da.session().book, da.display_cell_type(ce.cluster)
    return [_row(ce.cluster, p, anchored, book.against_call(call, p), conversation.fact_html(f"{p.gene_set}@{ce.cluster}", book),
                 notes.get(p.gene_set)) for p in ce.all_tested]


def found(rows: list[surface.SurfaceRow], ce: ClusterEnrichment, asked: str) -> list[surface.SurfaceRow]:
    """The programs a typed name leads to: by their own name, or by a gene that drives them."""
    name, gene = asked.replace("_", " ").casefold().strip(), asked.strip().upper()
    return [r for r, p in zip(rows, ce.all_tested) if name in p.gene_set.replace("_", " ").casefold() or gene in p.drivers]


def _row(cluster: str, p: PathwayEvidence, anchored: dict | None = None, against: tuple[str, str] = ("", ""), opens: str = "",
         note: dict | None = None) -> surface.SurfaceRow:
    """One ``PathwayEvidence`` as a resolved row; numbers are withheld wherever the
    state forbids one (``cell_html`` refuses them)."""
    mstate = p.measured_state  # the four-state split lives on the evidence object
    observed = mstate is MeasuredState.OBSERVED
    return surface.SurfaceRow(
        key=_key_of(p),
        state=mstate,
        reason=_reason(p, mstate),
        opens=opens,
        values={
            "gene_set": pretty_set(p.gene_set),
            "statistic": p.score if observed else None,
            "p_adj_bh": p.q_value if observed else None,
            "coverage": (p.genes_scored, p.set_size_full),
            "leading_edge": p.drivers[:4],
            "against": against[0] if observed else "",
            # The count above says how many are not comparable. Only what can be compared needs a sentence.
            "against_call": against[1] if observed and against[0] != "not comparable" else "",
            "citation": _cite_value(note, (anchored or {}).get(p.gene_set)),
        },
    )


def _unit_scope(cluster: str) -> str:
    """``CLUSTER 3 · 4,812 cells`` — provenance, read, never computed."""
    label = f"CLUSTER {fmt.short_cluster_id(cluster)}"
    try:
        return f"{label} · {len(da.cluster_cells_df(cluster)):,} cells"
    except Exception:  # noqa: BLE001 - an unknown cell count still has an id line
        return label


def _header_values(ce: ClusterEnrichment,
                   rows: list[surface.SurfaceRow]) -> dict:
    """The fields the declared ``CensusHeader`` names: counts, denominators, gates.
    No band. The cell type is imported context from the marker workflow."""
    top = ce.enriched[0] if ce.enriched else None
    values = {
        "unit_scope": _unit_scope(ce.cluster),
        "cell_type": da.display_cell_type(ce.cluster),
        "n_enriched": len(ce.enriched),
        "n_suggestive": len(ce.suggestive),
        "n_not_supported": sum(1 for r in rows
                               if r.state is MeasuredState.TESTED_ABSENT),
        "n_untestable": sum(1 for r in rows
                            if r.state is MeasuredState.UNDERPOWERED),
        "n_scored": len(rows),
        "n_measured": sum(1 for r in rows if r.state is MeasuredState.OBSERVED),
        **{f"n_{k.replace('in ', '').replace(' ', '_')}": sum(1 for r in rows if r.values["against"] == k)
           for k in ("coherent", "in tension", "not comparable")},
        "panel_scope_caveat": (
            top.panel_scope_caveat.replace(top.gene_set, pretty_set(top.gene_set)) if top else
            "Panel-scoped: over-representation among the genes this panel measured, "
            "not genome-wide."
        ),
        "gates": (
            f"enriched: q < {cfg.ENRICH_Q_MAX}",
            f"suggestive: q <= {cfg.SUGGESTIVE_Q_MAX}",
            f"testable: >= {cfg.MIN_PANEL_HITS} set genes given to a cluster",
            f"defensible: >= {cfg.MIN_LEADING_EDGE} driving genes given to a cluster",
        ),
    }
    if top is not None:
        values |= {
            "gene_set": pretty_set(top.gene_set),
            "statistic_name": "z",
            "statistic": f"{top.score:.2f}",
            "panel_hits": top.genes_scored,
            "set_size": top.set_size_full,
            "top_key": _key_of(top),      # the header sentence's click-back anchor
        }
    return values


# --------------------------------------------------------------------------- #
# Center: the declared surface + the pinned programs' spatial stage
# --------------------------------------------------------------------------- #
def _render_center(st, ce: ClusterEnrichment) -> None:
    """Render the declared surface, then the figures the pinned rows select."""
    spec = enrichment_workflow.WORKFLOW.uispec()
    spec = replace(spec, columns=(replace(spec.columns[0], width=3), *spec.columns[1:]))     # room for a program's name
    rows = rows_for(ce)
    by_key = {r.key: p for r, p in zip(rows, ce.all_tested)}
    st.markdown(surface.header_html(spec, _header_values(ce, rows)), unsafe_allow_html=True)
    if not rows:                                                 # and not "every scored set cleared the bar"
        st.markdown(f'<div class="conv-hint">T{NO_SETS[1:]}.</div>{recurring_html()}', unsafe_allow_html=True)
        return
    asked = st.text_input("Find a gene set", key="ev_find_sets", placeholder="hypoxia, or a gene that drives it")
    hits = found(rows, ce, asked) if asked.strip() else None
    if hits == []:
        st.markdown(f'<div class="conv-hint">None of the {len(rows)} gene sets that the result lists for {ce.cluster} goes by '
                    f'“{conversation.clean(asked)}”, and none is driven by a gene of that name. A set that is not listed may still be active.</div>',
                    unsafe_allow_html=True)

    surface.render_surface(
        spec,
        header=None,
        rows=rows,
        found=hits,
        on_select=lambda r: state.toggle_pathway(ce.cluster, by_key[r.key].gene_set),
        selected=lambda r: state.is_pathway_selected(ce.cluster,
                                                     by_key[r.key].gene_set),
    )

    st.markdown('<div class="pano-sf-block">how strong, and on how many genes</div>', unsafe_allow_html=True)
    cnd.render_panel(*plane(ce), config={"displayModeBar": False}, key=f"pano_sets_{ce.cluster}")
    st.markdown(recurring_html(), unsafe_allow_html=True)

    # The selected programs' leading edge on tissue (spatial stage — small-multiples).
    selected = state.active_pathways(ce.cluster)
    chosen = [p for p in ce.all_tested if p.gene_set in selected]
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    enrichment_spatial.render_pathways_spatial(ce.cluster, chosen)


def plane(ce: ClusterEnrichment) -> tuple[Any, cnd.Conditionality]:
    """How strongly each set is enriched, against how many of its genes the panel can see (interface-design §2.6). A set
    that could not be judged has its place in the strip under the floor, by name. One that was tested and is not enriched
    is in the table only."""
    import plotly.graph_objects as go

    grey, floor = dict(color=TOKENS["muted"]), cfg.MIN_PANEL_HITS
    fig = go.Figure(layout=dict(
        height=320, margin=dict(l=48, r=12, t=30, b=44), hovermode="closest", hoverdistance=24, paper_bgcolor=TOKENS["paper"],
        plot_bgcolor=TOKENS["paper"], font=dict(family=TOKENS["sans"].replace('"', ""), size=11, color=TOKENS["muted"]),
        showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        xaxis=dict(title="z: more strongly enriched to the right", gridcolor=TOKENS["hair2"], rangemode="tozero"),
        yaxis=dict(title="genes of the set on the panel", gridcolor=TOKENS["hair2"], rangemode="tozero")))
    fig.update_xaxes(title_font=grey, tickfont=grey).update_yaxes(title_font=grey, tickfont=grey)
    named = [p.gene_set for p in ce.enriched[:2]]                                # the strongest; every other name is under the pointer
    for title, got, look in (("enriched", ce.enriched, dict(color=TOKENS["accent"], line=dict(color=TOKENS["paper"], width=1))),
                             ("suggestive", ce.suggestive, dict(color=TOKENS["paper"], line=dict(color=TOKENS["accent"], width=1.5)))):
        if got:
            fig.add_trace(go.Scatter(
                x=[p.score for p in got], y=[p.genes_scored for p in got], name=title, mode="markers+text", marker=dict(size=9, **look),
                text=[pretty_set(p.gene_set) if p.gene_set in named else "" for p in got],
                textposition="middle left", textfont=dict(color=TOKENS["ink"]),
                hovertext=[f"{pretty_set(p.gene_set)}: z {p.score:.2f}, {p.genes_scored} of {p.set_size_full} genes" for p in got], hoverinfo="text"))
    silent = [p for p in ce.all_tested if p.measured_state not in (MeasuredState.OBSERVED, MeasuredState.TESTED_ABSENT)]
    said = [f"{pretty_set(p.gene_set)} ({p.genes_scored} of {p.set_size_full} genes)" for p in silent]
    fig.add_hrect(y0=0, y1=floor, fillcolor=TOKENS["hair2"], line_width=0, layer="below")
    fig.add_annotation(xref="paper", x=0, xshift=6, y=0, yshift=6, xanchor="left", yanchor="bottom", align="left", showarrow=False,
                       text="<br>".join(wrap(f"No number: {'; '.join(said[:4])}{f'; and {len(said) - 4} more' if len(said) > 4 else ''}"
                                             if said else f"Under {floor} genes a set cannot be tested. None here.", 112)),
                       font=dict(size=10, color=TOKENS["ink"]))
    return fig, cnd.gene_set_plane_cond(cluster=ce.cluster, n_drawn=len(ce.enriched) + len(ce.suggestive), n_sets=len(ce.all_tested))


def recurring_html() -> str:
    """The sets enriched in more than one cluster, with every cluster's own number (interface-design §2.6). Numbers and
    marks, never a ramp of colour: on a ramp a set nobody could test looks like a weak one. Clusters without a call are
    left out, because their gene sets are still closed."""
    got = {c: {p.gene_set: p for p in da.enrichment_for(c).all_tested} for c in cfg.CLUSTER_ORDER if not locked(c)}
    many = {s: n for s, n in Counter(s for sets in got.values() for s, p in sets.items() if p.tier == "enriched").most_common() if n > 1}
    if not many:
        return ""

    def cell(p: PathwayEvidence | None) -> str:
        if p is None:
            return '<td title="not in the result for this cluster">&middot;</td>'
        if p.tier == "untestable":
            glyph, words = surface._GLYPH[p.measured_state]
            return f'<td title="{words}">{glyph}</td>'
        return f"<td>{f'<b>{p.score:.1f}</b>' if p.tier == 'enriched' else f'{p.score:.1f}'}</td>"

    rows = "".join(f"<tr><td>{pretty_set(s)}</td>{''.join(cell(sets.get(s)) for sets in got.values())}</tr>" for s in many)
    closed = [c for c in cfg.CLUSTER_ORDER if c not in got]
    return (f'<details class="pano-sf-more"><summary>{len(many)} gene sets are enriched in more than one cluster</summary>'
            f'<table class="pano-enr-all"><tr><th>z in each cluster</th>{"".join(f"<th>{c}</th>" for c in got)}</tr>{rows}</table>'
            '<div class="conv-hint">Bold: enriched. &#9680;: tested, not enriched. &#9676;: too few genes to judge it. '
            '&middot;: not in the result for that cluster. '
            "A set that is enriched almost everywhere says more about the panel, or about a signal the clusters share, than about one cluster."
            + (f" Left out until they have a call: {', '.join(closed)}." if closed else "") + "</div></details>")


# --------------------------------------------------------------------------- #
# Public: the page
# --------------------------------------------------------------------------- #
def render_pathways_page() -> None:
    """Render the Pathways page in the 3-pane marker-genes shell."""
    st.markdown(f"<style>{_ENR_CSS}</style>", unsafe_allow_html=True)

    own, kinds = da.enrichment_available(), ("gene-set-analysis",)
    if not own and not results_page.held(kinds):
        st.markdown(
            '<div class="pano-enr-empty" style="margin-top:24px">No enrichment result for this '
            "dataset yet. Add a per-cluster gene-set enrichment result to build the Pathways slice.</div>",
            unsafe_allow_html=True,
        )
        return

    cluster = state.get_selected_cluster()
    why = locked(cluster)
    if not own and not why:                               # only methods other than jazzPanda scored the gene sets
        return results_page.render(kinds)
    rail_col, center_col, chat_col = st.columns([216, 664, 474], gap="small")
    with rail_col:
        cluster_rail.render_rail()
    if why:
        with center_col:
            _render_locked(cluster, why)
        with chat_col:                                    # what comes first is the call, so that is what it is about
            conversation.render("marker-analysis", seen=f"The gene sets of {cluster}, closed until {cluster} has a call.")
        return
    with center_col:
        _render_center(st, da.enrichment_for(cluster))
        results_page.render_compared(cluster, "gene-set-analysis")
        case_panel.render(cluster, "gene-set-analysis")
    with chat_col:
        conversation.render("gene-set-analysis")


def locked(cluster: str) -> str:
    """Why a cluster's gene sets are still closed, or nothing.

    Locked until called only where there is a call to make: an enrichment-only
    study has no marker workflow, so its Pathways open (decision §6.2)."""
    from panoscope.pipeline import decisions

    if not da.all_verdicts() or da.effective_call(cluster) is not None:
        return ""
    return (f"Call this cluster first: {cluster} is {decisions.state(da.decisions(), cluster).lower()}. Pathways read "
            "against the biologist's call, so they open once it is accepted or overridden in the annotation review.")


def _render_locked(cluster: str, why: str) -> None:
    """A cluster with no call (OPEN or DEFERRED) says so and links back; never a blank."""
    from panoscope.ui import nav

    st.markdown(f'<div class="pano-enr-empty" style="margin:24px 0 12px">{why}</div>', unsafe_allow_html=True)
    st.button("Review this cluster's markers", key=f"unlock_{cluster}",
              on_click=nav.set_page, args=("markers",))
