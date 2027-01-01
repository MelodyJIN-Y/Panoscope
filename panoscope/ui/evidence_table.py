"""Marker genes — the ASSIGNMENT surface, rendered from its declaration.

``workflows/marker.py``'s ``UISpec`` declares the header, columns, absence blocks
and sort; ``ui/surface.py`` draws them. This module only adapts the v2 record's
evidence into ``SurfaceRow``\\s, each carrying its measurement state, so a
never-measured marker is a row, never a blank. The band, ``verify`` and the call
are read off ``display_verdict_for``. Selecting a gene is a viewing control. Nothing
here computes a statistic or generates biology text.
"""

from __future__ import annotations

import dataclasses
import html
from typing import Any, Container, NamedTuple, Sequence

from panoscope.agent import config as cfg
from panoscope.agents.evidence import no_list
from panoscope.cases import view
from panoscope.data.study import NOT_YET_CALLED
from panoscope.knowledge.conflicts import measured_otherwise
from panoscope.methods.jazzpanda import BAND_EDGES
from panoscope.pipeline.records import LOWERED
from panoscope.types.measured import MeasuredState
from panoscope.types.subject import Entity, EntityKind, gene, subject
from panoscope.types.trace import Decision
from panoscope.workflows import marker as marker_workflow

from panoscope.ui import conversation
from panoscope.ui import data_access as da
from panoscope.ui import format as fmt
from panoscope.ui import state
from panoscope.ui import surface

# The one home for the English of a registered evidence flag, keyed on flag ids.
FLAG_COPY: dict[str, str] = {
    "specificity:localises_elsewhere": "localizes better with another cluster",
    "specificity:not_unique": "spatial pattern not unique",
    "specificity:low": "low spatial specificity",
    "samples:differ": "reads differently between the samples",
}

#: The steps that set a band, in the words of the page: ``{why}`` is the record's own reason, and each ends in what it led to.
BAND_STEP: dict[str, str] = {
    "band:no_canonical_driver": "No reference marker of this cell type is a marker here",
    "band:driver_nosig": "Its leading reference marker was measured and is not a marker here",
    "band:from_coef": "Set by its strongest reference marker, {why}",
    "band:promote_pearson_high": "One step up, because that marker follows the cluster closely on the tissue, {why}",
    "band:demote_pearson_low": "One step down, because that marker follows the cluster only loosely on the tissue",
    "band:demote_localises_elsewhere": "One step down, because that marker follows another cluster more closely",
    "band:demote_not_unique": "One step down, because that marker's pattern on the tissue is not unique",
    "band:fragile_cap": "Kept at Medium-High or below, because the cluster has so few markers",
    "band:fragile_floor": "Kept at Medium or above, because one of its few markers is a reference marker",
    "band:demote_canonical_coverage": "One step down, because too few reference markers of this cell type can be used here",
    "band:demote_replicate_coverage": "One step down, because too few of its markers could be compared between the samples",
    "verify:canonical_absent": "To be re-checked, because most of its reference markers that were measured are not markers here",
    "verify:samples_differ": "To be re-checked, because the samples do not agree on {why}",
}

#: How to read each of the four states (hatch hover). Never collapse to two.
_READS: dict[MeasuredState, str] = {
    MeasuredState.OBSERVED: "reported with a statistic",
    MeasuredState.TESTED_ABSENT:
        "measured, and not a marker of this cluster, which is evidence. It does not say that these cells lack the gene",
    MeasuredState.UNDERPOWERED:
        "in frame but below its floor, so its absence argues nothing",
    MeasuredState.NEVER_MEASURED:
        "absent from the capability frame, so its absence argues nothing",
}

#: Stands in the place of a note that names a call nobody has asked to see.
WAITS = "held back"

#: The bars a band had to clear, read off the declared ref, not restated.
_GATES: tuple[str, ...] = tuple(
    f"{band}: glm_coef >= {edge:g}" for band, edge in BAND_EDGES
)


# --------------------------------------------------------------------------- #
# The record's own evidence, via the same composition root ``panoscope build`` uses.
# --------------------------------------------------------------------------- #
def unit_build(cluster: str) -> Any | None:
    """This unit's ``UnitBuild``, or ``None`` (rendered as a message) if the study
    cannot produce one."""
    from panoscope.pipeline import records

    try:
        return records.kept(cfg.current_study()).get(cluster)
    # SystemExit too: the build refuses a study with no marker output that way (a CLI
    # idiom), and uncaught in a page it kills the script thread (enrichment/DE-only).
    except (Exception, SystemExit):  # noqa: BLE001 - a missing input is a message, not a crash
        return None


# --------------------------------------------------------------------------- #
# The adapter: items -> SurfaceRows. Statistic and state are read, never decided.
# --------------------------------------------------------------------------- #
def _reason(item: Any) -> str:
    """Why this row is in this state, naming the frame (the hatch hover)."""
    m = item.measured
    extra = [b for b in m.because if m.frame not in b]
    given = m.state is not MeasuredState.NEVER_MEASURED or not m.frame.startswith("detect:")
    return ((f"{m.state.value} in frame {m.frame}: {_READS[m.state]}" if given else
             f"measured, but jazzPanda gave it to no cluster (frame {m.frame}), so its absence argues nothing")
            + (f" ({'; '.join(extra)})" if extra else ""))


def _pair(item: Any) -> tuple[float, ...] | None:
    """The SPECIFICITY_PAIR cell: pearson here / the best correlation elsewhere.
    ``None`` on any row with no statistic."""
    if item.statistic is None:
        return None
    corr = dict(item.corroborating)
    vals = tuple(corr[k] for k in ("pearson", "max_gc_corr") if k in corr)
    return vals or None


def _chips(item: Any, canonical: frozenset[str]) -> tuple[str, ...]:
    """The NOTE_CHIP cell: canonical membership, then every registered flag as prose.
    ``canonical`` is reference data: it selects, never supplies a value."""
    gene = item.subject.display()
    canon = ("canonical",) if gene.upper() in canonical else ()
    return canon + tuple(FLAG_COPY.get(f, f) for f in item.flags)


def _calls(book: Any) -> dict[str, str]:
    """The cell type a reader sees for each cluster. One that nobody has asked to see is not among them."""
    return {u: da.display_cell_type(u) for u in book.units if u not in book.hidden}


def _cite_value(cluster: str, gene: str, anchored: dict, book: Any = None) -> tuple[str, str, str] | str:
    """The CITATION cell: ``(prose, url, what the paper says)`` from the pipeline's live-cited
    note, plus any note anchored to this gene with its literature tension. No note, no sentence.
    One that names a call ``book`` hides is held back: it is read beside the cluster's name.
    """
    def shown(text: str) -> str:
        return WAITS if book and view.names_hidden(f"{cluster}: {text}", book, None) else text

    note = da.gene_note(cluster, gene) or {}
    summary = str(note.get("summary") or "").strip()
    bits: list[str] = []
    if summary:
        bits.append(shown(summary + ("" if note.get("pmid") or "card" in note else "  (no paper)")))
        note = {} if bits == [WAITS] else note
    for n in (anchored.get(gene) or [])[:2]:
        t = n.tension
        tension = (f" · {len(t.dissent)} lit. dissent" if t.dissent
                   else f" · {len(t.agree)} lit. agree" if t.agree else "")
        against = f" · {found}" if book and (found := measured_otherwise(n.claim, book, _calls(book))) else ""
        bits.append(shown(f"⚑ note: {n.claim} [note:{n.id[:6]}]{tension}{against}"))
    text = "  ".join(bits)
    return (text, *surface.paper(note)) if text else ""


def _row(cluster: str, item: Any, canonical: frozenset[str],
         anchored: dict, book: Any) -> surface.SurfaceRow:
    """One ``EvidenceItem`` as a resolved row; numbers are ``None`` wherever the state
    forbids one (``cell_html`` refuses them)."""
    gene = item.subject.display()
    marks = ", ".join(book.marks(gene)) if item.measured.state is MeasuredState.TESTED_ABSENT else ""      # clusters, never what they are called
    left = gene.upper() in book.left_out
    return surface.SurfaceRow(
        key=item.subject.key,          # the click-back anchor reconciliation joins on
        state=item.measured.state,
        frame="" if left else item.measured.frame,     # which frame refused it; the block selects on this
        reason=book.gene(gene, cluster).text if left else _reason(item),
        beside=surface.LEFT_OUT if left else
        f"marks {marks}" + (", though more of it is here" if book.held_here(gene, cluster) else "") if marks else "",
        opens=conversation.fact_html(f"{gene}@{cluster}", book),
        front=gene.upper() in canonical,
        values={
            "gene": gene,
            "statistic": item.statistic,
            "pearson": _pair(item),
            "flags": _chips(item, canonical),
            "citation": _cite_value(cluster, gene, anchored, book),
        },
    )


# --------------------------------------------------------------------------- #
# The declared header's fields
# --------------------------------------------------------------------------- #
def _unit_scope(cluster: str) -> str:
    """``CLUSTER 3 · 4,812 cells`` — provenance, read, never computed."""
    label = f"CLUSTER {fmt.short_cluster_id(cluster)}"
    try:
        return f"{label} · {len(da.cluster_cells_df(cluster)):,} cells"
    except Exception:  # noqa: BLE001 - an unknown cell count still has an id line
        return label


def _runner_up(cluster: str) -> dict[str, str]:
    """The rejected alternative and what separates it, from ``agent.discriminate``, or why there is none."""
    try:
        from panoscope.agent import discriminate

        d = discriminate.discriminate(cluster)
        # Withheld when an override replaced the call the discrimination was for, or nobody has made one.
        shown = da.display_cell_type(cluster)
        if shown == NOT_YET_CALLED or (shown and d.call_A and shown != d.call_A):
            return {}
        if d.alt_B is None:
            return {"no_runner_up": f"No other cell type competes in {cluster}'s measured markers."}
        return {"runner_up": f"{d.alt_B.replace('_', ' ')} —{discriminate.settle_line(d)}"}
    except Exception:  # noqa: BLE001 - a line that says so is better than a broken page, or than silence
        return {"no_runner_up": "Whether another cell type competes could not be worked out."}


def band_steps(cluster: str, label: str, decisions: Sequence[Decision]) -> tuple[str, ...]:
    """What set the band of a call, a sentence for each recorded step, then what each reference marker of that type did."""
    book = da.session().book
    if not book.listed(label):                            # the rules had no list to go by, so no marker of it is missing
        return tuple(f"{no_list(label)}: {d.outcome}." for d in decisions if d.rule == "band:no_canonical_driver")
    said = [BAND_STEP[d.rule].format(why=", ".join(d.because).replace("=", " ")) + ("" if d.rule.startswith("verify:") else f": {d.outcome}") + "."
            for d in decisions if d.rule in BAND_STEP]
    return (*said, book.markers_of(label, cluster).text)


def _header_values(cluster: str) -> dict:
    """The fields the declared ``LabelBandHeader`` names, off ``display_verdict_for``.
    ``verify`` is the rubric's, read and never recomputed."""
    v, built = da.display_verdict_for(cluster), unit_build(cluster)
    return {
        "unit_scope": _unit_scope(cluster),
        "label": v.cell_type,
        # No label, nothing to assess: an uncalled unit shows no band.
        "confidence": "" if v.cell_type == NOT_YET_CALLED else v.confidence,
        "verify": v.verify,
        "band_steps": band_steps(cluster, built.label.cell_type, built.record.decisions) if built else (),
        "key_markers": v.key_markers,
        # Without a list of its markers, nothing shows that these are why it has that name. The report says the same.
        "led_by": "Its strongest markers:" if built and not da.session().book.listed(built.label.cell_type) else "",
        "runner_up": "", **_runner_up(cluster),
        "gates": _GATES,
    }


def spec_for(built: Any) -> Any:
    """The declared surface; with no canonical list (no label, or none curated) the
    off-panel block must not claim every canonical marker is on panel. Nor may it say anything
    while the call is hidden, since the list is the call's own."""
    spec = marker_workflow.WORKFLOW.uispec()
    label = built.label.cell_type
    if built.record.unit in da.hidden():
        said = "which genes should be here depends on the supplied call, so they are listed once you ask for it"
    elif built.canonical:
        some = {g.upper() for g in built.canonical} & da.session().book.left_out
        return spec if not some else dataclasses.replace(spec, blocks=tuple(
            dataclasses.replace(b, label_template="NEVER MEASURED, OR LEFT OUT OF THIS ANALYSIS - {count}")
            if b.key == "never_measured" else b for b in spec.blocks))
    else:
        why = "no label yet" if label in ("", NOT_YET_CALLED) else f"{label} is not in reference data for this tissue"
        said = f"no canonical marker list for this unit ({why}), so none to look for off panel"
    return dataclasses.replace(spec, blocks=tuple(
        dataclasses.replace(b, label_template="NEVER MEASURED - off panel", empty_text=said)
        if b.key == "never_measured" else b for b in spec.blocks))


def rows_for(cluster: str, built: Any) -> list[surface.SurfaceRow]:
    """Every item in this unit's record, adapted; the declared blocks decide placement.

    While the call is hidden, so is what is worked out from it: which genes are canonical, and
    the canonical genes that are not on the panel. Four genes marked canonical name the call."""
    anchored = da.anchored_notes(cluster).get("gene", {})
    book = da.session().desk("case_lead").book            # only what may be shown now
    hidden = cluster in da.hidden()
    if anchored and not hidden:                           # while it is hidden, a note that names it is held back
        da.session().notes_shown(n.id for notes in anchored.values() for n in notes[:2])
    return [_row(cluster, i, frozenset() if hidden else built.canonical, anchored, book)
            for i in built.evidence.items if not (hidden and i.subject.display().upper() not in book.panel)]


def found(rows: Sequence[surface.SurfaceRow], cluster: str, asked: str) -> list[surface.SurfaceRow]:
    """The rows a typed name leads to, by any name the gene goes by. A gene the table has no row for gets one, which says
    why there is nothing: that it was never measured is the answer somebody who looks for it needs."""
    book, typed = da.session().desk("case_lead").book, asked.strip().upper()
    sym = book.symbol(typed)
    hits = [r for r in rows if typed in r.values["gene"].upper() or r.values["gene"].upper() == sym.upper()]
    if sym and not any(r.values["gene"].upper() == sym.upper() for r in hits):
        f = book.gene(sym, cluster)
        left_out = sym in book.left_out                 # measured by the instrument, so "not on the panel" would be wrong
        hits.insert(0, surface.SurfaceRow(
            key=subject("gene", g=gene(sym)).key, state=MeasuredState(f.state), frame="" if left_out else f.source, reason=f.text,
            beside=surface.LEFT_OUT if left_out else "", values={"gene": sym}, opens=conversation.fact_html(f.id, book)))
    return hits


def waiting_html(rows: Sequence[surface.SurfaceRow], cluster: str) -> str:
    """What is held back, for the line above the table. Nothing when nothing is."""
    n = sum(r.values["citation"][0].count(WAITS) for r in rows if r.values["citation"])
    held = [f"{n} note{'' if n == 1 else 's'} naming it"] * bool(n) + ["which markers it leads you to expect"] * (cluster in da.hidden())
    return f'<div class="conv-hint">Held back until you ask for the supplied call: {" and ".join(held)}.</div>' if held else ""


# --------------------------------------------------------------------------- #
# The replicate read (ARCHITECTURE §9.10), under the evidence it is about.
#
# A divergence is a flag about the evidence, never a value. "Could not be compared"
# and "disagree" keep separate glyphs and sentences. Every line is read off the
# record's decisions and ``undecidable`` sentences, the same fields the CLI prints.
# --------------------------------------------------------------------------- #
class ConcLine(NamedTuple):
    """One line of the replicate read, resolved.

    ``claim`` is the click-back anchor and must resolve to something on the page:
    the subject's own row, else the unit. :func:`concordance_html` raises otherwise.
    """

    cls: str
    glyph: str
    text: str
    claim: str
    why: str = ""


#: ``concordance:*`` rule id -> (css class, glyph, English after the subject name).
#: ``concordance:consistent`` is absent: it is summarised, never listed per subject.
#: No glyph here may come from ``surface._GLYPH`` (the measurement lattice): a
#: not-comparable line carries no measurement status, and the record does not say
#: which of its three causes applies, so the visible sentence names all three.
_CONC_COPY: dict[str, tuple[str, str, str]] = {
    "concordance:divergent": (
        "diverg", "&#9888;", "read differently across the samples",
    ),
    "concordance:not_comparable": (
        "blocked", "&#63;", "could not be compared across the samples — a sample "
        "never measured it, was underpowered for it, or reported no row at all, "
        "and the record does not say which",
    ),
}


def _unit_key(cluster: str) -> str:
    """This unit's own ``Subject.key`` -- the anchor for a line about the whole unit."""
    return subject("unit", u=Entity(EntityKind.UNIT, cluster)).key


def _subject_name(key: str) -> str:
    """A display name for a subject no row on this page carries: the entity ids
    inside its ``Subject.key``, never the join string itself."""
    ids = [part.split("=", 1)[-1].split(":", 1)[-1]
           for part in key.split("|")[1:]]
    return ", ".join(i for i in ids if i) or key


def concordance_lines(cluster: str, built: Any) -> list[ConcLine]:
    """This unit's replicate read, as lines. Pure: no Streamlit, nothing derived.

    Divergence first, then blocked, then the record's ``undecidable`` sentences
    verbatim. Agreement renders nothing (interface-design §4.5): a count beside the
    band would read as corroboration, and replicates are not independent witnesses.
    """
    rec = built.record
    unit_key = _unit_key(cluster)
    # Display names off the record's own evidence; absent keys have no row above.
    display = {i.subject.key: i.subject.display() for i in built.evidence.items}

    subjects: list[ConcLine] = []
    for d in rec.decisions:
        if d.rule in _CONC_COPY:
            cls, glyph, sentence = _CONC_COPY[d.rule]
            # No row on the page: anchor on the unit and say so.
            on_page = d.outcome in display
            subjects.append(ConcLine(
                cls, glyph,
                f"{display.get(d.outcome) or _subject_name(d.outcome)} {sentence}"
                + ("" if on_page else
                   " — no row for it in the evidence above, so this line resolves "
                   "to the unit"),
                d.outcome if on_page else unit_key, "; ".join(d.because),
            ))
    subjects.sort(key=lambda ln: ln.cls != "diverg")   # stable: divergence first

    subjects.extend(ConcLine("undecidable", "&#8226;", u, unit_key)
                    for u in rec.undecidable)
    return subjects


def concordance_html(lines: Sequence[ConcLine],
                     resolvable: Container[str]) -> str:
    """The lines as HTML, or ``""`` when the record carries no replicate read.

    ``resolvable`` is every anchor this page carries; a line anchored elsewhere raises.
    """
    if not lines:
        return ""
    out = ['<div class="pano-sf-block">between the samples</div>']
    for ln in lines:
        claim = surface.anchored(ln.claim, resolvable,
                                 f"replicate-read line ({ln.text!r})")
        title = html.escape(ln.why or ln.text, quote=True)
        out.append(f'<div class="pano-ev-conc c-{ln.cls}" '
                   f'data-claim="{html.escape(claim, quote=True)}" '
                   f'title="{title}">{ln.glyph} '
                   f'{html.escape(ln.text, quote=True)}</div>')
    return "".join(out)


# --------------------------------------------------------------------------- #
# Public render
# --------------------------------------------------------------------------- #
_EVIDENCE_CSS = """
<style>
.pano-ev-empty {
  font-family: var(--mono); font-size: 12px; color: var(--faint); padding: 16px 4px;
}
.pano-ev-conc { font-size: 12px; line-height: 1.5; padding: 4px 0; cursor: help;
  color: var(--faint); }
.pano-ev-conc.c-diverg { color: var(--absent); }
.pano-ev-conc.c-undecidable { color: var(--muted); }
</style>
"""


def render_evidence_table(cluster: str) -> None:
    """Render ``cluster``'s declared ASSIGNMENT surface into the current column."""
    import streamlit as st

    st.markdown(_EVIDENCE_CSS, unsafe_allow_html=True)

    built = unit_build(cluster)
    if built is None:
        st.markdown(
            '<div class="pano-ev-empty">No interpretation record for this unit. '
            "Run <code>panoscope build</code> for this study to produce one.</div>",
            unsafe_allow_html=True,
        )
        return

    spec = spec_for(built)
    rows = rows_for(cluster, built)

    # Evidence first (interface §5.3): the proposal's header is one tap away, in
    # ``ui/review.py``; only the unit's provenance line leads.
    st.markdown(f'<div class="pano-idline">{html.escape(_unit_scope(cluster))}</div>' + waiting_html(rows, cluster),
                unsafe_allow_html=True)
    asked = st.text_input("Find a gene", key="ev_find_gene", placeholder="CD3E, or HER2")
    hits = found(rows, cluster, asked) if asked.strip() else None
    if hits == []:
        st.markdown(f'<div class="conv-hint">No single gene goes by “{html.escape(asked)}”. Try the official symbol, such as ERBB2 for '
                    "HER2.</div>", unsafe_allow_html=True)
    by_key = {r.key: r.values["gene"] for r in (*rows, *(hits or ()))}
    surface.render_surface(
        spec,
        header=None,
        rows=rows,
        found=hits,
        on_select=lambda r: state.toggle_marker(cluster, by_key[r.key]),
        selected=lambda r: state.is_marker_selected(cluster, by_key[r.key]),
    )

    said = concordance_lines(cluster, built)
    if cluster in da.hidden():
        said = [x._replace(text=x.text.removesuffix(LOWERED)) for x in said]
    # Anchors on this page: one per row, plus the unit.
    conc = concordance_html(said, {r.key for r in rows} | {_unit_key(cluster)})
    if conc:
        st.markdown(conc, unsafe_allow_html=True)
