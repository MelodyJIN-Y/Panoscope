"""The dedicated interpretation summary — assembled, reviewable, downloadable.

A per-dataset report the biologist reviews on the Summary page and downloads as
.docx and PDF. Assembled entirely from durable, grounded artifacts (verdicts,
cited notes, the settle line, the biologist's notes, the holistic review); no
network and no recomputation at build time. ``build_report`` is pure; Streamlit
and ``ui.data_access`` are imported lazily.
"""
from __future__ import annotations

import re as _re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Optional

from panoscope.agent import config as cfg
from panoscope.agent import discriminate
from panoscope.agent.types import ClusterVerdict, MarkerEvidence, Note
from panoscope.agents.evidence import NO_SETS, no_list, plain, pretty_set
from panoscope.cases.bench import when
from panoscope.data.study import NOT_YET_CALLED
from panoscope.knowledge import applies
from panoscope.types.measured import MeasuredState

# --------------------------------------------------------------------------- #
# Human labels for the closed note vocabularies (relabel only; never change one).
# --------------------------------------------------------------------------- #
_SCOPE_LABEL = {"cluster": "cluster", "dataset": "this dataset", "lab": "all datasets"}
_BASIS_LABEL = {"paper": "a paper", "own_validation": "our own data", "convention": "convention"}
_STATUS_LABEL = {"firm": "firm rule", "tentative": "tentative"}


# --------------------------------------------------------------------------- #
# Report model — plain, serializable, no I/O
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NoteLine:
    claim: str
    scope: str
    basis: str
    status: str
    tension: str  # "" when none
    author: str
    date: str


@dataclass(frozen=True)
class ClusterSection:
    cluster: str
    cell_type: str
    confidence: str
    verify: bool
    driver_line: str  # "ERBB2 (glm_coef 21.44, pearson 0.59), ...", see ``driven``
    biology: str
    biology_pmid: str  # "" when none
    settle: str        # "" unless there is a genuine rival to settle
    notes: tuple[NoteLine, ...]
    enrichment: str = ""             # plain-text enriched-programs block (with PMIDs), "" if none
    enrichment_census: str = ""      # the counts of the Pathways page, in its words, "" if none
    #: The record's own undecidable sentences, verbatim.
    undecidable: tuple[str, ...] = ()
    #: Withdrawn by the biologist: rendered with the withdrawal stated, never dropped.
    excluded: bool = False
    lineage: str = ""                # for the overview table
    key_markers: str = ""            # top gene names (no numbers), for the overview table
    #: Panel-absence rule: ``(gene, message)`` for every canonical marker of this
    #: call the panel never measured. Plain pairs, so renderers see only this.
    off_panel: tuple[tuple[str, str], ...] = ()
    #: Markers of this call that the instrument read, but that were left out of the analysis.
    left_out: tuple[str, ...] = ()
    #: What the biologist is waiting for, when they put this cluster off. "" when they did not.
    put_off: str = ""
    #: False when no marker of the call's own drives it: ``driver_line`` then holds the cluster's strongest markers.
    driven: bool = True
    #: False when this study has no reference marker list for the call, so that the rules cannot judge it.
    listed: bool = True
    #: How many programs are in tension with the call. None is counted against a call that is not given here.
    in_tension: int = 0


@dataclass(frozen=True)
class ReportModel:
    dataset: str
    generated_at: str  # passed in; "" for a deterministic (test) build
    n_clusters: int
    n_flagged: int
    panel_size: int
    sections: tuple[ClusterSection, ...]
    coherence_notes: tuple[str, ...]
    refinements: tuple[str, ...]
    dataset_notes: tuple[NoteLine, ...]  # dataset/lab-scoped notes, shown once
    tissue: str = ""                     # header context (from the manifest)
    platform: str = ""                   # header context (from the manifest)
    method: str = "jazzPanda spatial markers"
    # ARCHITECTURE §14 provenance. Each field states what it is or that it was not
    # consulted; a blank would read as "checked and fine".
    #: ``(frame name, digest)`` for every capability frame the reading stood on.
    frames: tuple[tuple[str, str], ...] = ()
    #: One line per registered reference source, or empty -- rendered as "not
    #: consulted" rather than omitted.
    reference_releases: tuple[str, ...] = ()
    #: Corpus version + staleness, or why there is none.
    corpus_status: str = ""
    #: Generator model + how it was reached. Deterministic builds say so.
    generator: str = ""
    #: ``core.record.SPEC_VERSION`` -- which contract wrote this document.
    spec_version: str = ""

    #: How many panel genes jazzPanda gave to no cluster (detectability frame).
    panel_no_signal: int = 0
    #: One line per cluster: decision state, the biologist's label, the band on the
    #: proposal and on that label, and the override claim.
    decisions: tuple[str, ...] = ()
    #: What the case files hold (``cases.report.Report``).
    cases: Any = None
    #: Which report this is, who froze it and what it was made from; then, on a second line, what changed
    #: since the last one. The first line is at the foot of every page. "" for a draft.
    stamp: str = ""


# --------------------------------------------------------------------------- #
# Assembly (pure)
# --------------------------------------------------------------------------- #
def _tension_text(note: Note) -> str:
    """Literature-tension summary off the stored note, or '' when there is none."""
    from panoscope.agent.memory import cited

    t = note.tension
    if t.agree or t.dissent:
        bits = []
        if t.agree:
            bits.append(f"agrees ({len(t.agree)}): {cited(t.agree)}")
        if t.dissent:
            bits.append(f"dissents ({len(t.dissent)}): {cited(t.dissent)}")
        return "literature tension: " + " · ".join(bits)
    # ``lookup_state`` separates "searched, found nothing" from "never looked up".
    from panoscope.claims.notes import Resolution, lookup_state

    state = lookup_state(t)
    if state is Resolution.NOT_FOUND:
        return "literature thin: searched, no supporting reference found"
    if state is Resolution.NOT_LOOKED_UP:
        return "literature not checked: no lookup completed for this note"
    return ""


def note_scope_label(note: Note, here: Any = None) -> str:
    """The note's scope as one readable span; a lab-scoped note names the study that
    formed it and what is different in this one (``applies.Here``), so its conditions
    travel with it. Shared by the report and the board.
    """
    if note.scope == "cluster" and note.scope_ref.cluster:
        return f"cluster {note.scope_ref.cluster}"
    label = _SCOPE_LABEL.get(note.scope, note.scope)
    if note.scope != "lab":
        return label
    if not note.scope_ref.dataset:
        return f"{label} · formation study not recorded"
    return "; ".join(x for x in (f"{label} · formed on {note.scope_ref.dataset}", here.differs(note) if here else "") if x)


def _note_line(note: Note, here: Any = None) -> NoteLine:
    return NoteLine(
        claim=note.claim,
        scope=note_scope_label(note, here),
        basis=_BASIS_LABEL.get(note.basis, note.basis),
        status=_STATUS_LABEL.get(note.status, note.status),
        tension=_tension_text(note),
        author=note.author or "you",
        date=when(note.created_at) or "n/a",
    )


def _driver_line(v: ClusterVerdict) -> str:
    """The markers that drive the call, or the cluster's strongest ones if none of the call's own is a marker here."""
    drivers: tuple[MarkerEvidence, ...] = v.opening.driving_markers
    return ", ".join(f"{m.gene} (glm_coef {m.glm_coef:.2f}, pearson {m.pearson:.2f})"
                     for m in (drivers or v.evidence)[:4]) or "none"


def _rests_on(s: ClusterSection) -> str:
    """The markers a call rests on, or the plain statement that none of its own is a marker here, or that it has no list."""
    if s.driven:
        return f"Driven by {s.driver_line}."
    none = ("" if s.cell_type == NOT_YET_CALLED else
            "No reference marker of this cell type marks this cluster, so none speaks for the call. " if s.listed else
            f"{no_list(s.cell_type)}. ")
    return f"{none}Its strongest markers: {s.driver_line}."


def _settle_for(cluster: str, verify: bool, cell_type: str = "") -> str:
    """The 'what would settle it' summary, only when there is a genuine rival.

    Withheld (not recomputed) when an override replaced the call the discrimination
    was computed for.
    """
    d = discriminate.discriminate(cluster)
    computed_for = str(getattr(d, "call_A", "") or "").strip().casefold()
    if cell_type and computed_for and computed_for != str(cell_type).strip().casefold():
        return ""
    if d.alt_B is not None and (verify or d.b_here):
        return discriminate.settle_summary(d)
    return ""


def _n_no_signal() -> int:
    """How many panel genes jazzPanda gave to no cluster, counted off the method
    table per study (never asserted); 0 when unreadable."""
    try:
        from panoscope.agent import data as _data
        from panoscope.platforms.xenium import is_no_signal

        return sum(1 for t in _data.load_markers()["top_cluster"]
                   if is_no_signal(str(t)))
    except Exception:  # noqa: BLE001 - unreadable method table: say nothing
        return 0


def _celltype_note_for(celltype_notes: dict, v) -> dict:
    """This section's cell-type note, or ``{}`` when it describes another call.

    A citation must never be attributed to a call it was not written about, so an
    overridden call gets no biology rather than the old call's.
    """
    note = celltype_notes.get(getattr(v, "cluster", "")) or {}
    if not note:
        return {}
    described = str(note.get("cell_type") or "").strip().casefold()
    showing = str(getattr(v, "cell_type", "") or "").strip().casefold()
    return note if (not described or described == showing) else {}


def _enrichment_block(ce, pathway_notes_for_cluster: dict, cell_type: str = "", book: Any = None) -> tuple[str, str, int]:
    """The cluster's four strongest programs + cited biology, and every other one that is in tension with the call; the
    counts of the Pathways page (never a band); how many are in tension. ('', '', 0) when there is no enrichment."""
    if ce is None or not ce.all_tested:
        return "", "" if ce is None else NO_SETS, 0
    state = Counter(p.measured_state for p in ce.all_tested)
    # The enrichment rubric's re-check flag, carried into the export.
    census = (f"{len(ce.enriched)} enriched · {len(ce.suggestive)} suggestive · {state[MeasuredState.TESTED_ABSENT]} not enriched · "
              f"{state[MeasuredState.UNDERPOWERED]} untestable" + (" — re-check this" if ce.verify else ""))
    against: dict[str, str] = {}
    if book is not None and cell_type != NOT_YET_CALLED:
        stands = {p.gene_set: book.against_call(cell_type, p) for p in ce.all_tested if p.measured_state is MeasuredState.OBSERVED}
        how = Counter(h for h, _why in stands.values())
        census += ". Against the call: " + " · ".join(f"{how[h]} {h}" for h in ("coherent", "in tension", "not comparable"))
        against = {name: why for name, (h, why) in stands.items() if h == "in tension"}
    others = [p for p in (*ce.enriched[4:], *ce.suggestive) if p.gene_set in against]
    bits: list[str] = []
    for p in (*ce.enriched[:4], *others):
        short = pretty_set(p.gene_set)
        note = (pathway_notes_for_cluster or {}).get(p.gene_set) or {}
        # Same guard as the cell-type note: no citation under another call.
        described = str(note.get("cell_type") or "").strip().casefold()
        if described and cell_type and described != str(cell_type).strip().casefold():
            note = {}
        # The citation goes before the period, so the note must not end with its own.
        bio = str(note.get("summary") or "").strip().removesuffix(".").rstrip()
        pmid = note.get("pmid")
        cite = f" (PMID:{pmid})" if pmid else ""
        # The panel-coverage denominator travels with the program (R4).
        hits = getattr(p, "genes_scored", None)
        full = getattr(p, "set_size_full", None)
        scope = f" [{hits}/{full} set genes on panel]" if hits and full else ""
        bits.append(f"{short}{scope}" + (" (suggestive)" if p.tier == "suggestive" else "") + (f" — {bio}{cite}" if bio else "") + "."
                    + (f" {against[p.gene_set]}" if p.gene_set in against else ""))
    return " ".join(bits), census, len(against)


def build_report(
    *,
    verdicts: list[ClusterVerdict],
    celltype_notes: dict,
    notes: list[Note],
    holistic,
    panel_size: int,
    panel_no_signal: int = 0,
    dataset: str | None = None,
    generated_at: str = "",
    enrichments: dict | None = None,
    pathway_notes: dict | None = None,
    tissue: str = "",
    platform: str = "",
    undecidable: dict | None = None,
    left_out: frozenset[str] = frozenset(),
    put_off: dict[str, str] | None = None,
    book: Any = None,
    # §14 provenance, filled by `build_report_from_sources`.
    frames: tuple[tuple[str, str], ...] = (),
    reference_releases: tuple[str, ...] = (),
    corpus_status: str = "",
    generator: str = "",
    spec_version: str = "",
) -> ReportModel:
    """Assemble the interpretation report from durable, grounded inputs. Pure.

    ``enrichments`` maps cluster -> ClusterEnrichment and ``pathway_notes`` maps
    cluster -> {gene_set: note}. ``undecidable`` maps cluster -> the v2 record's
    undecidable sentences, carried verbatim so the export is never quieter than
    the screen. ``left_out`` holds the genes the instrument read but the analysis
    did not use, and ``put_off`` maps a deferred cluster to what it waits for. ``book``
    says which calls have a reference marker list and how each program stands against
    the call; without it the report says neither.
    """
    dataset = dataset or cfg.DATASET_ID
    enrichments = enrichments or {}
    pathway_notes = pathway_notes or {}
    undecidable = undecidable or {}
    sections: list[ClusterSection] = []
    for v in verdicts:
        # Guarded against the composed call this section is headed with.
        ct_note = _celltype_note_for(celltype_notes, v)
        cluster_notes = tuple(
            _note_line(n)
            for n in notes
            if n.scope == "cluster" and n.scope_ref.cluster == v.cluster
        )
        enr_text, enr_census, tense = _enrichment_block(
            enrichments.get(v.cluster), pathway_notes.get(v.cluster), v.cell_type, book
        )
        sections.append(
            ClusterSection(
                cluster=v.cluster,
                cell_type=plain(v.cell_type),
                confidence=v.confidence,
                verify=v.verify,
                excluded=bool(getattr(v, "exclude", False)),
                driver_line=_driver_line(v),
                driven=bool(v.opening.driving_markers),
                biology=str(ct_note.get("summary") or ""),
                biology_pmid=str(ct_note.get("pmid") or ""),
                settle=_settle_for(v.cluster, v.verify, v.cell_type),
                notes=cluster_notes,
                enrichment=enr_text,
                enrichment_census=enr_census,
                undecidable=tuple(undecidable.get(v.cluster) or ()),
                lineage=getattr(v, "lineage", "") or "",
                key_markers=", ".join(v.key_markers[:4]) if v.key_markers else "",
                # Read off the verdict, never re-derived.
                off_panel=tuple((o.gene, plain(o.message)) for o in getattr(v, "offpanel_notes", ()) or ()
                                if o.gene not in left_out),
                left_out=tuple(o.gene for o in getattr(v, "offpanel_notes", ()) or () if o.gene in left_out),
                put_off=(put_off or {}).get(v.cluster, ""),
                listed=book is None or v.cell_type == NOT_YET_CALLED or bool(book.listed(v.cell_type)),
                in_tension=tense,
            )
        )

    here, twice = applies.Here(dataset), applies.repeated(notes)
    dataset_notes = tuple(_note_line(n, here) for n in notes if n.scope in ("dataset", "lab") and n.id not in twice)

    coherence_notes: tuple[str, ...] = ()
    refinements: tuple[str, ...] = ()
    if holistic is not None:
        coherence_notes = tuple(holistic.coherence_notes)
        refinements = tuple(
            f"{r.cluster}: {r.from_call} → {r.to_call} — {r.rationale}"
            for r in holistic.refinements
        )

    return ReportModel(
        dataset=dataset,
        generated_at=generated_at,
        n_clusters=len(sections),
        n_flagged=sum(1 for s in sections if s.verify),
        panel_size=panel_size,
        panel_no_signal=panel_no_signal,
        sections=tuple(sections),
        coherence_notes=coherence_notes,
        refinements=refinements,
        dataset_notes=dataset_notes,
        tissue=tissue,
        platform=platform,
        frames=frames,
        reference_releases=reference_releases,
        corpus_status=corpus_status,
        generator=generator,
        spec_version=spec_version,
    )


def _dataset_undecidables(dataset: str) -> dict:
    """``{cluster: (sentence, ...)}`` off the v2 records (``interp/records/``).

    ``{}`` when the records are unreadable: a thinner report, never a wrong one.
    """
    try:
        import json

        from panoscope.core.record import RECORDS_DIR
        from panoscope.pipeline import paths
        from panoscope.types.outputs import TaskKind

        got: dict = {}
        base = paths.interp_dir(dataset) / RECORDS_DIR / TaskKind.ASSIGNMENT.value
        for path in sorted(base.glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            said = tuple(str(s) for s in rec.get("undecidable") or ())
            if said:
                got[str(rec.get("unit") or path.stem)] = said
        return got
    except Exception:  # noqa: BLE001 - no records yet just means no undecidable line
        return {}


def _provenance(dataset: str) -> dict:
    """ARCHITECTURE §14's provenance header, read off what actually ran.

    Fail-soft per field and never silent. No network.
    """
    frames: tuple[tuple[str, str], ...] = ()
    study = dataset
    try:
        from panoscope import platforms
        from panoscope.data.study import Study

        store = Study.open(dataset)
        study = store.id
        frames = tuple((f.name, f.digest)
                       for f in platforms.for_study(store).frames(store))
    except Exception:  # noqa: BLE001 - a thinner header, never a wrong one
        frames = ()

    releases: tuple[str, ...] = ()
    try:
        from panoscope.data.study import Study
        from panoscope.reference import view as ref_view

        # The view the band's canonical list came from, not a registry nothing fills.
        releases = tuple(f"{n} {r}" for n, r in ref_view.for_study(Study.open(dataset)).releases)
    except Exception:  # noqa: BLE001
        releases = ()

    corpus = ""
    try:
        from panoscope.corpus import store as corpus_store

        if (why := corpus_store.none_held(study)) not in ("", corpus_store.NONE_COLLECTED):
            corpus = f"{why[0].lower() + why[1:]}, so nothing in them was read for this run"
        c = corpus_store.held(study)            # keyed by the study, never by a dataset name
        v = c.version
        built = (v.built_at if v else "") or c.built or "no build stamp"
        corpus = (f"{built} · records: {len(c.records)}, lookups that found nothing: {len(c.misses)}, "
                  f"statements: {len(c.statements)}"
                  f" · spec {c.spec_version}")
        if v is not None:
            from datetime import date

            from panoscope.corpus.build import staleness

            corpus += (f" · version {v.content_hash} · {v.generator} · {v.cost}"
                       f" · {staleness(v, date.today())}")
    except Exception:  # noqa: BLE001 - CorpusUnavailable is the ordinary case
        pass

    try:
        from panoscope.core.record import SPEC_VERSION
        spec = SPEC_VERSION
    except Exception:  # noqa: BLE001
        spec = ""

    # Generator: numbers, bands and absences are deterministic; the only model-written
    # content is the cited notes, and the manifest says who wrote them. The access
    # date is the study build's timestamp. Never a configured default model name.
    built = version = notes_by = ""
    try:
        manifest = cfg.current_study().manifest
        built = str(manifest.get("generated_at") or "")
        version = str(manifest.get("pipeline_version") or "")
        notes_by = str(manifest.get("notes_by") or "")
    except Exception:  # noqa: BLE001 - no manifest: say nothing rather than guess
        pass

    generator = "deterministic engine" + (f" (pipeline {version})" if version else "")
    try:
        from panoscope.ui import data_access as _da

        if _da.celltype_notes() or any(map(_da.pathway_notes, cfg.CLUSTER_ORDER)):
            generator += f"; cited notes: {notes_by or 'by a model that this study did not record'}"
    except Exception:  # noqa: BLE001 - no notes stage: the deterministic half stands
        pass
    if built:
        generator += f"; study built {built}"

    return {"frames": frames, "reference_releases": releases,
            "corpus_status": corpus, "generator": generator, "spec_version": spec}


def _band(v: Any) -> str:
    return (v.band or "no band") + (", verify" if v.verify else "")


def _decision_lines() -> tuple[str, ...]:
    """Each cluster's decision with both assessments (``decisions.assessments``), read at export."""
    from panoscope.agent import memory, tools
    from panoscope.pipeline import decisions as D
    from panoscope.reference import view as ref_view
    from panoscope.ui import data_access as da
    from panoscope.ui import evidence_table as et

    if not da.all_verdicts():          # no marker workflow: no calls to report
        return ()
    decs, view, unseen = da.decisions(), ref_view.for_study(cfg.current_study()), da.hidden()
    out = []
    for c in cfg.CLUSTER_ORDER:
        label, built = D.call(decs, c), et.unit_build(c)
        if c in unseen:
            out.append(f"{c}: {D.state(decs, c).lower()} · {_UNSEEN}")
            continue
        line = f"{c}: {D.state(decs, c).lower()} · proposal {plain(da.verdict_for(c).cell_type)}"
        if built is not None:
            got = D.assessments(built, label, view)
            line += f" ({_band(got.proposal)})"
            if label:
                line += f" · your call {plain(label)} ({_band(got.biologist)})"
        note_id = (decs.get(c) or {}).get("note_id")
        if note_id and (n := memory.get_note(note_id, tools.memory_base_dir())):
            what = "override claim" if D.state(decs, c) == D.OVERRIDDEN else "what was checked,"
            line += f" · {what} note:{note_id} {_note_text(_note_line(n))}"
        out.append(line)
    return tuple(out)


def build_report_from_sources(generated_at: str = "") -> ReportModel:
    """Pull the durable artifacts from ``ui.data_access`` and assemble the report.

    A supplied call nobody has asked to see is not in it anywhere."""
    from panoscope.agents.words import kinds_in
    from panoscope.analyses.spec import codes
    from panoscope.cases import view
    from panoscope.cases.report import study_report
    from panoscope.convert.inspect import StandIns
    from panoscope.pipeline import decisions as D
    from panoscope.pipeline.records import LOWERED
    from panoscope.ui import data_access as da

    try:
        enrichments = {ce.cluster: ce for ce in da.all_enrichments()}
        pathway_notes = {c: da.pathway_notes(c) for c in enrichments}
    except Exception:  # noqa: BLE001 - no enrichment slice -> marker-only report
        enrichments, pathway_notes = {}, {}

    tissue, platform = da.tissue_platform()
    prov = _provenance(cfg.DATASET_ID)
    unseen, decs = da.hidden(), da.decisions()
    whole = da.session().book.as_built()                         # read once for all pages: a large panel takes seconds
    book = whole.for_reader(unseen)
    undecidable = {c: said if c not in unseen else tuple(x.removesuffix(LOWERED) for x in said if book.supplied(c) not in kinds_in(x, book))
                   for c, said in _dataset_undecidables(cfg.DATASET_ID).items()}
    rep = build_report(
        verdicts=da.reported_verdicts(),  # reflect confirmed overrides/excludes in the report
        celltype_notes=da.celltype_notes(),
        notes=da.read_notes(),
        holistic=da.holistic(unseen),
        panel_size=len(da.panel_names()),
        panel_no_signal=_n_no_signal(),
        dataset=cfg.DATASET_ID,
        generated_at=generated_at,
        enrichments=enrichments,
        pathway_notes=pathway_notes,
        tissue=tissue,
        platform=platform,
        undecidable=undecidable,
        left_out=frozenset(book.left_out),
        put_off={c: view.put_off(book.study, c, d, book) or "Nothing was written down."
                 for c, d in decs.items() if d["state"] == D.DEFERRED},
        book=book,
        **prov,
    )
    named = cfg.current_study().manifest.get("samples")
    samples = StandIns({}, codes(map(str, named), "S") if isinstance(named, list) else {}, {})

    def safe(text: str) -> str:                 # the samples go by codes here: the report leaves the lab
        return samples.hide(view.unnamed(text, view.names_hidden(text, book, None)))

    return replace(
        rep, decisions=_decision_lines(),
        cases=study_report(cfg.current_study(), {j.case.id for j in da.session().jobs if j.active}, whole),
        refinements=tuple(map(safe, rep.refinements)), coherence_notes=tuple(map(safe, rep.coherence_notes)),
        sections=tuple(replace(s, settle=safe(s.settle), biology=safe(s.biology), enrichment=safe(s.enrichment),
                               undecidable=tuple(map(safe, s.undecidable))) for s in rep.sections))


# --------------------------------------------------------------------------- #
# Header + overview table (the confirmed call per cluster), shared by the documents.
# --------------------------------------------------------------------------- #
_OVERVIEW_COLS = ("Cluster", "Cell type", "Lineage", "Confidence", "Top markers")


def _header_meta(report: ReportModel) -> list[str]:
    """Grounded header lines (ARCHITECTURE §14). Every provenance line is emitted,
    even when the answer is "not consulted"."""
    ctx = " · ".join(p for p in (report.tissue, report.platform) if p)
    lines = [" ".join(report.stamp.splitlines())] if report.stamp else []
    lines.append(report.dataset + (f" · {ctx}" if ctx else ""))
    lines.append(
        f"{report.n_clusters} clusters · {report.n_flagged} flagged for re-check · "
        f"{report.panel_size}-gene panel"
        + (f" ({report.panel_no_signal} given to no cluster)"
           if report.panel_no_signal else "")
        + f" · marker method: {report.method}"
    )
    if report.frames:
        lines.append("frames: " + " · ".join(
            f"{n} {d[:12]}" for n, d in report.frames))
    lines.append("reference: " + (" · ".join(report.reference_releases)
                                  if report.reference_releases
                                  else "no source registered; not consulted"))
    lines.append("papers: " + (report.corpus_status or "none collected; nothing was looked up for this run"))
    lines.append("generator: " + (report.generator or "deterministic; no model was "
                                                      "called"))
    if report.spec_version:
        lines.append(f"spec version {report.spec_version}")
    if report.generated_at:
        lines.append(f"generated {report.generated_at}")
    return lines


_UNSEEN = "Nobody has asked to see the supplied call, so it is not given here."


def _marks(s: ClusterSection) -> str:
    """What a reader must know before they read a call: flagged, taken out, or not decided."""
    return "".join(f"  [{mark}]" for on, mark in (
        (s.verify, "re-check"), (s.excluded, "EXCLUDED BY THE BIOLOGIST"), (s.put_off, "NOT DECIDED")) if on)


def _standing(s: ClusterSection) -> list[tuple[str, str]]:
    """The same, as sentences, before anything that describes the cluster."""
    out = []
    if s.excluded:
        out.append("Excluded by the biologist. The measurement below is reported as computed; it is not a call this study "
                   "stands behind.")
    if s.put_off:
        out.append("The biologist left this cluster undecided. "
                   + (_UNSEEN if s.cell_type == NOT_YET_CALLED else "The call above is the supplied one, and nobody has accepted it.")
                   + f" It waits for: {s.put_off}")
    return [("body", x) for x in out]


def _not_seen(s: ClusterSection) -> list[tuple[str, str]]:
    """The markers of this call that could not have shown up, as (why, which) pairs."""
    return [(why, f"{', '.join(genes)}. {rest} Not seeing {'it' if len(genes) == 1 else 'them'} says nothing against this call.")
            for why, genes, rest in (
                (f"Never measured ({len(s.off_panel)} off panel)", [g for g, _m in s.off_panel], "The panel has no probe for "
                 + ("it." if len(s.off_panel) == 1 else "them.")),
                (f"Left out of the analysis ({len(s.left_out)})", list(s.left_out), "The instrument read "
                 + ("it" if len(s.left_out) == 1 else "them") + ", but the results supplied do not cover "
                 + ("it." if len(s.left_out) == 1 else "them."))) if genes]


def overview_rows(report: ReportModel) -> list[tuple[str, str, str, str, str]]:
    """One row per cluster for the overview table: the confirmed calls at a glance.

    Columns match ``_OVERVIEW_COLS``: cluster, cell type (re-check marked), lineage,
    confidence, top markers."""
    rows: list[tuple[str, str, str, str, str]] = []
    for s in report.sections:
        ct = s.cell_type + _marks(s).replace("[", "(").replace("]", ")").lower()
        rows.append((s.cluster, ct, s.lineage, s.confidence, s.key_markers))
    return rows


# --------------------------------------------------------------------------- #
# Downloadable documents (.docx + PDF) — deterministic, no network
# --------------------------------------------------------------------------- #
_PDF_MAP = {
    "—": "-", "–": "-", "→": "->", "←": "<-", "↳": "->", "≈": "~", "×": "x",
    "…": "...", "’": "'", "‘": "'", "“": '"', "”": '"', "•": "*", "·": "-", "⚑": "!",
    # Part of a name: "TGF-?" would not say which one.
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "κ": "kappa", "λ": "lambda",
    "μ": "µ", "⁺": "+", "⁻": "-", "−": "-", "≥": ">=", "≤": "<=",
}


def _pdf_safe(s: str) -> str:
    """fpdf2 core fonts are latin-1; map the unicode punctuation we emit, then
    replace anything still outside latin-1 so a stray glyph can never crash export."""
    for k, v in _PDF_MAP.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def not_in_pdf(text: str) -> str:
    """The letters of a text that the PDF's fonts do not have, each once."""
    return "".join(dict.fromkeys(x for x in text if x != "?" and _pdf_safe(x) == "?"))


def _note_text(nl: NoteLine) -> str:
    base = f'"{nl.claim}" — {nl.scope}, basis: {nl.basis}, {nl.status} ({nl.author}, {nl.date})'
    return base + (f" — {nl.tension}" if nl.tension else "")


# --------------------------------------------------------------------------- #
# A paper's ID becomes a link to its page in both the .docx and the PDF.
# --------------------------------------------------------------------------- #
_PAPER = _re.compile(r"PMID:\s*(\d+)|\b(PMC\d+)\b", _re.IGNORECASE)
_LINK_HEX = "0F7B87"          # teal, matches the app accent
_LINK_RGB = (15, 123, 135)


def _paper(m: Any) -> tuple[str, str]:
    """(label, url) of a paper that a text names."""
    from panoscope.corpus.store import cite_link

    return cite_link(f"pmid:{m[1]}" if m[1] else f"pmcid:{m[2].upper()}")


def _docx_hyperlink(paragraph: Any, url: str, text: str) -> None:
    """Append a clickable hyperlink run (teal, underlined) to a python-docx paragraph."""
    from docx.oxml.shared import OxmlElement, qn

    r_id = paragraph.part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color"); color.set(qn("w:val"), _LINK_HEX); rpr.append(color)
    underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single"); rpr.append(underline)
    run.append(rpr)
    node = OxmlElement("w:t"); node.text = text; run.append(node)
    link.append(run)
    paragraph._p.append(link)


def _docx_linked_paragraph(doc: Any, text: str, style: Optional[str] = None) -> Any:
    """Add a paragraph in which each paper's ID is a link to it."""
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    last = 0
    for m in _PAPER.finditer(text):
        if m.start() > last:
            p.add_run(text[last:m.start()])
        label, url = _paper(m)
        _docx_hyperlink(p, url, label)
        last = m.end()
    if last < len(text):
        p.add_run(text[last:])
    return p


def _pdf_write_linked(pdf: Any, text: str, h: float) -> None:
    """Flow ``text`` (wrapping), with each paper's ID a link to it."""
    last = 0
    for m in _PAPER.finditer(text):
        if m.start() > last:
            pdf.write(h, _pdf_safe(text[last:m.start()]))
        label, url = _paper(m)
        token = _pdf_safe(label)
        # Keep the citation whole: break the line first if the token will not fit.
        try:
            room = pdf.w - pdf.r_margin - pdf.get_x()
            if pdf.get_string_width(token) > room:
                pdf.ln(h)
        except Exception:  # noqa: BLE001 - a geometry query must never lose the citation
            pass
        pdf.set_text_color(*_LINK_RGB)
        pdf.write(h, token, link=url)
        pdf.set_text_color(0, 0, 0)
        last = m.end()
    if last < len(text):
        pdf.write(h, _pdf_safe(text[last:]))
    pdf.ln(h)


def _case_lines(cases: Any, clusters: list[str], *, last: bool = False) -> list[tuple[str, str]]:
    """What the cases hold on these clusters. ``last``: on every other cluster, so that no case is
    lost for want of a section, and then what is said once for the study."""
    def part(style: str, p: Any) -> list[tuple[str, str]]:
        return [(style, p.title), *(x for i in p.items for x in (("item", i.text), *(("sub", u) for u in i.under)))]

    if cases is None:
        return []
    here = set(clusters)
    out = [x for c in cases.cases if (c.unit in here) != last
           for x in (("h3", c.title), *(y for p in c.parts for y in part("h4", p)))]
    return out + [x for p in cases.parts for x in part("h2", p)] if last else out


def _section_lines(report: ReportModel) -> list[tuple[str, str]]:
    """Flatten the report into (style, text) lines shared by both exporters.

    style in {title, meta, h2, body, note}, and for a case {h3, h4, item, sub}. Keeps docx
    and pdf in sync.
    """
    lines: list[tuple[str, str]] = [("title", "Panoscope: interpretation summary")]
    for h in _header_meta(report):
        lines.append(("meta", h))
    lines.append(("overview", ""))  # rendered as a table by the doc builders

    for s in report.sections:
        lines.append(("h2", f"{s.cluster} · {s.cell_type}" + (f" ({s.confidence})" if s.confidence else "") + _marks(s)))
        lines += _standing(s)
        lines.append(("body", _rests_on(s)))
        if s.biology:
            bio = s.biology + (f" (PMID:{s.biology_pmid})" if s.biology_pmid else "")
            lines.append(("body", f"Biology: {bio}"))
        if s.enrichment:
            conf = f" ({s.enrichment_census})" if s.enrichment_census else ""
            lines.append(("body", f"Programs{conf}, panel-scoped: {s.enrichment}"))
        if s.settle:
            lines.append(("body", f"What would settle it: {s.settle}"))
        # One line per sentence, never joined.
        lines += [("body", f"{why}: {which}") for why, which in _not_seen(s)]
        for u in s.undecidable:
            lines.append(("body", f"Not settled by this measurement: {u}"))
        for nl in s.notes:
            lines.append(("note", _note_text(nl)))
        lines += _case_lines(report.cases, [s.cluster])

    lines.append(("h2", "Cross-cluster review"))
    for c in report.coherence_notes:
        lines.append(("body", c))
    for r in report.refinements:
        lines.append(("body", f"- {r}"))

    if report.dataset_notes:
        lines.append(("h2", "My notes (dataset / all datasets)"))
        for nl in report.dataset_notes:
            lines.append(("note", _note_text(nl)))
    return lines + _case_lines(report.cases, [s.cluster for s in report.sections], last=True)


def _foot(stamp: str) -> str:
    """What stands before the page number at the foot of every page, so that a loose page can be placed."""
    return f"{stamp.splitlines()[0]} Page " if stamp else ""


def _docx_overview_table(doc, overview: list[tuple]) -> None:
    """Render the confirmed-call overview as a real Word table."""
    table = doc.add_table(rows=1, cols=len(_OVERVIEW_COLS))
    try:
        table.style = "Table Grid"
    except Exception:  # noqa: BLE001 - a missing style just means an unbordered table
        pass
    for i, col in enumerate(_OVERVIEW_COLS):
        table.rows[0].cells[i].text = col
    for row in overview:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)


def _lines_to_docx(lines: list[tuple[str, str]], *, overview: list[tuple] | None = None, stamp: str = "") -> bytes:
    """Render (style, text) lines as a Word .docx (editable). Requires python-docx.

    An ``("overview", "")`` line renders the confirmed-call table from ``overview``."""
    from io import BytesIO

    from docx import Document
    from docx.oxml.shared import OxmlElement, qn

    doc = Document()
    foot, page = doc.sections[0].footer.paragraphs[0], OxmlElement("w:fldSimple")
    foot.add_run(_foot(stamp))
    page.set(qn("w:instr"), "PAGE")
    foot._p.append(page)
    for style, text in lines:
        if style == "title":
            doc.add_heading(text, level=0)
        elif style == "meta":
            _docx_linked_paragraph(doc, text)
        elif style == "overview":
            if overview:
                _docx_overview_table(doc, overview)
        elif style in ("h2", "h3", "h4"):
            doc.add_heading(text, level=int(style[1]))
        elif style in ("note", "item"):
            _docx_linked_paragraph(doc, text, style="List Bullet")
        elif style == "sub":
            _docx_linked_paragraph(doc, text, style="List Bullet 2")
        else:
            _docx_linked_paragraph(doc, text)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


# PDF overview-table column widths (mm), summing under the ~190mm usable A4 width.
_PDF_COL_W = (16, 40, 32, 26, 68)


def _fit_cell(pdf, text: str, w: float) -> str:
    """Trim ``text`` to what fits in a ``w``-mm cell (measured; the font is
    proportional), with an ellipsis."""
    limit = w - 2  # the cell's own left/right padding
    if pdf.get_string_width(text) <= limit:
        return text
    ell = "..."
    room = limit - pdf.get_string_width(ell)
    cut = text
    while cut and pdf.get_string_width(cut) > room:
        cut = cut[:-1]
    return (cut + ell) if cut else ""


def _pdf_overview_table(pdf, overview: list[tuple]) -> None:
    """Render the confirmed-call overview as a bordered grid in the PDF."""
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 7.5)
    with pdf.table(width=sum(_PDF_COL_W), col_widths=_PDF_COL_W, line_height=5, padding=0.5, align="LEFT", text_align="LEFT") as table:
        for row in (_OVERVIEW_COLS, *overview):
            table.row([_pdf_safe(str(v)) for v in row])
    pdf.ln(2)


def _lines_to_pdf(lines: list[tuple[str, str]], *, overview: list[tuple] | None = None, stamp: str = "") -> bytes:
    """Render (style, text) lines as a PDF (locked). Requires fpdf2."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    class Paged(FPDF):
        def footer(self) -> None:
            self.set_xy(0, -12)
            self.set_font("Helvetica", "", 7)
            self.set_text_color(0, 0, 0)                  # a page can end inside a link
            self.cell(self.w, 4, _fit_cell(self, _pdf_safe(_foot(stamp)), self.w - 20) + str(self.page_no()), align="C")

    pdf = Paged()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def cell(h: float, text: str) -> None:
        # new_x=LMARGIN resets the cursor to the left margin so the next full-width
        # multi_cell has room (fpdf2 otherwise leaves x at the right margin).
        pdf.multi_cell(0, h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    for style, raw in lines:
        if style == "overview":
            if overview:
                _pdf_overview_table(pdf, overview)
            continue
        if style == "title":
            pdf.set_font("Helvetica", "B", 16)
            cell(8, _pdf_safe(raw))
            pdf.ln(1)
        elif style == "meta":
            pdf.set_font("Helvetica", "I", 9)
            _pdf_write_linked(pdf, raw, 5)  # meta rarely has a PMID, but stays consistent
            pdf.ln(2)
        elif style in ("h2", "h3", "h4"):
            if pdf.will_page_break({"h2": 40, "h3": 30, "h4": 20}[style]):   # room for what follows it, in mm
                pdf.add_page()
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", {"h2": 12, "h3": 11, "h4": 10}[style])
            cell(6, _pdf_safe(raw))
        elif style in ("item", "sub"):
            inset = 4 if style == "item" else 9      # a margin, so a wrapped line stays under its own first line
            pdf.set_left_margin(pdf.l_margin + inset)
            pdf.set_font("Helvetica", "", 10 if style == "item" else 9)
            _pdf_write_linked(pdf, f"- {raw}", 5)
            pdf.set_left_margin(pdf.l_margin - inset)
            pdf.set_x(pdf.l_margin)
        elif style == "note":
            pdf.set_font("Helvetica", "I", 10)
            _pdf_write_linked(pdf, f"  {raw}", 5)
        else:
            pdf.set_font("Helvetica", "", 10)
            _pdf_write_linked(pdf, raw, 5)
    return bytes(pdf.output())


def report_to_docx(report: ReportModel) -> bytes:
    """Render the structured report as a Word .docx (editable). Requires python-docx."""
    return _lines_to_docx(_section_lines(report), overview=overview_rows(report), stamp=report.stamp)


def report_to_pdf(report: ReportModel) -> bytes:
    """Render the structured report as a PDF (locked). Requires fpdf2."""
    return _lines_to_pdf(_section_lines(report), overview=overview_rows(report), stamp=report.stamp)


# --------------------------------------------------------------------------- #
# Editable working space — the auto-seed per-cluster summary + its export.
# --------------------------------------------------------------------------- #
def default_cluster_summary(s: ClusterSection) -> str:
    """The auto-seed per-cluster summary for the editable working space.

    Identity (call, drivers, cited biology), then programs (panel-scoped), then the
    settle line, never-measured markers, undecidables and notes. PMIDs inline.
    """
    ident = (
        f"Identity — {s.cluster} has no call here. {_rests_on(s)}"
        if s.cell_type == NOT_YET_CALLED else
        f"Identity — {s.cluster} is {s.cell_type}"
        + (f" at {s.confidence} confidence" if s.confidence else ", with no band")
        + (" (flagged to re-check)" if s.verify else "")
        + (f", driven by {s.driver_line}." if s.driven else f". {_rests_on(s)}")
    )
    if s.biology:
        ident += " " + s.biology + (f" (PMID:{s.biology_pmid})" if s.biology_pmid else "")
    paras = [ident]

    if s.enrichment:
        conf = f" ({s.enrichment_census})" if s.enrichment_census else ""
        paras.append(
            f"Programs — enriched gene sets{conf}, panel-scoped (measured only over the "
            f"set genes on the panel, not genome-wide): {s.enrichment}"
        )
    elif s.enrichment_census:
        paras.append(f"Programs — {NO_SETS if s.enrichment_census == NO_SETS else 'no gene-set program clears the enrichment gate for this cluster'}.")

    if s.settle:
        paras.append(f"What would settle it — {s.settle}")
    # Also seeded here: ``working_docx`` exports this text, not ``_section_lines``.
    paras += [f"{why} — {which}" for why, which in _not_seen(s)]
    for u in s.undecidable:
        paras.append(f"Not settled by this measurement — {u}")
    for nl in s.notes:
        t = f" — {nl.tension}" if nl.tension else ""
        paras.append(f'Note — "{nl.claim}" ({nl.scope} · {nl.basis} · {nl.status}){t}.')
    return "\n\n".join(paras)


def _blocks(text: str) -> list[tuple[str, str]]:
    return [("body", p.strip()) for p in text.split("\n\n") if p.strip()]


def _working_lines(
    sections: list[tuple[str, str, str, bool, str]],
    *,
    dataset: str,
    generated_at: str,
    header: list[str] | None = None,
    has_overview: bool = False,
    global_check: str = "",
    caveats: str = "",
    lab_notes: tuple[NoteLine, ...] = (),
    decisions: tuple[str, ...] = (),
    report_sections: tuple[ClusterSection, ...] = (),
    cases: Any = None,
) -> list[tuple[str, str]]:
    """(style, text) lines for the EDITED working-space export: an overview table, the
    per-cluster summaries, the cross-cluster global check, then the caveats (the
    biologist's report shape). ``header`` replaces the bare meta line when given.
    ``report_sections`` say which calls are taken out or undecided, whatever was typed over them."""
    known = {s.cluster: s for s in report_sections}
    lines: list[tuple[str, str]] = [("title", "Panoscope: interpretation summary")]
    if header:
        for h in header:
            lines.append(("meta", h))
    else:
        meta = f"{dataset} · {len(sections)} clusters"
        if generated_at:
            meta += f" · {generated_at}"
        lines.append(("meta", meta))
    if has_overview:
        lines.append(("overview", ""))
    for cluster, cell_type, confidence, verify, text in sections:
        s = known.get(cluster)
        lines.append(("h2", f"{cluster} · {cell_type}" + (f" ({confidence})" if confidence else "")
                      + (_marks(s) if s else "  [re-check]" if verify else "")))
        lines += _standing(s) if s else []
        lines.extend(_blocks(text))
        lines += _case_lines(cases, [cluster])
    if decisions:
        lines.append(("h2", "Annotation decisions"))
        lines.extend(("body", d) for d in decisions)
    if global_check.strip():
        lines.append(("h2", "Cross-cluster global check"))
        lines.extend(_blocks(global_check))
    if caveats.strip():
        lines.append(("h2", "Caveats"))
        lines.extend(_blocks(caveats))
    if lab_notes:
        lines.append(("h2", "My notes (dataset / all datasets)"))
        for nl in lab_notes:
            lines.append(("note", _note_text(nl)))
    return lines + _case_lines(cases, [s[0] for s in sections], last=True)


def global_check_text(holistic, themes) -> str:
    """Cross-cluster global check: does the whole set cohere? Marker coherence +
    the one refinement + the enrichment programs that recur across clusters. Every
    statement is read off the holistic review / themes (no new claim)."""
    paras: list[str] = []
    if holistic is not None:
        paras.extend(holistic.coherence_notes)
        for r in holistic.refinements:
            paras.append(
                f"Refinement to consider — {r.cluster}: {r.from_call} -> {r.to_call} ({r.rationale})."
            )
    if themes is not None and getattr(themes, "recurring", ()):
        bits = [
            f"{pretty_set(t.gene_set)} (in {t.n_clusters} clusters: {', '.join(t.clusters)})"
            for t in themes.recurring[:4]
        ]
        paras.append(
            "Programs shared across clusters — " + "; ".join(bits) + ". A program enriched in "
            "many clusters partly reflects the panel's design and shared genes; weight it less "
            "as cluster-specific evidence."
        )
    return "\n\n".join(paras) if paras else "The set is coherent across clusters."


def caveats_text(verdicts, enrichments: dict, panel_size: int, sections: tuple[ClusterSection, ...] = ()) -> str:
    """The interpretation's caveats: panel scope, panel-absence, flagged/small calls, calls
    without a reference marker list, and programs in tension with a call (the last two are
    read off the report's ``sections``). Derived deterministically; nothing invented."""
    unlisted = [f"{s.cluster} {s.cell_type}" for s in sections if not s.listed]
    paras = [
        f"Panel scope — this is a targeted {panel_size}-gene panel. Enrichment is measured only "
        "over each set's genes that are on the panel, so no program is a genome-wide claim, and a "
        "program can be missed simply because its genes were not on the panel.",
        "Panel absence — the absence of a canonical marker is not evidence against a cell type "
        "when that gene was never on the panel; missing canonical markers were checked against "
        "the panel before any down-weight.",
    ]
    flagged = [x for v in verdicts if v.verify and (x := f"{v.cluster} {plain(v.cell_type)}") not in unlisted]
    if flagged:
        paras.append(
            "Flagged for re-check — " + ", ".join(flagged) + ". These calls rest on thin or "
            "non-specific evidence; confirm before relying on them."
        )
    if unlisted:
        paras.append("There is no reference marker list here for these calls, so the rules cannot judge them: "
                     + ", ".join(unlisted) + ". They stay at Low and flagged for re-check.")
    small = [f"{v.cluster} {plain(v.cell_type)}" for v in verdicts if getattr(v, "small_n", False)]
    if small:
        paras.append(
            "Small clusters — " + ", ".join(small) + " have few assigned markers, so both the "
            "call and its enrichment are lower-powered."
        )
    if tense := [f"{s.cluster} ({s.in_tension})" for s in sections if s.in_tension]:
        paras.append("Programs in tension with the call: " + ", ".join(tense) + ". The reference markers that drive such a program "
                     "are those of other cell types. It can come from other cells close by, or from genes that several cell "
                     "types share. It does not change the call.")
    return "\n\n".join(paras)


def working_docx(sections, *, report_model: ReportModel | None = None, **kw) -> bytes:
    """Export the (edited) working space as a Word .docx.

    ``report_model`` (the assembled report) adds the grounded header and the
    confirmed-call overview table at the top."""
    header = _header_meta(report_model) if report_model else None
    overview = overview_rows(report_model) if report_model else None
    lines = _working_lines(sections, header=header, has_overview=overview is not None,
                           decisions=report_model.decisions if report_model else (),
                           report_sections=report_model.sections if report_model else (),
                           cases=report_model.cases if report_model else None, **kw)
    return _lines_to_docx(lines, overview=overview, stamp=report_model.stamp if report_model else "")


def working_pdf(sections, *, report_model: ReportModel | None = None, **kw) -> bytes:
    """Export the (edited) working space as a PDF (with the header + overview table)."""
    header = _header_meta(report_model) if report_model else None
    overview = overview_rows(report_model) if report_model else None
    lines = _working_lines(sections, header=header, has_overview=overview is not None,
                           decisions=report_model.decisions if report_model else (),
                           report_sections=report_model.sections if report_model else (),
                           cases=report_model.cases if report_model else None, **kw)
    return _lines_to_pdf(lines, overview=overview, stamp=report_model.stamp if report_model else "")
