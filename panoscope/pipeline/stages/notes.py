"""Stage (notes) -- grounded per-cluster cell-type summaries (LIVE PubMed).

When the study has a built literature corpus, the cell-type and gene notes are its
cards (``corpus.cards``), with no model call; the one-PMID harness below runs only for
a study without one.

For each cluster's annotated cell type, asks the agent for one plain-language
summary WITH a real PubMed citation fetched live. Only the paper that the answer names
is kept, and only if its title or abstract names the subject; else ``pmid: null``. Written to ``interp/celltype_notes.json``
so the Summary table reads it with no live call. Resumable per cluster; the only
LIVE stage, and it never blocks the deterministic tree.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

from panoscope.agent import config as cfg
from panoscope.agent import enrichment as agent_enrichment
from panoscope.agent import loop as agent_loop
from panoscope.agents.evidence import Book, pretty_set
from panoscope.agents.words import genes_in, kinds_in

from panoscope.data.study import NOT_YET_CALLED
from panoscope.pipeline import paths, v1_verdicts
from panoscope.types.measured import MeasuredState

_MAX_WORDS = 16
_PMID = re.compile(r"PMID[:\s]*(\d+)", re.IGNORECASE)
_INLINE_PMID = re.compile(r"\s*[\(\[]?\s*PMID[:\s]*\d+\s*[\)\]]?", re.IGNORECASE)
# A trailing "..., Surname AB." author fragment the model sometimes appends.
_TRAIL_AUTHOR = re.compile(r",\s*[A-Z][a-z]+ [A-Z]{1,3}\.?\s*$")
# Phrases that mean the model wrote META-commentary (about the connector, the
# literature search, or the verdict) instead of a cell-type description.
_META_MARKERS = (
    # The model narrating its own PROCESS rather than stating a finding; a real
    # PMID stapled to such a sentence is a mismatched citation. Deliberately
    # narrow ("none of the" alone would reject true findings).
    "let me",
    "i'll ",
    "i will ",
    "i'm going to",
    "let's ",
    "none of the resolved papers",
    "the fetched paper",
    "live-resolved",
    "retrieved paper",
    "connector",
    "pubmed",
    "no hits",
    "returning no",
    "neither paper",
    "not a strong fit",
    "no clear",
    "is called",
    "glm_coef",
    "pearson",
    "confidence",
    "i could not",
    "i cannot",
    "i was unable",
    # citation-selection meta the model sometimes emits instead of the note
    "the citation",
    "this citation",
    "citation resolves",
    "strongest fit",
    "directly relevant",
    "directly addresses",
    "is the strongest",
    "this paper",
    "the paper",
    "the reference",
    "i chose",
    "i selected",
    "resolves cleanly",
)


def _strip_dashes(text: str) -> str:
    return (
        re.sub(r"(?<=\d)\s*[–—]\s*(?=\d)", "-", text)              # a range of numbers: 60-80%
        .replace(" — ", ", ")
        .replace(" – ", ", ")
        .replace("—", ", ")
        .replace("–", ", ")
    )


def _balance_parens(t: str) -> str:
    """Drop a trailing UNMATCHED ``(`` fragment the word cap can leave behind.

    Capping at ``_MAX_WORDS`` can slice mid-parenthetical (e.g. ``…proteases
    (CPA3``), which reads as broken once the full summary is shown. When there is
    an unclosed ``(``, cut from the last one to the end. Never touches balanced
    parentheses.
    """
    if t.count("(") <= t.count(")"):
        return t
    return t[: t.rfind("(")].rstrip(" ,;:")


def _shorten(text: str, max_words: int = _MAX_WORDS, max_sentences: int = 1) -> str:
    """Crisp summary: drop inline PMID + em dashes + trailing author, keep up to
    ``max_sentences`` sentences, cap length, and never end on a dangling '('.

    A one-gene note keeps one clause (max_sentences=1); a per-pathway note describes
    a whole program, so it may keep two (max_sentences=2)."""
    t = _INLINE_PMID.sub("", _strip_dashes(text.strip())).strip()
    bounds = [mm.start() for mm in re.finditer(r"[.;]\s", t)]
    if len(bounds) >= max_sentences and bounds[max_sentences - 1] < 280:
        t = t[: bounds[max_sentences - 1]]
    t = _TRAIL_AUTHOR.sub("", t).strip()
    words = t.split()
    if len(words) > max_words:
        capped = " ".join(words[:max_words])
        ci = capped.rfind(",")
        t = capped[:ci] if ci > 20 else capped + "…"        # cut at a clause, or said to be cut
    t = _balance_parens(t)
    t = _TRAIL_AUTHOR.sub("", t.strip()).strip().rstrip(",;:. ")
    return t if not t or t.endswith("…") else t + "."


_THIN = re.compile(r"\bliterature\b.*\b(?:thin|no results)\b", re.IGNORECASE)


def _looks_meta(summary: str) -> bool:
    """True if the summary is model meta-commentary, not a cell-type description."""
    low = summary.lower()
    return any(m in low for m in _META_MARKERS)


# A restated statistic (marker skill Output 4, enrichment Outputs): a decimal number,
# or a score / q / p named with its value. Gene names with digits (CD8, p53) pass.
_STAT = re.compile(r"(?<![\w.])-?\d+\.\d+|\b(?:q|p|fdr|nes|z|score)\s*[=<>:]\s*-?\d"
                   r"|\b[qp]-?values?\b", re.IGNORECASE)


# enrichment skill Step 3: a concordant program never "reinforces" the call. Prose
# that lifts the call is unusable, like meta-commentary: it falls back, citation dropped.
# Pathway notes only: a marker note's job is the marker's relevance to the identity.
_LIFT = re.compile(r"\breinforc\w*|\bstrengthen\w*|\b(?:confirm|support)s? the (?:\w+ )?call\b",
                   re.IGNORECASE)


# How a program stands against the call is for code to say (`Book.against_call`), by whose reference markers drive it.
_FITS = re.compile(r"\bconcordant\b|\bbona fide\b|\bgenuine (?:\w+ ){0,2}(?:signal|program)\w*|\bcanonical to (?!.*\bnot\b)|"
                   r"\bconsistent with an?\b", re.IGNORECASE)
_SAYS_SO = re.compile(r"\bnot\b|\brather than\b|\bcross-lineage\b|\binfiltrat\w*|\badmixture\b", re.IGNORECASE)


def checked(note: dict, p: Any, stands: str) -> dict:
    """A pathway note as its row may show it. {} where the program was not found here. A sentence that finds a fit is cut,
    because the row says that itself. The grounded fallback, without a citation, where nothing is left, where the prose
    lifts the call, names driving genes that the row does not have, or says nothing of the tension that the row states.
    A sentence kept with the passage it rests on says what a paper found, not how the program stands, so it may stay."""
    if p.measured_state is not MeasuredState.OBSERVED:
        return {}
    said = str(note.get("summary") or "")
    kept = " ".join(x for x in re.split(r"(?<=[.!?])\s+", said) if not _FITS.search(x) or _LIFT.search(x))
    gone = [g for g in note.get("leading_edge") or () if g not in p.leading_edge and re.search(rf"\b{re.escape(g)}\b", kept)]
    quoted = (note.get("citation") or {}).get("quote")
    if not kept or _LIFT.search(kept) or gone or stands == "in tension" and not quoted and not _SAYS_SO.search(kept):
        kept = _pathway_fallback(p.gene_set, str(note.get("cell_type") or ""), list(p.leading_edge))
        return {**note, "summary": kept, "pmid": None, "citation": None}
    return note if kept == said else {**note, "summary": kept}


def _tissue() -> str:
    """The study's tissue as its manifest states it; never a constant."""
    return cfg.current_study().tissue or "this tissue"


def _fallback_summary(cell_type: str, markers: list[str]) -> str:
    """A clean deterministic TWO-sentence description when the model's text is unusable.

    Grounded projection only: the cell type (from the key) and its driving markers
    (from jazzPanda). No invented biology — safe under the confident floor.
    """
    ct = cell_type.replace("_", " ")
    drv = ", ".join(markers[:3])
    where = _tissue()
    return (f"{ct} cells identified in {where}. Key markers: {drv}."
            if drv else f"{ct} cells identified in {where}.")


def _cited(resp: Any, names: Callable[[str], Any]) -> Any:
    """The paper that the answer itself names, where this run looked it up and its title or abstract names the subject.
    Never simply the first hit of the search: it may be about something else."""
    said = _PMID.findall(resp.text)
    return next((c for c in resp.citations if c.pmid in said and names(f"{c.title} {c.abstract}")), None)


def _resolve_note(
    model_text: str,
    cite: Any,
    fallback_summary: str,
    max_words: int = _MAX_WORDS,
    max_sentences: int = 1,
):
    """Turn the model's answer + the paper it cites (``_cited``) into (summary, pmid, citation, used_fallback).

    If the model's text is unusable (empty, meta-commentary or a restated statistic), use the
    deterministic fallback AND DROP the citation: a PMID is kept only on the model's
    own prose. ``max_words``/``max_sentences`` cap the summary length.
    """
    summary = _shorten(model_text, max_words, max_sentences)
    used_fallback = (not summary) or _looks_meta(summary) or bool(_STAT.search(summary))
    if used_fallback:
        summary = fallback_summary
    if used_fallback or _THIN.search(summary):
        cite = None                                 # a paper never stands under "the literature is thin"
    citation = (
        {"pmid": cite.pmid, "title": cite.title, "authors": cite.authors, "year": cite.year}
        if cite
        else None
    )
    return summary, (cite.pmid if cite else None), citation, used_fallback


def _query(cell_type: str, markers: list[str]) -> str:
    ct = cell_type.replace("_", " ")
    drv = ", ".join(markers[:3])
    return (
        f"In TWO short sentences (about 34 words total), describe what a {ct} cell is "
        f"in {_tissue()} and its role, and what its key markers such as {drv} "
        f"indicate. Write plain factual prose about the CELL TYPE itself; you MAY name "
        f"marker genes. Do NOT mention glm, pearson, any statistic, the cluster id, the "
        f"confidence, or whether literature exists; never write about the search or the "
        f"connector. If you find a paper on this cell type, fetch it and cite it after the "
        f"sentences as PMID:number; if not, give the sentences anyway with no citation."
    )


def _load(out_path: Path) -> dict[str, Any]:
    if out_path.exists():
        try:
            return json.loads(out_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save(out_path: Path, notes: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _corpus(dataset_id: str) -> Any:
    """The study's built corpus, or None when it has none (the harness then runs)."""
    from panoscope.corpus.store import CorpusUnavailable, held

    try:
        return held(dataset_id)
    except CorpusUnavailable:
        return None


def _ask(what: str, query: str, **on: Any) -> Any:
    """The model's reply, or None when this one failed, so the rest are still asked. The study's spending limit ends the
    step: every later call would end there too, and what was written so far is saved."""
    try:
        return agent_loop.chat(query, **on)
    except Exception as exc:  # noqa: BLE001 - keep going; save what we have
        from panoscope.agents.models import OverBudget

        if isinstance(exc, OverBudget):
            raise
        print(f"  ERROR {what}: {exc}", flush=True)
        return None


def run_celltype_notes(
    dataset_id: str | None = None, root: Optional[Path] = None
) -> dict[str, Any]:
    """Generate (resumable) one cited cell-type note per cluster into the tree."""
    dataset_id = dataset_id or cfg.DATASET_ID
    corpus = _corpus(dataset_id)
    out_path = paths.notes_json(dataset_id, "celltype_notes.json", root,
                                write=corpus is not None)
    if corpus is not None:
        from panoscope.corpus import cards

        notes = {}
        for cluster in cfg.CLUSTER_ORDER:
            ct = v1_verdicts.verdict_for(cluster).cell_type
            if ct == NOT_YET_CALLED:      # no cell type yet, so no key to read a card for
                continue
            notes[cluster] = {"cluster": cluster, "cell_type": ct,
                              **cards.note(cards.cell_type_card(corpus, ct), corpus)}
        _save(out_path, notes)
        return notes
    notes, book = _load(out_path), Book(cfg.current_study())

    for cluster in cfg.CLUSTER_ORDER:
        if cluster in notes and notes[cluster].get("summary"):
            continue
        verdict = v1_verdicts.verdict_for(cluster)
        resp = _ask(cluster, _query(verdict.cell_type, list(verdict.key_markers)), cluster=cluster)
        if resp is None:
            continue
        cite = _cited(resp, lambda text: verdict.cell_type in kinds_in(text, book))
        fb = _fallback_summary(verdict.cell_type, list(verdict.key_markers))
        summary, pmid, citation, _ = _resolve_note(resp.text, cite, fb,
                                                   max_words=36, max_sentences=2)
        notes[cluster] = {
            "cluster": cluster,
            "cell_type": verdict.cell_type,
            "summary": summary,
            "pmid": pmid,
            "citation": citation,
            "verify": bool(resp.verify),
        }
        _save(out_path, notes)
        print(f"  {cluster} {verdict.cell_type}: PMID {notes[cluster]['pmid'] or 'no-cite'}", flush=True)

    _save(out_path, notes)
    return notes


# --------------------------------------------------------------------------- #
# Per-marker biology notes (Output 4) — the skill reading each gene's evidence.
# --------------------------------------------------------------------------- #
def _gene_fallback(gene: str, cell_type: str, is_canonical: bool) -> str:
    """Clean deterministic note when the model's text is unusable: what the method and the reference say, no more."""
    ct = cell_type.replace("_", " ")
    return f"{gene} marks this cluster and is a reference marker for {ct}." if is_canonical else \
        f"{gene} marks this cluster. It is not a reference marker for {ct}."


def _gene_query(gene: str, cell_type: str, cluster: str, ev: Any) -> str:
    """The skill's Output-4 note for THIS gene, grounded in its Tier-A evidence.

    The skill itself is in the agent's system prompt; here we keep the ASK concise
    (a chatty "apply Output 4" instruction makes the model narrate its citation
    choice instead of writing the note) and inject only the one evidence-driven
    caveat the skill's specificity rule needs, when the numbers warrant it.
    """
    ct = cell_type.replace("_", " ")
    caveat = ""
    if "localizes better with another cluster" in ev.caveats:
        caveat = (
            f" Because jazzPanda shows {gene}'s transcripts localize better with "
            f"another cluster here, add a brief specificity caveat that it also marks "
            f"another lineage."
        )
    elif "spatial pattern not unique" in ev.caveats:
        caveat = f" Add a brief caveat that {gene}'s spatial pattern is not unique."
    return (
        f"In 16 words or fewer, state {gene}'s core biological role and its relevance "
        f"to {ct} identity.{caveat} Reply with ONLY the biology clause: do not mention "
        f"the literature search, the citation, or your reasoning, no preamble, no "
        f"statistics, no em dash. Then cite exactly one PubMed paper that you fetched "
        f"and that names {gene}, as PMID:number."
    )


def run_gene_notes(
    dataset_id: str | None = None, root: Optional[Path] = None
) -> dict[str, Any]:
    """Generate (resumable) a skill-grounded biology note for EVERY assigned marker.

    Iterates each cluster's Tier-A evidence from ``pipeline.v1_verdicts`` (the table's
    own projection) and asks the agent for the Output-4 note per gene. One real live
    PMID or none; deterministic role-only fallback when the model's text is unusable.
    """
    dataset_id = dataset_id or cfg.DATASET_ID
    corpus = _corpus(dataset_id)
    out_path = paths.notes_json(dataset_id, "gene_notes.json", root, write=corpus is not None)
    notes, book = {} if corpus is not None else _load(out_path), Book(cfg.current_study())

    for cluster in cfg.CLUSTER_ORDER:
        verdict = v1_verdicts.verdict_for(cluster)
        if corpus is not None and verdict.cell_type == NOT_YET_CALLED:
            continue                      # no cell type yet, so no key to read a card for
        notes.setdefault(cluster, {})
        for ev in verdict.evidence:
            gene = ev.gene
            if gene in notes[cluster] and notes[cluster][gene].get("summary"):
                continue
            if corpus is not None:
                from panoscope.corpus import cards

                lit = cards.note(cards.card(corpus, gene, verdict.cell_type), corpus)
            else:
                resp = _ask(f"{cluster}/{gene}", _gene_query(gene, verdict.cell_type, cluster, ev), cluster=cluster)
                if resp is None:
                    continue
                cite = _cited(resp, lambda text: gene in genes_in(text, book).values())
                fb = _gene_fallback(gene, verdict.cell_type, ev.is_canonical)
                summary, pmid, citation, _ = _resolve_note(resp.text, cite, fb)
                lit = {"summary": summary, "pmid": pmid, "citation": citation,
                       "verify": bool(resp.verify)}
            notes[cluster][gene] = {
                "gene": gene,
                "cluster": cluster,
                "cell_type": verdict.cell_type,
                # Tier A — the skill's per-gene evaluation (jazzPanda + panel).
                "glm_coef": ev.glm_coef,
                "pearson": ev.pearson,
                "max_gc_corr": ev.max_gc_corr,
                "max_gg_corr": ev.max_gg_corr,
                "within_cluster_pctile": ev.within_cluster_pctile,
                "is_canonical": ev.is_canonical,
                "is_on_panel": ev.is_on_panel,
                "role": ev.role,
                "caveats": list(ev.caveats),
                # Tier B — the corpus card, else the Output-4 note (live-cited).
                **lit,
                "caveat_flagged": "localizes better with another cluster" in ev.caveats,
            }
            _save(out_path, notes)
            pm = notes[cluster][gene]["pmid"] or "no-cite"
            print(f"  {cluster}/{gene}: PMID {pm}", flush=True)

    _save(out_path, notes)
    return notes


# --------------------------------------------------------------------------- #
# Per-pathway biology notes (enrichment Output 1) — the enrichment-interpretation skill
# reading each enriched program's evidence. LIVE, one real PMID or none.
# --------------------------------------------------------------------------- #


def _pathway_fallback(gene_set: str, cell_type: str, leading_edge: list[str]) -> str:
    """Clean deterministic note when the model's text is unusable (grounded only)."""
    drv = ", ".join(leading_edge[:3])
    base = f"{pretty_set(gene_set)} program in {cell_type.replace('_', ' ')}"
    return f"{base}; driving genes {drv}." if drv else f"{base}."


def _pathway_query(gene_set: str, cell_type: str, leading_edge: list[str], stands: str) -> str:
    """The enrichment Output-1 note for THIS program in THIS cluster, grounded in
    its leading-edge genes. Concise ASK (the enrichment skill is in the system
    prompt); code says how it ``stands`` against the call, and the note may not say otherwise."""
    ct = cell_type.replace("_", " ")
    le = ", ".join(leading_edge[:6])
    return (
        f"For the {pretty_set(gene_set)} program enriched in this {ct} cluster "
        f"(driving genes: {le}), in two short sentences (35 words or fewer total) state "
        f"what this program is and what its driving genes do here. Fixed rules have already compared it "
        f"with the cell type: {stands} Do not contradict that, and do not say yourself that it fits. If it is "
        f"in tension, say briefly it likely reflects infiltration or shared genes, not a "
        f"re-typing. Reply with ONLY the biology sentences: no preamble, no statistics, "
        f"no panel/coverage mention, no em dash. Then cite exactly one PubMed paper that you "
        f"fetched and that names the program or one of these genes, as PMID:number."
    )


def run_pathway_notes(
    dataset_id: str | None = None, root: Optional[Path] = None
) -> dict[str, Any]:
    """Generate (resumable) a skill-grounded biology note for EVERY surfaced program.

    Iterates each cluster's enriched + suggestive pathways; for each asks the agent
    (carrying the enrichment-interpretation SKILL) for the Output-1 note grounded in that
    program's leading-edge genes, then records the evaluation fields alongside it.
    Confident floor: one real live PMID or none; deterministic fallback when unusable.
    """
    dataset_id = dataset_id or cfg.DATASET_ID
    out_path = paths.pathway_notes_json(dataset_id, root)
    notes = _load(out_path)
    book = Book(cfg.current_study())

    for cluster in cfg.CLUSTER_ORDER:
        ce = agent_enrichment.load_or_compute(cluster)
        notes.setdefault(cluster, {})
        for p in (*ce.enriched, *ce.suggestive):
            if p.gene_set in notes[cluster] and notes[cluster][p.gene_set].get("summary"):
                continue
            le = list(p.leading_edge)
            how, why = book.against_call(ce.cell_type, p)
            resp = _ask(f"{cluster}/{p.gene_set}", _pathway_query(p.gene_set, ce.cell_type, le, why), cluster=cluster,
                        skill="enrichment-interpretation")
            if resp is None:
                continue
            cite = _cited(resp, lambda text: p.gene_set in book.programs_in(text) or {*le} & {*genes_in(text, book).values()})
            fb = _pathway_fallback(p.gene_set, ce.cell_type, le)
            summary, pmid, citation, _ = _resolve_note(
                resp.text, cite, fb, max_words=42, max_sentences=2
            )
            notes[cluster][p.gene_set] = note = checked({
                "gene_set": p.gene_set,
                "cluster": cluster,
                "cell_type": ce.cell_type,
                # Tier A — the enrichment evidence (from the record).
                "tier": p.tier,
                "score": p.score,
                "q_value": p.q_value,
                "panel_hits": p.panel_hits,
                "set_size_full": p.set_size_full,
                "n_leading_edge": p.n_leading_edge,
                "leading_edge": le,
                # Tier B — the Output-1 biology note (live-cited).
                "summary": summary,
                "pmid": pmid,
                "citation": citation,
                "verify": p.tier == "suggestive",
            }, p, how)
            _save(out_path, notes)
            print(f"  {cluster}/{pretty_set(p.gene_set)}: PMID {note['pmid'] or 'no-cite'}",
                  flush=True)

    _save(out_path, notes)
    return notes


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate skill-grounded notes (live).")
    ap.add_argument("--dataset", default=cfg.DATASET_ID)
    ap.add_argument("--celltype", action="store_true", help="cell-type notes")
    ap.add_argument("--genes", action="store_true", help="per-marker biology notes")
    ap.add_argument("--pathways", action="store_true", help="per-pathway enrichment notes")
    args = ap.parse_args()
    if not args.celltype and not args.genes and not args.pathways:
        args.celltype = args.genes = True  # default: the marker notes
    if args.celltype:
        ct = run_celltype_notes(args.dataset)
        print(f"[notes] {len(ct)} cell-type notes ({sum(1 for v in ct.values() if v.get('pmid'))} cited)")
    if args.genes:
        gn = run_gene_notes(args.dataset)
        n = sum(len(v) for v in gn.values())
        c = sum(1 for v in gn.values() for x in v.values() if x.get("pmid"))
        print(f"[notes] {n} gene notes ({c} cited)")
    if args.pathways:
        pn = run_pathway_notes(args.dataset)
        n = sum(len(v) for v in pn.values())
        c = sum(1 for v in pn.values() for x in v.values() if x.get("pmid"))
        print(f"[notes] {n} pathway notes ({c} cited)")
