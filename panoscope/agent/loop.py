"""The older tool-use loop, which only the build still calls.

It proposes a cell type for each cluster of a study that came without labels
(``pipeline/stages/annotate.py``), and writes the cited notes of a study without collected
papers (``pipeline/stages/notes.py``). The biologist talks to the agents of
``panoscope/agents``, run by ``cases/session.py``.

* Every candidate answer passes :class:`agent.grounding_check.GroundingChecker` in
  :meth:`PanoscopeAgent._finalize`. One that fails is repaired once, then replaced by a
  deterministic answer from :func:`agent.fallback.match`.
* A failed, slow or missing model or literature call gives that deterministic answer too,
  never an exception. Only a spent limit is raised, so that whoever asked is told.
* A statistic comes only from :mod:`agent.tools`, and a PMID only from the live connector,
  which :meth:`agent.mcp_client.PubMedMCP.verify_pmid` checks again.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from panoscope.agent import config as cfg
from panoscope.agent import fallback as fb
from panoscope.agent import profile as agent_profile
from panoscope.agent import tools as agent_tools
# Same-package cache helper: keys a zero-arg reader on the CURRENT study instead of
# on the empty tuple. Imported rather than copied so there is one such decorator.
from panoscope.agent.data import _per_study
from panoscope.agent.grounding_check import GroundingChecker
from panoscope.agent.types import (
    AgentResponse,
    Citation,
    GroundingSidecar,
    NoteDraft,
    Source,
    Tension,
)
from panoscope.claims import notes as notes_claims
from panoscope.corpus.store import Resolution

# python-dotenv: load ANTHROPIC_API_KEY (+ NCBI creds for the MCP client) from
# .env so the loop authenticates without the caller wiring env vars by hand.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv
except Exception:  # pragma: no cover

    def load_dotenv(*_a: Any, **_k: Any) -> bool:  # type: ignore[misc]
        return False


# The Anthropic SDK. Guarded so importing this module never hard-crashes on a
# machine without the SDK — the loop simply always uses the fallback path then.
try:
    import anthropic

    _ANTHROPIC_IMPORTED = True
except Exception:  # pragma: no cover - environment without anthropic SDK
    anthropic = None  # type: ignore[assignment]
    _ANTHROPIC_IMPORTED = False


# --------------------------------------------------------------------------- #
# Loop constants (mirrors BLUEPRINT §5 guards)
# --------------------------------------------------------------------------- #
MAX_TOOL_ROUNDS: int = getattr(cfg, "MAX_TOOL_ROUNDS", 6)
AGENT_TIMEOUT_S: float = float(getattr(cfg, "AGENT_TIMEOUT_S", 25))
_MAX_TOKENS: int = 2048
# One extra model round is allowed to REPAIR an answer that failed the floor.
_MAX_REPAIRS: int = 1

# Package-relative: these moved under panoscope/ in the package move, and the
# old PROJECT_ROOT/"skills" never resolved -- _skill_text() swallows the error,
# so the SKILL contract was silently absent from every system prompt.
_SKILLS_DIR: Path = Path(__file__).resolve().parents[1] / "skills"
_DEFAULT_SKILL: str = "marker-interpretation"


# --------------------------------------------------------------------------- #
# System prompt assembly (skill + confident-floor contract + cluster context)
# --------------------------------------------------------------------------- #
_GROUNDING_CONTRACT = """
# CONFIDENT-FLOOR CONTRACT (you MUST obey this)

You are Panoscope's interpretation agent for a wet-lab biologist. jazzPanda is
the engine; you are the interpretation layer. You never run jazzPanda live.

1. NEVER fabricate. Every marker, number, and confidence value you state must
   come from a tool result in THIS conversation:
   - jazzPanda numbers (glm_coef, pearson, max_gg_corr, max_gc_corr) come ONLY
     from `marker_lookup`. Never state a statistic you did not read from a tool.
   - Panel membership comes ONLY from `panel_lookup`.
2. PANEL-ABSENCE RULE. Before down-weighting a missing canonical marker, call
   `panel_lookup`. If a gene is off-panel it was NEVER measured — say "not
   measured", never "not expressed", and never treat its absence as evidence
   against a cell type.
3. CITE EVERYTHING, REAL ONLY. Every interpretive (literature) claim must carry a
   real PMID fetched live via `literature_search` / `literature_fetch`. NEVER
   write a PMID from memory. If a lookup returns nothing, say the literature is
   thin — do not invent a reference. A fabricated citation is the worst possible
   failure.
4. MEMORY IS SCOPED, TYPED, AND CITED. In-scope lab notes are given to you above;
   cite any note you use as [note:<id>] and show its tension (never use one
   silently). When the biologist ASSERTS a judgment that diverges from, sharpens, or
   scopes the grounded default, PROPOSE a note with `memory_draft` (never persist on
   your own): classify it into ONE note_type and infer its anchor — a cell-type
   override (set subject_cell_type to the biologist's NEW call, and infer
   subject_lineage + subject_category for that new call, e.g. CAF → Stromal); a
   marker_reinterpretation (what one marker means here, call unchanged →
   subject_markers=[gene]); a program_reinterpretation (an enriched program re-read
   as co-infiltration → subject_gene_sets=[HALLMARK set]); a marker_convention (a
   panel/tissue trust rule about a marker, scope dataset|lab → subject_markers=[gene]);
   a validation (own IHC/flow → basis=own_validation); a confidence_adjustment (their
   confidence stance — NEVER change a number, it is an overlay); an exclude (a
   doublet/artifact cluster); or a cross_cluster note (two+ clusters are one →
   scope=dataset, subject_clusters=[ids]). It cross-checks the claim against the
   literature and the biologist confirms scope/basis before it is saved. `memory_draft`
   ALREADY cross-checks the literature for you: on an override/record assertion, call
   `memory_draft` DIRECTLY and do NOT run a separate `literature_search`/`literature_fetch`
   or `discriminate_call` for the same claim (that only makes the note slow; the tool
   has it). Do NOT draft for questions, acknowledgements, view commands, or mid-thought
   hedges. You MUST actually CALL the `memory_draft` tool — that is what shows the confirm
   card; never just say "drafting the note" without calling it. Then, in ONE short
   sentence, tell them to confirm scope/basis below; keep the disagreement visible, never
   a bare acknowledgement.
5. WHEN UNSURE, say "re-check this" — do not guess to seem helpful. The verify
   flag is set by the rubric, never by you.
6. TEST A RIVAL CELL TYPE AUTOMATICALLY. When the biologist proposes, hints at, or
   asks about a DIFFERENT cell type for the cluster (e.g. "could this be X?", "I
   think it's more like X", "isn't this X?", "might be a Y"), CALL `discriminate_call`
   with that alternative and give the grounded comparison: which markers support the
   current call HERE (with numbers), which cluster the alternative's on-panel markers mark
   (measured — they argue for or against), and which could not be used (they
   cannot settle it). Then state which the measured markers favor. A tentative hypothesis
   is a comparison only (do NOT draft a note); a FIRM assertion of a new call is also a
   memory_draft per rule 4.
7. PLAIN CHAT PROSE. This is a conversation, not a document: reply in a few short
   sentences. NEVER use markdown headings (#), tables, or bullet lists. Every point
   names a gene and its number; state the confidence and the caveat. No hype, short
   over long — two or three sentences beats a formatted write-up.

Inline conventions: cite literature as `PMID:xxxxxxx` and notes as `[note:id]`.
Only state a jazzPanda number in the exact form the tool returned it (you may
round to two decimals). Do not state a statistic for an off-panel gene — its
absence is not a number.
""".strip()


def _skill_text(skill: str = _DEFAULT_SKILL) -> str:
    """Load a skill's SKILL.md (cached per skill). Empty string if missing.

    ``skill`` names a directory under ``skills/`` (e.g. "marker-interpretation" for the
    marker workflow, "enrichment-interpretation" for the pathway workflow), so the agent
    carries the right interpretation contract for each workflow.
    """
    path = _SKILLS_DIR / skill / "SKILL.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        # Loud, not fatal: a missing SKILL.md drops the contract from every prompt.
        print(f"[loop] skill contract MISSING: {path} ({exc}) — prompts run without it")
        return ""


def _global_interpretation_lines() -> str:
    """One grounded line per cluster: cell type + confidence + verify + drivers.

    Injected every turn so relational questions stay coherent. Bands come from
    ``pipeline.v1_verdicts`` (the same projection as the table). Not cached: an
    override arrives at runtime. A build failure degrades to an explicit "NO
    VERDICT" line, never to an implied band.
    """
    from panoscope.pipeline import v1_verdicts

    try:
        built = v1_verdicts.verdicts()
    except Exception as exc:  # pragma: no cover - loud, but never raises into chat
        print(f"[loop] verdict build FAILED ({exc}) — prompts run without bands")
        built = {}

    lines: list[str] = []
    for c in cfg.CLUSTER_ORDER:
        v = built.get(c)
        if v is None:
            meta = cfg.CLUSTER_KEY.get(c, {})
            lines.append(
                f"  {c}: {meta.get('cell_type', '?')} — NO VERDICT (the "
                f"interpretation did not build; do not state a confidence for this "
                f"cluster)"
            )
            continue
        flag = "  [VERIFY — re-check]" if v.verify else ""
        drivers = ", ".join(v.key_markers[:3])
        band = (f"{v.confidence} confidence" if v.confidence
                else "NO BAND (no label to assess; state no confidence)")
        lines.append(
            f"  {c}: {_called(c, v.cell_type)} — {band}{flag}"
            f" (drivers: {drivers})"
        )
    return "\n".join(lines)


def _called(cluster: str, computed: str) -> str:
    """The call to STATE for a cluster, with an override's tension visible.

    The biologist's call leads, the computed one stays beside it. Only the LABEL
    moves; band, drivers and numbers are the computed ones.
    """
    from panoscope.agent import compose

    try:
        call = compose.override_call(cluster)
    except Exception:  # noqa: BLE001 - a bad note never breaks prompt assembly
        return computed
    if not call or call == computed:
        return computed
    return f"{call} (the biologist's call; computed {computed})"


def _inscope_notes_block(cluster: Optional[str]) -> str:
    """The lab notes IN SCOPE for ``cluster``, injected on EVERY turn.

    Recall must not depend on the model remembering to call ``memory_read``: an
    override the lab saved is surfaced here every turn so it is never silently
    forgotten. The agent MUST still honor and cite each note as ``[note:id]`` and
    show its tension (a note may not be used silently). Read FRESH (notes mutate
    on save) from the same base dir the memory tools write to. Never raises; empty
    string when there are none.
    """
    if not cluster or cluster not in cfg.KNOWN_CLUSTERS:
        return ""
    try:
        from panoscope.agent import memory
        from panoscope.knowledge.applies import Here

        notes = memory.apply_notes(cluster, base_dir=agent_tools.memory_base_dir())
        here = Here(cfg.DATASET_ID, agent_tools.memory_base_dir())
    except Exception:  # pragma: no cover - notes are best-effort context
        return ""
    if not notes:
        return ""

    lines: list[str] = []
    for n in notes:
        t = n.tension
        # Three states, never two: claims.notes.lookup_state derives them from
        # looked_up_at precisely because the stored `thin` flag is not trustworthy.
        # "searched and found nothing" is a finding; "never searched" says nothing.
        state = notes_claims.lookup_state(t)
        if state is Resolution.RESOLVED:
            tension = f"agree {len(t.agree)} / dissent {len(t.dissent)}"
        elif state is Resolution.NOT_FOUND:
            tension = "searched, literature thin"
        else:
            tension = "no lookup completed — says nothing about the literature"
        scope_txt = (
            f"cluster {n.scope_ref.cluster}" if n.scope == "cluster" else n.scope
        )
        lines.append(
            f"  [note:{n.id}] ({scope_txt}, basis={n.basis}, {n.status}) "
            f"{n.claim}  <{'; '.join(x for x in (tension, here.differs(n)) if x)}>"
        )
    return (
        "\n\n# IN-SCOPE LAB NOTES (the lab's own calls — you MUST honor these and "
        "cite each as [note:id] when you use it, showing its tension; a note may "
        "not be used silently)\n" + "\n".join(lines)
    )


def _cluster_context(cluster: Optional[str]) -> str:
    """Grounded context block: GLOBAL interpretation + active cluster + lab notes.

    The global block (every cluster's call, confidence, verify, drivers) and the
    in-scope lab notes are always present, so the agent's knowledge of the whole
    annotation AND of the lab's own overrides is independent of the per-cluster
    conversation history it is given.
    """
    header = (
        "# GLOBAL INTERPRETATION (authoritative — every cluster's call; do not "
        "restate a number you have not read from a tool, but you MAY use these "
        "calls and confidence bands to reason relationally and stay consistent)\n"
        + _global_interpretation_lines()
    )
    if cluster and cluster in cfg.KNOWN_CLUSTERS:
        meta = cfg.CLUSTER_KEY[cluster]
        active = (
            f"\n\n# ACTIVE CLUSTER: {cluster} — "
            f"{_called(cluster, meta['cell_type'])} "
            f"({meta['category']} / {meta['lineage']}). "
            f"Answer about {cluster} unless the biologist names another."
        )
    else:
        active = ""
    return header + active + _inscope_notes_block(cluster)


def _enrichment_context(cluster: Optional[str]) -> str:
    """Grounded per-cluster ENRICHMENT context injected for the enrichment-interpretation
    skill: the cluster's enriched (and suggestive) programs with their scores,
    panel coverage, and leading-edge genes — every number the source of truth. So
    a pathway chat is grounded in the real enrichment records, not fetched via a
    marker tool. Empty string if the cluster has no enrichment (chat still works).
    """
    if not cluster or cluster not in cfg.KNOWN_CLUSTERS:
        return ""
    try:
        from panoscope.agent import enrichment as agent_enrichment

        ce = agent_enrichment.load_or_compute(cluster)
    except Exception:  # noqa: BLE001 - no enrichment -> no context, never crash
        return ""

    lines = [
        f"# ENRICHMENT CONTEXT — cluster {cluster} ({ce.cell_type.replace('_', ' ')}), "
        "jazzPanda competitive gene-set test (MSigDB Hallmark, panel-scoped)",
        # Per-item counts, not a band: this workflow has no label space.
        f"Programs: {ce.census_line}"
        f"{' — verify (re-check)' if ce.verify else ''}.",
    ]
    if ce.enriched:
        # Panel size derived per study, never asserted.
        from panoscope.agent.enrichment import _panel_size

        try:
            n_panel = f"{_panel_size()}-gene"
        except Exception:  # noqa: BLE001 - unreadable panel: do not assert a size
            n_panel = "targeted"
        lines.append(
            f"Enriched programs (panel-scoped — K of N set genes on the {n_panel} panel):"
        )
        for p in ce.enriched:
            q = "n/a" if p.q_value is None else f"{p.q_value:.1e}"
            lines.append(
                f"- {p.gene_set}: test_statistic {p.score:.2f}, q {q}, "
                f"panel {p.genes_scored}/{p.set_size_full}, leading edge {', '.join(p.drivers)}."
            )
    if ce.suggestive:
        lines.append("Suggestive programs (below the strict bar — re-check):")
        for p in ce.suggestive:
            q = "n/a" if p.q_value is None else f"{p.q_value:.1e}"
            lines.append(f"- {p.gene_set}: q {q}, leading edge {', '.join(p.drivers)}.")
    if not ce.enriched and not ce.suggestive:
        lines.append("No program clears the enrichment gate for this cluster.")
    lines.append(
        "Discuss ONLY these programs and their leading-edge genes; every number above is "
        "the source of truth (never invent a program, score, or gene). Always state the "
        "panel-scoped caveat (K of N genes measured, not genome-wide). Flag a cross-lineage "
        "program as a tension to check, never a re-typing of the cluster. Cite real, live "
        "PubMed papers; never a PMID from memory."
    )
    return "\n".join(lines)


def _research_context() -> str:
    """Optional personalization block: the biologist's research interest, used ONLY
    to sharpen literature search. Empty string when no profile is set.

    It biases WHICH real paper the agent searches for and cites so citations are
    tissue/field-appropriate; it can never change a jazzPanda number, a marker, a
    confidence band, or a cell-type call, and never excuses a PMID from memory.
    """
    interest = agent_profile.load()
    if not interest:
        return ""
    return (
        "# BIOLOGIST RESEARCH CONTEXT (personalization for literature search ONLY)\n"
        f"The biologist studies: {interest}\n"
        "When you SEARCH or CITE the literature, prefer real papers relevant to this "
        "context so the citation is more precise and tissue-appropriate. This may "
        "influence WHICH real paper you cite; it must NEVER invent, change, or override "
        "any jazzPanda number, marker, confidence band, or cell-type call, and never "
        "justifies writing a PMID from memory."
    )


def build_system_prompt(cluster: Optional[str], skill: str = _DEFAULT_SKILL) -> str:
    """Assemble the full system prompt: skill + contract + per-cluster context.

    ``skill`` selects both the SKILL.md contract and the context: the enrichment
    skill carries the cluster's enrichment records (``_enrichment_context``); the
    marker skill carries the marker global interpretation (``_cluster_context``).
    """
    context = _enrichment_context(cluster) if skill == "enrichment-interpretation" else _cluster_context(cluster)
    parts = [
        _skill_text(skill),
        _GROUNDING_CONTRACT,
        _dataset_context(),
        _research_context(),
        context,
    ]
    return "\n\n---\n\n".join(p for p in parts if p)


@_per_study
def _dataset_context() -> str:
    """The active dataset's tissue/assay, read from its manifest, injected into every
    prompt so interpretation and literature search are tissue-aware.

    Open-ceiling context: it sharpens reasoning and which real paper is preferred; it
    can NEVER change a jazzPanda number, a marker, or a confidence band. Tissue is a
    search PREFERENCE, not a citation filter — a marker's canonical biology is often
    established in another tissue, and a real cross-tissue paper is a legitimate cite.
    Empty string if the manifest is unreadable."""
    try:
        import json

        from panoscope.pipeline import paths

        m = json.loads((paths.dataset_dir(cfg.DATASET_ID) / "manifest.json").read_text(encoding="utf-8"))
        tissue = str(m.get("tissue", "")).strip()
        platform = str(m.get("platform", "")).strip()
        label = ", ".join(p for p in (tissue, platform) if p)
    except Exception:  # noqa: BLE001 - no manifest just means no tissue block
        return ""
    if not label:
        return ""
    return (
        "# DATASET CONTEXT (tissue-aware; a search preference, NOT a citation filter)\n"
        f"This dataset is {label}. Reason within this tissue/assay context, and prefer a "
        "real, relevant paper FROM this tissue when one exists. But a marker's canonical "
        "biology is often established in a DIFFERENT tissue or context, and that is a "
        "legitimate citation: do NOT reject or distort a real, relevant paper just because "
        "it is not from this tissue, and NEVER invent a tissue-specific reference to fill a "
        "gap (a real cross-tissue paper always beats a fabricated on-tissue one). When a "
        "citation's tissue differs and that matters for interpretation, say so plainly. This "
        "context can NEVER change a jazzPanda number, a marker, or a confidence band."
    )


# --------------------------------------------------------------------------- #
# Literature verifier for the grounding gate (wraps the MCP client, never raises)
# --------------------------------------------------------------------------- #
def _default_literature_verifier(ident: str) -> bool:
    """Resolve a PMID through the live MCP connector. False on any failure.

    Wired into :class:`GroundingChecker` so a fabricated PMID fails closed. Only
    numeric PMIDs are checkable here; a DOI (rare in this app) cannot be resolved
    by the PubMed fetch tool, so it fails closed too — the agent is instructed to
    cite PMIDs, not DOIs.
    """
    pid = str(ident or "").strip()
    if pid.upper().startswith("PMC"):          # a PMCID resolves through Europe PMC
        try:
            from panoscope.corpus.exchange import resolve_id

            return resolve_id(f"pmcid:{pid.upper()}", "") is not None
        except Exception:  # pragma: no cover - never raise into the gate
            return False
    if not pid.isdigit():
        return False
    try:
        from panoscope.agent import mcp_client

        client = mcp_client.get_mcp_client()
        if not client.available:
            return False
        return bool(client.verify_pmid(pid))
    except Exception:  # pragma: no cover - never raise into the gate
        return False


# --------------------------------------------------------------------------- #
# Rebuild a NoteDraft from a memory_draft tool payload
# --------------------------------------------------------------------------- #
def _cite_from_dict(d: dict[str, Any]) -> Citation:
    """Rebuild a real Citation from a draft-payload tension entry."""
    year = d.get("year")
    return Citation(
        pmid=str(d.get("pmid", "")),
        title=str(d.get("title", "")),
        authors=str(d.get("authors", "")),
        year=int(year) if str(year).isdigit() else 0,
        journal=str(d.get("journal", "")),
        stance=str(d.get("stance", "agree")),
        is_real=True,
    )


def _draft_from_payload(data: Any) -> Optional[NoteDraft]:
    """Reconstruct a :class:`NoteDraft` from a ``memory_draft`` envelope's data.

    Returns None if the payload is malformed (the turn simply carries no draft).
    """
    if not isinstance(data, dict) or not data.get("claim"):
        return None
    t = data.get("tension") or {}
    tension = Tension(
        agree=tuple(_cite_from_dict(c) for c in t.get("agree", ()) if isinstance(c, dict)),
        dissent=tuple(_cite_from_dict(c) for c in t.get("dissent", ()) if isinstance(c, dict)),
        thin=bool(t.get("thin", True)),
        query=str(t.get("query", "")),
        # Carried across the tool envelope. Default "" so an envelope written
        # before this field still means not-looked-up (fail-closed).
        looked_up_at=str(t.get("looked_up_at", "")),
        papers=str(t.get("papers", "")),
    )
    return NoteDraft(
        claim=str(data["claim"]),
        scope=data.get("scope", "cluster"),
        basis=data.get("basis", "own_validation"),
        status=data.get("status", "firm"),
        cluster=data.get("cluster"),
        subject_cell_type=data.get("subject_cell_type"),
        subject_markers=tuple(data.get("subject_markers") or ()),
        tension=tension,
        dataset=str(data.get("dataset", cfg.DATASET_ID)),
        type=data.get("type", "celltype_override"),
        subject_gene_sets=tuple(data.get("subject_gene_sets") or ()),
        subject_clusters=tuple(data.get("subject_clusters") or ()),
        subject_lineage=str(data.get("subject_lineage", "")),
        subject_category=str(data.get("subject_category", "")),
    )


# --------------------------------------------------------------------------- #
# Sidecar / source accumulation from tool results
# --------------------------------------------------------------------------- #
class _Ledger:
    """Accumulates the grounded facts a turn actually used, from tool results.

    Every tool the model calls returns the uniform envelope; the ledger reads the
    ``data``/``sources`` off each success envelope and records exactly the
    numbers, markers, PMIDs, notes, and Source chips that flowed back. The
    resulting :class:`GroundingSidecar` is a localization aid for the checker (the
    checker still re-derives every prose number from source), and the Source chips
    are surfaced to the UI.
    """

    def __init__(self) -> None:
        self.numbers: list[tuple[str, str, float]] = []
        self.markers: list[str] = []
        self.pmids: list[str] = []
        self.notes: list[str] = []
        self.sources: list[Source] = []
        self.citations: list[Citation] = []
        self.pin_marker: Optional[str] = None
        self.note_draft: Optional[NoteDraft] = None
        self.tools_used: set[str] = set()

    # -- record one tool call's envelope ----------------------------------- #
    def record(self, tool_name: str, envelope: dict[str, Any]) -> None:
        self.tools_used.add(tool_name)  # the tool was triggered (used for UI badges)
        if not isinstance(envelope, dict) or not envelope.get("ok"):
            return
        data = envelope.get("data")
        for s in envelope.get("sources", ()):  # Source-shaped dicts
            self._record_source(s)
        if tool_name == "marker_lookup":
            self._record_markers(data)
        elif tool_name == "panel_lookup":
            self._record_panel(data)
        elif tool_name in ("literature_search", "literature_fetch"):
            self._record_literature(data)
        elif tool_name == "memory_read":
            self._record_notes(data)
        elif tool_name == "memory_draft":
            self._record_draft(data)

    def _record_source(self, s: Any) -> None:
        if not isinstance(s, dict):
            return
        kind = s.get("kind")
        if kind not in ("jz", "panel", "lit", "mem"):
            return
        self.sources.append(
            Source(
                kind=kind,
                ref=str(s.get("ref", "")),
                value=s.get("value"),
                detail=str(s.get("detail", "")),
            )
        )

    def _record_one_marker(self, m: dict[str, Any]) -> None:
        gene = str(m.get("gene", "")).upper()
        if not gene:
            return
        self.markers.append(gene)
        for stat in ("glm_coef", "pearson", "max_gg_corr", "max_gc_corr"):
            if stat in m and m[stat] is not None:
                try:
                    self.numbers.append((gene, stat, float(m[stat])))
                except (TypeError, ValueError):
                    continue
        if self.pin_marker is None:
            self.pin_marker = gene

    def _record_markers(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        if isinstance(data.get("markers"), list):
            for m in data["markers"]:
                if isinstance(m, dict):
                    self._record_one_marker(m)
        elif isinstance(data.get("marker"), dict):
            self._record_one_marker(data["marker"])

    def _record_panel(self, data: Any) -> None:
        if isinstance(data, dict) and data.get("gene"):
            # A panel gene is a legitimate token to name (absence rule); it carries
            # no jazzPanda number, so it goes in markers-mentioned only.
            self.markers.append(str(data["gene"]).upper())

    def _record_literature(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        recs = data.get("results") or data.get("articles") or ()
        for r in recs:
            if not isinstance(r, dict):
                continue
            pmid = str(r.get("pmid", "")).strip()
            if not pmid:
                continue
            self.pmids.append(pmid)
            self.citations.append(agent_tools._citation_from_mcp(r))

    def _record_notes(self, data: Any) -> None:
        if isinstance(data, dict) and isinstance(data.get("notes"), list):
            for n in data["notes"]:
                if isinstance(n, dict) and n.get("id"):
                    self.notes.append(str(n["id"]))

    def _record_draft(self, data: Any) -> None:
        """Capture a proposed (unsaved) note + its tension citations.

        The draft becomes ``AgentResponse.note_draft`` (the UI renders the confirm
        card). Its real agree/dissent PMIDs are recorded like any literature cite
        so the grounding gate accepts the override prose and the UI can link them.
        """
        draft = _draft_from_payload(data)
        if draft is None:
            return
        self.note_draft = draft
        for c in draft.tension.agree + draft.tension.dissent:
            if c.pmid:
                self.pmids.append(c.pmid)
                self.citations.append(c)

    # -- finalize ---------------------------------------------------------- #
    def sidecar(self) -> GroundingSidecar:
        return GroundingSidecar(
            numbers=tuple(dict.fromkeys(self.numbers)),
            markers=tuple(dict.fromkeys(self.markers)),
            pmids=tuple(dict.fromkeys(self.pmids)),
            notes_used=tuple(dict.fromkeys(self.notes)),
        )

    def source_chips(self) -> tuple[Source, ...]:
        # De-dup on the (kind, ref, value) identity, preserving order (first wins).
        d: dict[tuple[str, str, Optional[str]], Source] = {}
        for s in self.sources:
            d.setdefault((s.kind, s.ref, s.value), s)
        return tuple(d.values())

    def citation_tuple(self) -> tuple[Citation, ...]:
        d: dict[str, Citation] = {}
        for c in self.citations:                        # a paper that was fetched replaces the bare hit of the search
            if c.pmid not in d or c.abstract and not d[c.pmid].abstract:
                d[c.pmid] = c
        return tuple(d.values())


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #
class PanoscopeAgent:
    """The tool-use loop a biologist talks to. Never lets an ungrounded answer out.

    Parameters
    ----------
    api_key:
        Explicit key; defaults to ``ANTHROPIC_API_KEY`` from the environment/.env.
    literature_verifier:
        Callable ``(pmid)->bool`` the grounding gate uses to resolve citations.
        Defaults to the live MCP connector (fabricated PMIDs fail closed).
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        literature_verifier: Optional[Callable[[str], bool]] = None,
    ) -> None:
        load_dotenv()
        self._model = cfg.PRIMARY_MODEL
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._verifier = literature_verifier or _default_literature_verifier
        self._checker = GroundingChecker(literature_verifier=self._verifier)
        self._client: Optional[Any] = None

    # -- Anthropic client (lazy, guarded) ---------------------------------- #
    def _get_client(self) -> Optional[Any]:
        """Return a warm Anthropic client, or None if unavailable (-> fallback)."""
        if not _ANTHROPIC_IMPORTED or not self._api_key or self._api_key.startswith("sk-ant-oat"):
            return None
        if self._client is None:
            try:
                self._client = anthropic.Anthropic(api_key=self._api_key)
            except Exception:  # pragma: no cover - client construction failure
                return None
        return self._client

    # -- chat --------------------------------------------------------------- #
    def chat(
        self,
        query: str,
        cluster: Optional[str] = None,
        history: Optional[list] = None,
        skill: str = _DEFAULT_SKILL,
    ) -> AgentResponse:
        """Answer ``query`` about the active cluster. Always grounded, never raises.

        Runs the Anthropic tool-use loop, accumulates the grounded facts each tool
        returned, and finalizes through the grounding gate. On any model/connector
        failure, on an empty answer, or on a floor failure that a single repair
        cannot fix, returns a deterministic grounded fallback. An exception NEVER
        reaches the caller. ``skill`` selects the interpretation contract (marker vs
        enrichment) loaded into the system prompt.
        """
        target = cluster
        if target is None or target not in cfg.KNOWN_CLUSTERS:
            # No valid cluster context -> generic grounded fallback (never crash).
            target = target if target in cfg.KNOWN_CLUSTERS else cfg.CLUSTER_ORDER[0]
            return fb.match(query or "", target)

        client = self._get_client()
        if client is None:
            # No live model -> deterministic grounded fallback for this query.
            return fb.match(query or "", target)

        try:
            return self._run_loop(client, query or "", target, history, skill)
        except Exception as exc:  # noqa: BLE001 - the loop must never raise into the UI
            from panoscope.agents.models import OverBudget

            if isinstance(exc, OverBudget):              # every later question would end here too, so whoever asks is told
                raise
            return fb.match(query or "", target)

    # -- the model loop ----------------------------------------------------- #
    def _run_loop(
        self,
        client: Any,
        query: str,
        cluster: str,
        history: Optional[list],
        skill: str = _DEFAULT_SKILL,
    ) -> AgentResponse:
        system = build_system_prompt(cluster, skill)
        messages: list[dict[str, Any]] = list(history or [])
        messages.append({"role": "user", "content": query})

        ledger = _Ledger()
        final_text = ""

        for _round in range(MAX_TOOL_ROUNDS):
            reply = self._safe_create(client, system, messages)
            if reply is None:
                # Model call failed -> deterministic fallback.
                return fb.match(query, cluster)

            text_now, tool_uses = _split_reply(reply)
            if text_now:
                final_text = text_now

            if not tool_uses:
                break  # model produced a final answer

            # Append the assistant's tool-use turn, then run each tool.
            messages.append({"role": "assistant", "content": _reply_content(reply)})
            tool_results = self._run_tools(tool_uses, cluster, ledger)
            messages.append({"role": "user", "content": tool_results})
        else:
            # Ran out of rounds without a final text turn — ask once for a wrap-up.
            reply = self._safe_create(client, system, messages)
            if reply is not None:
                text_now, _ = _split_reply(reply)
                if text_now:
                    final_text = text_now

        return self._finalize(final_text, ledger, cluster, query, client, system,
                              messages, skill)

    def _run_tools(
        self, tool_uses: list[dict[str, Any]], cluster: str, ledger: "_Ledger"
    ) -> list[dict[str, Any]]:
        """Dispatch each requested tool, record it, and shape tool_result blocks."""
        tool_results: list[dict[str, Any]] = []
        for tu in tool_uses:
            envelope = self._safe_dispatch(tu["name"], tu["input"], cluster)
            ledger.record(tu["name"], envelope)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": json.dumps(_may_go(envelope), default=str),
                    "is_error": not envelope.get("ok", False),
                }
            )
        return tool_results

    # -- finalize + grounding gate ----------------------------------------- #
    def _finalize(
        self,
        text: str,
        ledger: _Ledger,
        cluster: str,
        query: str,
        client: Any,
        system: str,
        messages: list[dict[str, Any]],
        skill: str = _DEFAULT_SKILL,
    ) -> AgentResponse:
        """Build the AgentResponse and run the grounding floor. Repair once, else fall back.

        The sidecar the ledger built localizes the grounded facts, but the checker
        re-derives every prose number from source, so a hallucinated number that
        never came from a tool is still caught. A CRITICAL/HIGH violation triggers
        one repair round (violations fed back to the model); if the repaired answer
        still fails, the deterministic fallback is returned — never an ungrounded
        answer, never a spinner.
        """
        text = (text or "").strip()
        if not text:
            return fb.match(query, cluster)

        candidate = self._assemble(text, ledger, cluster, skill)
        result = self._checker.check(candidate.text, candidate.grounding, cluster)
        if result.ok:
            return candidate

        # One repair attempt: tell the model exactly what failed, re-run once.
        repaired = self._repair(result, ledger, cluster, query, client, system,
                                messages, skill)
        if repaired is not None:
            return repaired

        # Repair failed the floor too -> say the answer was withheld, then the
        # deterministic grounded fallback for what the study CAN answer.
        return fb.withheld(query, cluster)

    def _repair(
        self,
        result,
        ledger: _Ledger,
        cluster: str,
        query: str,
        client: Any,
        system: str,
        messages: list[dict[str, Any]],
        skill: str = _DEFAULT_SKILL,
    ) -> Optional[AgentResponse]:
        """One repair round: feed the grounding violations back, re-check once."""
        feedback = (
            "Your previous answer FAILED the confident-floor grounding check with "
            "these violations:\n"
            + result.summary()
            + "\n\nRewrite the answer so EVERY number matches a tool result exactly, "
            "every PMID is one you fetched live (no PMID from memory), and every "
            "note you cite is in scope. Only state jazzPanda numbers you read from "
            "marker_lookup. Do not state a statistic for an off-panel gene."
        )
        repair_messages = list(messages)
        repair_messages.append({"role": "user", "content": feedback})

        for _ in range(_MAX_REPAIRS):
            reply = self._safe_create(client, system, repair_messages)
            if reply is None:
                return None
            text_now, tool_uses = _split_reply(reply)
            if tool_uses:
                # Allow the model to re-pull facts during repair.
                repair_messages.append({"role": "assistant", "content": _reply_content(reply)})
                repair_messages.append(
                    {"role": "user", "content": self._run_tools(tool_uses, cluster, ledger)}
                )
                continue
            text_now = (text_now or "").strip()
            if not text_now:
                return None
            candidate = self._assemble(text_now, ledger, cluster, skill)
            if self._checker.check(candidate.text, candidate.grounding, cluster).ok:
                return candidate
            return None
        return None

    def _assemble(self, text: str, ledger: _Ledger, cluster: str,
                  skill: str = _DEFAULT_SKILL) -> AgentResponse:
        """Build the AgentResponse from the model text + the accumulated ledger."""
        # verify comes from the deterministic rubric ONLY; never from the model's prose.
        verify = _verify_default(cluster, skill)
        return AgentResponse(
            text=text,
            sources=ledger.source_chips(),
            verify=verify,
            grounding=ledger.sidecar(),
            pin_marker=ledger.pin_marker,
            citations=ledger.citation_tuple(),
            note_written=None,
            note_draft=ledger.note_draft,
            used_fallback=False,
            tools_used=tuple(sorted(ledger.tools_used)),
        )

    # -- guarded primitives (never raise) ---------------------------------- #
    def _safe_create(
        self, client: Any, system: str, messages: list[dict[str, Any]]
    ) -> Optional[Any]:
        """One Anthropic messages.create call, wrapped. None on any failure/timeout, and for a request that holds
        something which is never sent. Raises at the study's spending limit: every later call would end there too."""
        from panoscope.agents.models import Ledger, Meter, OverBudget, _leaves
        from panoscope.cases.store import cases_dir

        study = cfg.current_study()
        guard = _guard(study, study.stamp)
        meter = Meter("build", self._model, guard, Ledger(cases_dir(study.id) / "spend.jsonl"))
        system = guard.without(system)                  # it carries lab notes and the research focus
        try:
            meter.check([json.dumps(agent_tools.TOOL_SCHEMAS)], [system, *_leaves(messages)])
            reply = client.messages.create(
                model=self._model,
                max_tokens=_MAX_TOKENS,
                system=system,
                tools=agent_tools.TOOL_SCHEMAS,
                messages=messages,
                timeout=AGENT_TIMEOUT_S,
            )
        except OverBudget:
            raise
        except Exception:  # noqa: BLE001 - model failure -> caller falls back
            return None
        if u := getattr(reply, "usage", None):
            read, wrote = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
            sent = u.input_tokens + read + wrote
            meter.used({"input_tokens": sent, "output_tokens": u.output_tokens, "total_tokens": sent + u.output_tokens,
                        "input_token_details": {"cache_read": read, "cache_creation": wrote}})
        return reply

    def _safe_dispatch(self, name: str, args: Any, cluster: str) -> dict[str, Any]:
        """Dispatch a tool call, wrapped. Always returns the uniform envelope.

        Injects the active cluster for a cluster-scoped ``memory_read`` when the
        model omits it, so reading in-scope notes for the current cluster works.
        """
        kwargs = dict(args) if isinstance(args, dict) else {}
        if name == "memory_read" and "cluster" not in kwargs:
            kwargs["cluster"] = cluster
        try:
            return agent_tools.dispatch(name, kwargs)
        except Exception as exc:  # noqa: BLE001 - dispatch guards too; belt+braces
            return {"ok": False, "data": None, "sources": [], "error": f"{name} failed: {exc!r}"}


@lru_cache(maxsize=1)
def _guard(study: Any, _stamp: Any) -> Any:
    from panoscope.agents.guard import Guard

    return Guard.for_study(study)


def _may_go(value: Any) -> Any:
    """A tool's answer without what is never sent: a lab note names its study and its author."""
    if isinstance(value, str):
        study = cfg.current_study()
        return _guard(study, study.stamp).without(value)
    if isinstance(value, dict):
        return {k: _may_go(v) for k, v in value.items()}
    return [_may_go(v) for v in value] if isinstance(value, (list, tuple)) else value


# --------------------------------------------------------------------------- #
# Reply parsing helpers (tolerant of SDK block shapes)
# --------------------------------------------------------------------------- #
def _reply_content(reply: Any) -> Any:
    """Return the assistant message content to echo back into the next turn.

    The SDK's ``reply.content`` is a list of content blocks; passing it straight
    back preserves tool_use blocks so the tool_result turn references them.
    """
    return getattr(reply, "content", []) or []


def _split_reply(reply: Any) -> tuple[str, list[dict[str, Any]]]:
    """Split a model reply into (concatenated text, list of tool_use dicts)."""
    text_parts: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    for block in getattr(reply, "content", []) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            t = getattr(block, "text", "")
            if t:
                text_parts.append(t)
        elif btype == "tool_use":
            tool_uses.append(
                {
                    "id": getattr(block, "id", ""),
                    "name": getattr(block, "name", ""),
                    "input": getattr(block, "input", {}) or {},
                }
            )
    return "\n".join(text_parts).strip(), tool_uses



def _cluster_verify_default(cluster: str) -> bool:
    """The verdict engine's verify flag for a cluster (fragile/low -> True).

    From ``pipeline.v1_verdicts`` (the same flag the table shows). Fails CLOSED:
    a rubric nobody could evaluate degrades to verify=True.
    """
    try:
        from panoscope.pipeline import v1_verdicts

        return bool(v1_verdicts.verdict_for(cluster).verify)
    except Exception as exc:  # pragma: no cover
        print(f"[loop] verify rubric UNAVAILABLE for {cluster} ({exc}) — "
              f"failing closed to verify=True")
        return True


def _enrichment_verify_default(cluster: str) -> bool:
    """The ENRICHMENT rubric's verify flag for a cluster (not the marker rubric).

    Via ``enrichment.load_or_compute``; fails CLOSED to verify=True.
    """
    try:
        from panoscope.agent import enrichment as _enrichment

        return bool(_enrichment.load_or_compute(cluster).verify)
    except Exception as exc:  # pragma: no cover
        print(f"[loop] enrichment verify rubric UNAVAILABLE for {cluster} ({exc}) — "
              f"failing closed to verify=True")
        return True


def _verify_default(cluster: str, skill: str) -> bool:
    """The deterministic verify flag for the WORKFLOW this answer belongs to."""
    if skill == "enrichment-interpretation":
        return _enrichment_verify_default(cluster)
    return _cluster_verify_default(cluster)


# --------------------------------------------------------------------------- #
# Module-level convenience (BLUEPRINT §3 signatures)
# --------------------------------------------------------------------------- #
_DEFAULT_AGENT: Optional[PanoscopeAgent] = None


def _default_agent() -> PanoscopeAgent:
    global _DEFAULT_AGENT
    if _DEFAULT_AGENT is None:
        _DEFAULT_AGENT = PanoscopeAgent()
    return _DEFAULT_AGENT


def has_model_key() -> bool:
    """True when a model call could go live: the SDK imports and a key is configured."""
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    return _ANTHROPIC_IMPORTED and bool(key) and not key.startswith("sk-ant-oat")      # a subscription login is no key


def chat(
    user_msg: str,
    cluster: Optional[str] = None,
    history: Optional[list] = None,
    skill: str = _DEFAULT_SKILL,
) -> AgentResponse:
    """Answer ``user_msg`` about ``cluster`` via the default agent.

    ``skill`` selects the interpretation contract (marker vs enrichment) — the
    pathway-notes stage passes ``skill="enrichment-interpretation"``.
    """
    return _default_agent().chat(user_msg, cluster=cluster, history=history, skill=skill)


__all__ = [
    "PanoscopeAgent",
    "build_system_prompt",
    "chat",
    "has_model_key",
]
