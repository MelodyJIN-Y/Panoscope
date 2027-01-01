"""File-based lab memory — a reconciliation layer, not a memory of the user.

Memory is where the biologist's judgment and the literature get reconciled into
something the lab owns. This module is deliberately dumb about "learning": it
writes structured :class:`~agent.types.Note` objects to JSON files under
``context/corrections/`` and re-reads them. Nothing is trained.

What it enforces (the load-bearing invariants):

- **Scope is a choke point.** A cluster-scoped note fires ONLY for its own
  cluster. Dataset-scoped notes fire for every cluster in the dataset. A lab- or
  project-level note reaches another study only when the conditions it was formed under
  allow it (:func:`panoscope.knowledge.applies.travels`).
  :func:`apply_notes` is the single gate every caller goes through, and it is
  fail-closed (an out-of-scope or wrong-dataset note never fires).
- **Cite on use.** A note may only be applied if it is also cited. :func:`cite_note`
  returns a :class:`~agent.types.Source` (``kind="mem"``) the agent must surface,
  and :func:`render_citation` renders it with any attached tension visible.
- **The value is in the disagreement.** :func:`reconcile` runs an *injected*
  ``literature_search`` callable (testable without MCP), splits the results into
  agreement and dissent, and attaches that :class:`~agent.types.Tension` to the
  note. Citations are only kept if the callable marks them real; a fabricated
  citation is the worst possible failure.
- **"Nobody looked" is not "the literature is thin."** :func:`reconcile` leaves
  ``looked_up_at`` empty when no lookup completed; :func:`claims.notes.lookup_state`
  reads the distinction back out.

Notes become :class:`~panoscope.types.claim.Claim` objects through
:mod:`panoscope.claims.notes` (IMPLEMENTATION §10). That bridge READS these files and
never rewrites one; this module remains the only writer.

A note is a versioned, git-tracked file. The base directory is configurable
(default ``context/``) so tests can point it at a tmp dir.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, get_args

from panoscope.agent import config as cfg
from panoscope.agent.types import (
    Basis,
    Citation,
    Level,
    Note,
    NoteConditions,
    NoteDraft,
    NoteType,
    Scope,
    ScopeRef,
    Source,
    Status,
    Tension,
)
from panoscope.claims.notes import lookup_state
from panoscope.corpus.store import Resolution, cite_link
from panoscope.data import files
from panoscope.types.conditions import UNKNOWN, Condition, Provenance

# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #
# An injected literature search: given a free-text query, return zero or more
# Citations. Each Citation carries its own ``stance`` (agree | dissent | ...)
# and ``is_real`` flag. Injecting this keeps reconcile() testable with a stub
# and honest in production (real PMIDs only).
LiteratureSearch = Callable[[str], Iterable[Citation]]

# --------------------------------------------------------------------------- #
# Paths (configurable base dir; default context/)
# --------------------------------------------------------------------------- #
def _default_base() -> Path:
    """``PANOSCOPE_CONTEXT_DIR``, else ``<project>/context``, else ``~/.panoscope/context``: an installed copy
    has no project folder, and a biologist's notes do not belong inside the installed package.

    Resolved PER CALL, never a module constant: the env var (and test isolation) must apply after import.
    """
    if base := os.getenv("PANOSCOPE_CONTEXT_DIR"):
        return Path(base).expanduser()
    project = os.getenv("PANOSCOPE_DATA_ROOT") or (cfg.PROJECT_ROOT / "pyproject.toml").is_file()
    return (cfg.PROJECT_ROOT if project else Path.home() / ".panoscope") / "context"


_CORRECTIONS_SUBDIR = "corrections"
_DECISIONS_SUBDIR = "decisions"
_DECISION_LOG_NAME = "decision_log.jsonl"

_STANCE_DISSENT = "dissent"


def _now_iso() -> str:
    """UTC timestamp, second precision, honest snapshot stamp."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def corrections_dir(base_dir: Path | str | None = None) -> Path:
    """Directory holding note JSON files. Created on demand."""
    base = Path(base_dir) if base_dir is not None else _default_base()
    d = base / _CORRECTIONS_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def decisions_dir(base_dir: Path | str | None = None) -> Path:
    """Directory holding the append-only decision log. Created on demand."""
    base = Path(base_dir) if base_dir is not None else _default_base()
    d = base / _DECISIONS_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# (De)serialization — Note <-> plain JSON dict
# --------------------------------------------------------------------------- #
def _citation_from_dict(d: dict) -> Citation:
    return Citation(
        pmid=str(d.get("pmid", "")),
        title=str(d.get("title", "")),
        authors=str(d.get("authors", "")),
        year=int(d.get("year", 0)),
        journal=str(d.get("journal", "")),
        abstract=str(d.get("abstract", "")),
        url=str(d.get("url", "")),
        stance=str(d.get("stance", "context")),
        is_real=bool(d.get("is_real", True)),
        fetched_at=str(d.get("fetched_at", "")),
    )


def _tension_from_dict(d: dict) -> Tension:
    return Tension(
        agree=tuple(_citation_from_dict(c) for c in d.get("agree", ())),
        dissent=tuple(_citation_from_dict(c) for c in d.get("dissent", ())),
        thin=bool(d.get("thin", True)),
        query=str(d.get("query", "")),
        looked_up_at=str(d.get("looked_up_at", "")),
        papers=str(d.get("papers", "")),
    )


def _conditions_from_dict(d: dict | None) -> Optional[NoteConditions]:
    """None for a file written before notes carried conditions. A field the file omits is
    unknown; a malformed one raises ValueError, so the note fires nowhere."""
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ValueError("[memory] note conditions must be an object")
    out: dict = {"panel_name": str(d.get("panel_name", "")),
                 "panel_size": int(d.get("panel_size", 0))}
    for name in NoteConditions.__dataclass_fields__:
        if name in out:
            continue
        raw = d.get(name)
        if raw is None:
            out[name] = UNKNOWN
        elif isinstance(raw, dict) and isinstance(raw.get("value"), (str, type(None))):
            out[name] = Condition(raw.get("value"), Provenance(raw.get("provenance")))
        else:
            raise ValueError(f"[memory] malformed condition {name!r}")
    return NoteConditions(**out)


def _note_to_dict(note: Note) -> dict:
    """Serialize a Note to a plain JSON-safe dict (dataclasses.asdict handles nesting)."""
    from panoscope.core.record import SPEC_VERSION   # a note is read for years after the version that wrote it

    return asdict(note) | {"spec_version": SPEC_VERSION}


def _note_from_dict(d: dict) -> Note:
    """Rebuild a frozen Note (and its nested frozen objects) from a JSON dict.

    Closed vocabularies are checked on read too (note files are hand-editable).
    Raises ValueError, which readers catch and skip: a malformed note fires nowhere.
    """
    _validate_note_fields(str(d.get("claim", "")), str(d.get("scope", "")),
                          str(d.get("basis", "")), str(d.get("status", "")))
    level = d.get("level", "")
    if level not in get_args(Level) or (level and (level in ("lab", "shared")) != (d["scope"] == "lab")):
        raise ValueError(f"[memory] level {level!r} does not fit scope {d['scope']!r}")
    scope_ref_d = d.get("scope_ref") or {}
    # A note naming no dataset belongs to NO study: "" matches none, so it fails
    # closed (``data_access.withheld_notes`` says so), never the open study.
    scope_ref = ScopeRef(
        dataset=str(scope_ref_d.get("dataset", "")),
        cluster=scope_ref_d.get("cluster"),
    )
    return Note(
        id=str(d["id"]),
        claim=str(d["claim"]),
        scope=d["scope"],
        scope_ref=scope_ref,
        basis=d["basis"],
        status=d["status"],
        subject_cell_type=d.get("subject_cell_type"),
        subject_markers=tuple(d.get("subject_markers", ())),
        tension=_tension_from_dict(d.get("tension") or {}),
        author=str(d.get("author", "")),
        created_at=str(d.get("created_at", "")),
        trigger=d.get("trigger", "manual_add"),
        supersedes=d.get("supersedes"),
        # Typed/anchored fields default so pre-existing note files still parse.
        type=d.get("type", "celltype_override"),
        subject_gene_sets=tuple(d.get("subject_gene_sets", ())),
        subject_clusters=tuple(d.get("subject_clusters", ())),
        subject_lineage=str(d.get("subject_lineage", "")),
        subject_category=str(d.get("subject_category", "")),
        conditions=_conditions_from_dict(d.get("conditions")),
        requires=tuple(d.get("requires", ())),
        level=level,
        project=str(d.get("project", "")),
        origin=str(d.get("origin", "")),
        derived_from=tuple(d.get("derived_from", ())),
        relation=str(d.get("relation", "")),
        lab=str(d.get("lab", "")),
    )


def _note_path(note_id: str, base_dir: Path | str | None) -> Path:
    return corrections_dir(base_dir) / f"{note_id}.json"


def _write_note(note: Note, base_dir: Path | str | None) -> Path:
    """Write a note to its JSON file (one file per note, git-diffable)."""
    path = _note_path(note.id, base_dir)
    files.write_whole(path, json.dumps(_note_to_dict(note), indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Reconciliation — the value is in the disagreement
# --------------------------------------------------------------------------- #
def _reconcile_query(
    claim: str,
    subject_cell_type: Optional[str],
    subject_markers: tuple[str, ...],
    subject_gene_sets: tuple[str, ...] = (),
) -> str:
    """Build the literature query for a note's claim (markers + gene sets + cell type + claim)."""
    parts: list[str] = []
    if subject_markers:
        parts.append(" ".join(subject_markers))
    if subject_gene_sets:
        # HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION -> "Epithelial Mesenchymal Transition"
        parts.append(" ".join(gs.replace("HALLMARK_", "").replace("_", " ") for gs in subject_gene_sets))
    if subject_cell_type:
        parts.append(subject_cell_type)
    parts.append(claim)
    return " ".join(p for p in parts if p).strip()


def _corpus_tension(note: Note, query: str) -> Optional[Tension]:
    """agree/dissent from the study corpus's Statements, derived now; None without a corpus.

    The join is the note's anchor (markers x cell type) to Statement (gene, cell type),
    in-window only. Dissent is a display flag: nothing here reaches ``verify`` (D1).
    """
    if not (note.subject_markers and note.subject_cell_type and note.scope_ref.dataset):
        return None
    from panoscope.corpus import cards
    from panoscope.corpus.retrieve import Support
    from panoscope.corpus.store import CorpusUnavailable, held

    try:
        corpus = held(note.scope_ref.dataset)
    except CorpusUnavailable:
        return None
    agree, dissent, states = cards.stance_toward(
        corpus, tuple(note.subject_markers), note.subject_cell_type)

    def cite(rows, stance: str) -> tuple[Citation, ...]:
        out = {}
        for st in rows:
            for rec in corpus.find(st.uri)[:1]:
                out.setdefault(st.uri, Citation(
                    pmid=st.uri.removeprefix("pmid:"), title=rec.title, authors=rec.authors,
                    year=rec.year, journal=rec.journal, url=cite_link(st.uri)[1], stance=stance,
                    is_real=rec.is_real, fetched_at=rec.retrieved))
        return tuple(out.values())

    complete = all(k.state is Support.NONE_FOUND and not k.gaps for k in states)
    stamp = (corpus.version.built_at if corpus.version else "") or corpus.built or "corpus build"
    return Tension(agree=cite(agree, "agree"), dissent=cite(dissent, _STANCE_DISSENT),
                   thin=not (agree or dissent), query=query,
                   looked_up_at=stamp if (agree or dissent or complete) else "",
                   papers=corpus.version.known_as if corpus.version else "")


def compared_since(note: Note) -> Optional[Tension]:
    """The note against the papers held today, when they say something else than those held when it was saved. The note
    itself keeps what was known then."""
    now = _corpus_tension(note, note.tension.query)

    def said(t: Tension) -> tuple:
        return {c.pmid for c in t.agree}, {c.pmid for c in t.dissent}, bool(t.looked_up_at)
    return now if now is not None and said(now) != said(note.tension) else None


def reconcile(note: Note, literature_search: Optional[LiteratureSearch] = None) -> Tension:
    """Cross-check a note's claim against the literature and split agree/dissent.

    ``literature_search`` is an INJECTED callable ``(query) -> Iterable[Citation]``
    so this is testable without MCP. Only citations the callable marks
    ``is_real=True`` are kept — a fabricated citation is worse than none. Each
    surviving citation is bucketed by its ``stance``: ``"dissent"`` goes to
    dissent, everything else (agree / context / unclassified) to agree, so the
    biologist's call is kept WITH the tension visible, never smoothed over.

    Returns a fresh :class:`Tension`. When no search is provided or nothing real
    resolves, ``thin=True`` (say the literature is thin; never invent a ref).
    ``looked_up_at`` is stamped only for a lookup that COMPLETED ("nobody looked"
    is not "thin").
    """
    query = _reconcile_query(
        note.claim, note.subject_cell_type, note.subject_markers, note.subject_gene_sets
    )

    if (built := _corpus_tension(note, query)) is not None:
        return built
    if literature_search is None:
        return Tension(agree=(), dissent=(), thin=True, query=query, looked_up_at="")

    try:
        results = list(literature_search(query))
    except Exception:
        # A failed lookup is not thin literature; it is no lookup at all. Never a
        # fabricated fallback, and never the empty-search sentence either.
        return Tension(agree=(), dissent=(), thin=True, query=query, looked_up_at="")

    looked_up_at = _now_iso()

    real = [c for c in results if isinstance(c, Citation) and c.is_real]
    dissent = tuple(c for c in real if c.stance == _STANCE_DISSENT)
    agree = tuple(c for c in real if c.stance != _STANCE_DISSENT)
    thin = len(real) == 0
    return Tension(
        agree=agree,
        dissent=dissent,
        thin=thin,
        query=query,
        looked_up_at=looked_up_at,
    )


# --------------------------------------------------------------------------- #
# Create
# --------------------------------------------------------------------------- #
def _validate_note_fields(claim: str, scope: str, basis: str, status: str) -> None:
    """Validate the closed-vocab fields shared by draft + create (raises ValueError)."""
    if not claim or not claim.strip():
        raise ValueError("[memory] note claim must be non-empty")
    if scope not in get_args(Scope):
        raise ValueError(f"[memory] invalid scope {scope!r}")
    if basis not in get_args(Basis):
        raise ValueError(f"[memory] invalid basis {basis!r}")
    if status not in get_args(Status):
        raise ValueError(f"[memory] invalid status {status!r}")


def draft_note(
    *,
    claim: str,
    scope: Scope,
    basis: Basis,
    status: Status = "firm",
    cluster: Optional[str] = None,
    subject_cell_type: Optional[str] = None,
    subject_markers: Optional[Iterable[str]] = None,
    note_type: NoteType = "celltype_override",
    subject_gene_sets: Optional[Iterable[str]] = None,
    subject_clusters: Optional[Iterable[str]] = None,
    subject_lineage: str = "",
    subject_category: str = "",
    dataset: str | None = None,
    literature_search: Optional[LiteratureSearch] = None,
    lookup_markers: Iterable[str] = (),
) -> NoteDraft:
    """Reconcile a proposed note against the literature WITHOUT persisting it.

    ``lookup_markers`` are the genes the corpus is read for when ``subject_markers``
    is empty (a call on a cluster where none of the label's markers is observed): the
    literature is still consulted, while the note stays anchored to what was observed.

    This is the first half of capture-at-override: the agent proposes a note (of one
    of the eight :data:`~agent.types.NoteType`\\ s, anchored to a gene / gene set /
    cluster set), we cross-check the claim against the literature (real PMIDs only),
    and return a :class:`~agent.types.NoteDraft` carrying that tension. Nothing is
    written — the biologist confirms scope/basis/status and only then
    :func:`save_draft` persists it. Validates the closed-vocab fields (and a cluster
    for cluster scope) so a malformed draft fails fast.
    """
    from panoscope.knowledge.applies import conditions_for

    dataset = dataset or cfg.DATASET_ID
    _validate_note_fields(claim, scope, basis, status)
    if scope == "cluster":
        if cluster is None:
            raise ValueError("[memory] a cluster-scoped note must name a cluster")
        if cluster not in cfg.KNOWN_CLUSTERS:
            raise ValueError(
                f"[memory] unknown cluster {cluster!r}; known: {sorted(cfg.KNOWN_CLUSTERS)}"
            )

    markers = tuple(subject_markers) if subject_markers else ()
    gene_sets = tuple(subject_gene_sets) if subject_gene_sets else ()
    clusters = tuple(subject_clusters) if subject_clusters else ()
    stub = Note(
        id="__draft__",
        claim=claim.strip(),
        scope=scope,
        scope_ref=ScopeRef(dataset=dataset, cluster=cluster if scope == "cluster" else None),
        basis=basis,
        status=status,
        subject_cell_type=subject_cell_type,
        subject_markers=markers,
        tension=Tension(agree=(), dissent=(), thin=True, query="", looked_up_at=""),
        author="",
        created_at=_now_iso(),
        trigger="override",
        supersedes=None,
        type=note_type,
        subject_gene_sets=gene_sets,
        subject_clusters=clusters,
        subject_lineage=subject_lineage,
        subject_category=subject_category,
        conditions=conditions_for(dataset),
    )
    tension = reconcile(stub if markers else replace(stub, subject_markers=tuple(lookup_markers)),
                        literature_search)
    return NoteDraft(
        claim=claim.strip(),
        scope=scope,
        basis=basis,
        status=status,
        cluster=cluster if scope == "cluster" else None,
        subject_cell_type=subject_cell_type,
        subject_markers=markers,
        tension=tension,
        dataset=dataset,
        type=note_type,
        subject_gene_sets=gene_sets,
        subject_clusters=clusters,
        subject_lineage=subject_lineage,
        subject_category=subject_category,
        conditions=stub.conditions,
    )


def save_draft(
    draft: NoteDraft,
    *,
    attributed_to: str = "you@example.com",
    trigger: str = "override",
    supersedes: Optional[str] = None,
    base_dir: Path | str | None = None,
) -> Note:
    """Persist a (possibly biologist-edited) :class:`~agent.types.NoteDraft`.

    The second half of capture-at-override: the biologist confirmed scope/basis/
    status, so we write the note WITH the tension the draft already carries (no
    second literature lookup). Scope is enforced at save on the FINAL scope — a
    cluster-scoped note must name a cluster; dataset/lab notes drop any cluster so
    they can never masquerade as cluster-scoped. Returns the written Note.
    """
    _validate_note_fields(draft.claim, draft.scope, draft.basis, draft.status)
    if draft.scope == "cluster":
        if not draft.cluster:
            raise ValueError("[memory] a cluster-scoped note must name a cluster")
        if draft.cluster not in cfg.KNOWN_CLUSTERS:
            raise ValueError(
                f"[memory] unknown cluster {draft.cluster!r}; "
                f"known: {sorted(cfg.KNOWN_CLUSTERS)}"
            )
        scope_cluster: Optional[str] = draft.cluster
    else:
        scope_cluster = None

    note_id = uuid.uuid4().hex[:12]
    note = Note(
        id=note_id,
        claim=draft.claim.strip(),
        scope=draft.scope,
        scope_ref=ScopeRef(dataset=draft.dataset, cluster=scope_cluster),
        basis=draft.basis,
        status=draft.status,
        subject_cell_type=draft.subject_cell_type,
        subject_markers=tuple(draft.subject_markers),
        tension=draft.tension,
        author=attributed_to,
        created_at=_now_iso(),
        trigger=trigger,  # type: ignore[arg-type]
        supersedes=supersedes,
        type=draft.type,
        subject_gene_sets=tuple(draft.subject_gene_sets),
        subject_clusters=tuple(draft.subject_clusters),
        subject_lineage=draft.subject_lineage,
        subject_category=draft.subject_category,
        conditions=draft.conditions,
    )
    _write_note(note, base_dir)
    log_decision(
        kind="note_created",
        cluster=scope_cluster,
        note_id=note_id,
        actor=attributed_to,
        detail=f"scope={draft.scope} basis={draft.basis} status={draft.status} (confirmed)",
        base_dir=base_dir,
    )
    return note


def create_note(
    *,
    claim: str,
    scope: Scope,
    basis: Basis,
    status: Status = "firm",
    cluster: Optional[str] = None,
    subject_cell_type: Optional[str] = None,
    subject_markers: Optional[Iterable[str]] = None,
    note_type: NoteType = "celltype_override",
    subject_gene_sets: Optional[Iterable[str]] = None,
    subject_clusters: Optional[Iterable[str]] = None,
    subject_lineage: str = "",
    subject_category: str = "",
    dataset: str | None = None,
    attributed_to: str = "you@example.com",
    trigger: str = "override",
    supersedes: Optional[str] = None,
    literature_search: Optional[LiteratureSearch] = None,
    base_dir: Path | str | None = None,
) -> Note:
    """Create, reconcile, and persist a lab note. Returns the written Note.

    Scope enforcement is baked in at birth: a ``scope="cluster"`` note MUST name
    a ``cluster`` (else ValueError) and stores it on ``scope_ref``; dataset/lab
    notes never carry a cluster, so they cannot masquerade as cluster-scoped.

    ``literature_search`` (injected, testable) drives :func:`reconcile` so the
    note carries its tension from the moment it is captured — at the override,
    where the lab's knowledge diverges from the default.
    """
    from panoscope.knowledge.applies import conditions_for

    dataset = dataset or cfg.DATASET_ID
    _validate_note_fields(claim, scope, basis, status)

    if scope == "cluster":
        if cluster is None:
            raise ValueError("[memory] a cluster-scoped note must name a cluster")
        if cluster not in cfg.KNOWN_CLUSTERS:
            raise ValueError(
                f"[memory] unknown cluster {cluster!r}; known: {sorted(cfg.KNOWN_CLUSTERS)}"
            )
        scope_cluster: Optional[str] = cluster
    else:
        # dataset/lab notes are dataset-wide by construction; drop any stray cluster.
        scope_cluster = None

    markers = tuple(subject_markers) if subject_markers else ()
    gene_sets = tuple(subject_gene_sets) if subject_gene_sets else ()
    clusters = tuple(subject_clusters) if subject_clusters else ()

    # Reconcile against the literature FIRST, so the note is born with its tension.
    stub_note = Note(
        id="__pending__",
        claim=claim,
        scope=scope,
        scope_ref=ScopeRef(dataset=dataset, cluster=scope_cluster),
        basis=basis,
        status=status,
        subject_cell_type=subject_cell_type,
        subject_markers=markers,
        tension=Tension(agree=(), dissent=(), thin=True, query="", looked_up_at=""),
        author=attributed_to,
        created_at=_now_iso(),
        trigger=trigger,  # type: ignore[arg-type]
        supersedes=supersedes,
        type=note_type,
        subject_gene_sets=gene_sets,
        subject_clusters=clusters,
        subject_lineage=subject_lineage,
        subject_category=subject_category,
        conditions=conditions_for(dataset),
    )
    tension = reconcile(stub_note, literature_search)

    note_id = uuid.uuid4().hex[:12]
    note = Note(
        id=note_id,
        claim=claim,
        scope=scope,
        scope_ref=ScopeRef(dataset=dataset, cluster=scope_cluster),
        basis=basis,
        status=status,
        subject_cell_type=subject_cell_type,
        subject_markers=markers,
        tension=tension,
        author=attributed_to,
        created_at=stub_note.created_at,
        trigger=trigger,  # type: ignore[arg-type]
        supersedes=supersedes,
        type=note_type,
        subject_gene_sets=gene_sets,
        subject_clusters=clusters,
        subject_lineage=subject_lineage,
        subject_category=subject_category,
        conditions=stub_note.conditions,
    )
    _write_note(note, base_dir)
    log_decision(
        kind="note_created",
        cluster=scope_cluster,
        note_id=note_id,
        actor=attributed_to,
        detail=f"scope={scope} basis={basis} status={status}",
        base_dir=base_dir,
    )
    return note


# --------------------------------------------------------------------------- #
# Read
# --------------------------------------------------------------------------- #
def read_notes(base_dir: Path | str | None = None) -> list[Note]:
    """Read every note JSON under ``corrections/``, sorted by created_at.

    A file that cannot be read does not crash the app and its note fires nowhere;
    :func:`damaged_notes` names it.
    """
    found = (_read_note(p) for p in corrections_dir(base_dir).glob("*.json"))
    return sorted((n for n in found if n is not None), key=lambda n: (n.created_at, n.id))


def _read_note(path: Path) -> Note | None:
    try:
        return _note_from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def damaged_notes(base_dir: Path | str | None = None) -> list[str]:
    """The files of notes that cannot be read. One of them may take back a call that another note still gives."""
    return [p.name for p in sorted(corrections_dir(base_dir).glob("*.json")) if _read_note(p) is None]


# Alias matching the BLUEPRINT signature (`list_notes`).
def list_notes(dataset: Optional[str] = None, base_dir: Path | str | None = None) -> list[Note]:
    """Read notes, optionally filtered to one dataset."""
    notes = read_notes(base_dir)
    if dataset is None:
        return notes
    return [n for n in notes if n.scope_ref.dataset == dataset]


def get_note(note_id: str, base_dir: Path | str | None = None) -> Note | None:
    """Load a single note by id, or None if it does not exist / cannot parse."""
    return _read_note(_note_path(note_id, base_dir))


# --------------------------------------------------------------------------- #
# Scope enforcement — THE choke point
# --------------------------------------------------------------------------- #
def notes_in_study(dataset: str | None = None,
                   base_dir: Path | str | None = None) -> list[Note]:
    """Every note that may fire SOMEWHERE in ``dataset``, in ``read_notes`` order. The study rung, on its own.

    For readers that walk clusters themselves; one spelling of the rule:

    * every note fires in the study it was formed on, unless the note it was written
      from was taken back.
    * a ``lab`` or project-level note may reach another study. ``applies.Here`` decides
      that: a different or unknown tissue or assay stops it, and whatever else differs or
      is not known stands beside the note wherever it is shown.
    * every other scope fires only inside the dataset it names, and a note naming no
      dataset (``""``) therefore fires in no study at all.
    """
    from panoscope.knowledge.applies import Here

    here = Here(dataset or cfg.DATASET_ID, base_dir)
    return [n for n in active(read_notes(base_dir)) if here.shows(n)]


def active(notes: Iterable[Note]) -> list[Note]:
    """Drop what a later note replaced or retired, and the records that say so."""
    notes = list(notes)
    gone = {n.supersedes for n in notes if n.supersedes}
    return [n for n in notes if n.id not in gone and n.relation not in ("retire", "conflict")]


def note_in_scope(note: Note, *, cluster: Optional[str], dataset: str | None = None,
                  base_dir: Path | str | None = None) -> bool:
    """True iff ``note`` is allowed to fire in the given (cluster, dataset) context.

    Fail-closed rule (lab ⊇ dataset ⊇ cluster):

    - ``lab``     — fires for every cluster of every dataset its conditions fit.
    - ``dataset`` — fires only within its own dataset, for any cluster in it.
    - ``cluster`` — fires ONLY for its own cluster within its own dataset.

    A cluster-scoped note therefore NEVER fires for a different cluster, and a
    dataset/cluster note NEVER fires for a different dataset.
    """
    from panoscope.knowledge.applies import Here

    # The study rung, shared with notes_in_study so there is only one spelling of it.
    return Here(dataset or cfg.DATASET_ID, base_dir).shows(note) and _fires_on(note, cluster)


def _fires_on(note: Note, cluster: Optional[str]) -> bool:
    if note.scope == "lab":
        return True

    # An anchored note (cross_cluster) belongs to a SET of clusters and fires on each
    # of them only — even though it is dataset-scoped, it never fires dataset-wide.
    if note.subject_clusters:
        return cluster is not None and cluster in note.subject_clusters

    if note.scope == "dataset":
        return True

    # cluster scope: must match the requested cluster exactly.
    if note.scope == "cluster":
        return cluster is not None and note.scope_ref.cluster == cluster

    return False  # unknown scope -> fail closed


def apply_notes(
    cluster: Optional[str],
    dataset: str | None = None,
    base_dir: Path | str | None = None,
) -> list[Note]:
    """Return only the notes whose scope FIRES for ``(cluster, dataset)``.

    This is the single gate every caller goes through. Cluster-scoped notes fire
    only for their own cluster; dataset notes, and lab notes that fit, fire for all. Everything
    else is filtered out (fail-closed).
    """
    return [n for n in notes_in_study(dataset, base_dir) if _fires_on(n, cluster)]


# --------------------------------------------------------------------------- #
# Cite on use
# --------------------------------------------------------------------------- #
def cite_note(note: Note) -> Source:
    """Return the citation Source for a note (kind="mem"). Cite-on-use primitive.

    The agent must surface this whenever it applies the note — a note may not be
    used silently. ``ref`` is the note id (renders inline as ``[note:<id>]``);
    ``value`` is the claim; ``detail`` records scope + basis + status so the
    provenance travels with the citation.
    """
    scope_txt = note.scope
    if note.scope == "cluster" and note.scope_ref.cluster:
        scope_txt = f"cluster:{note.scope_ref.cluster}"
    elif note.scope == "dataset":
        scope_txt = f"dataset:{note.scope_ref.dataset}"
    elif note.scope == "lab":
        # The lab rung travels across studies, so it names the study it was formed
        # on (as ``ui/report.note_scope_label`` does); "not recorded" if unknown.
        scope_txt = (f"lab formed_on:{note.scope_ref.dataset}"
                     if note.scope_ref.dataset
                     else "lab formed_on:(not recorded)")
    detail = f"scope={scope_txt} basis={note.basis} status={note.status}"
    return Source(kind="mem", ref=note.id, value=note.claim, detail=detail)


def cited(cites: Iterable[Citation]) -> str:
    """The papers, each under the ID it goes by: PMID:31142839 or PMC7654321."""
    from panoscope.corpus.store import cite_link

    ids = [c.pmid.removeprefix("pmcid:") for c in cites if c.pmid]
    return ", ".join(cite_link(("pmid:" if i.isdigit() else "pmcid:" if i.startswith("PMC") else "") + i)[0] for i in ids)


def render_citation(note: Note) -> str:
    """Render a cite-on-use markdown line for a note, tension made visible.

    Shows the claim, its ``[note:<id>]`` handle, scope/basis/status, and — when
    the note carries tension — the count of agreeing vs dissenting citations
    with their PMIDs, as stored when the note was written -- rendering never looks
    anything up. Never smooths disagreement over.
    "Found nothing" and "no lookup completed" render differently
    (:func:`claims.notes.lookup_state`).
    """
    tension = note.tension
    src = cite_note(note)
    line = f'"{note.claim}" [note:{note.id}] ({src.detail})'

    state = lookup_state(tension)
    if state is Resolution.NOT_LOOKED_UP:
        return line + (" — no literature lookup completed for this note; that says "
                       "nothing about what the literature holds.")
    if state is Resolution.NOT_FOUND:
        return line + " — literature was searched and is thin; no reference found."

    bits: list[str] = []
    if tension.agree:
        bits.append(f"agree ({len(tension.agree)}): {cited(tension.agree)}")
    if tension.dissent:
        bits.append(f"dissent ({len(tension.dissent)}): {cited(tension.dissent)}")
    if bits:
        line += " — tension: " + "; ".join(bits)
    return line


# --------------------------------------------------------------------------- #
# Supersede (immutable "edit")
# --------------------------------------------------------------------------- #
def supersede_note(
    old_id: str,
    *,
    base_dir: Path | str | None = None,
    literature_search: Optional[LiteratureSearch] = None,
    **new_fields,
) -> Note:
    """Create a new note that supersedes ``old_id`` (notes are never mutated).

    Carries forward the old note's fields unless overridden in ``new_fields``.
    Records the ``supersedes`` link and logs the decision.
    """
    old = get_note(old_id, base_dir)
    if old is None:
        raise KeyError(f"[memory] cannot supersede unknown note {old_id!r}")

    fields = dict(
        claim=old.claim,
        scope=old.scope,
        basis=old.basis,
        status=old.status,
        cluster=old.scope_ref.cluster,
        subject_cell_type=old.subject_cell_type,
        subject_markers=old.subject_markers,
        note_type=old.type,
        subject_gene_sets=old.subject_gene_sets,
        subject_clusters=old.subject_clusters,
        subject_lineage=old.subject_lineage,
        subject_category=old.subject_category,
        dataset=old.scope_ref.dataset,
        attributed_to=old.author,
        trigger="manual_add",
    )
    fields.update(new_fields)
    fields["supersedes"] = old_id
    return create_note(
        base_dir=base_dir,
        literature_search=literature_search,
        **fields,
    )


# --------------------------------------------------------------------------- #
# Decision log (append-only ledger under context/decisions/)
# --------------------------------------------------------------------------- #
def log_decision(
    *,
    kind: str,
    cluster: Optional[str] = None,
    note_id: Optional[str] = None,
    actor: str = "you@example.com",
    detail: Optional[str] = None,
    base_dir: Path | str | None = None,
) -> dict:
    """Append one event to the decision log (JSONL). Returns the written event.

    Every memory mutation and every applied override should leave a dated,
    attributed trace here. Append-only: the ledger is the audit trail.
    """
    event = {
        "ts": _now_iso(),
        "kind": kind,
        "cluster": cluster,
        "note_id": note_id,
        "actor": actor,
        "detail": detail,
    }
    files.add_row(decisions_dir(base_dir) / _DECISION_LOG_NAME, dict(sorted(event.items())))
    return event


def read_decisions(base_dir: Path | str | None = None) -> list[dict]:
    """Read the decision log as a list of events (empty if none)."""
    log_path = decisions_dir(base_dir) / _DECISION_LOG_NAME
    if not log_path.exists():
        return []
    out: list[dict] = []
    with open(log_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    return out
