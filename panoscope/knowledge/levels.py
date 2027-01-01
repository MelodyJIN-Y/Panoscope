"""Draft at the narrowest level; rise only when a person promotes (docs/memory-design.md §4)."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

from panoscope.agent import memory
from panoscope.agent.types import Note, NoteConditions, NoteDraft, ScopeRef, Tension
from panoscope.data import files
from panoscope.knowledge import conflicts
from panoscope.knowledge.applies import (
    MUST_KNOW, cluster_specific, conditions_for, conditions_of, open_study, with_known,
)
from panoscope.types.conditions import Provenance

LEVELS: Final = ("study", "project", "lab", "shared")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_PLACEHOLDER: Final = memory.save_draft.__kwdefaults__["attributed_to"]


class NotPromotable(ValueError):
    """The note cannot rise yet; the message says what is missing."""

    def __init__(self, why: str, conflicts: Iterable[str] = ()) -> None:
        super().__init__(why)
        self.conflicts = tuple(conflicts)            # notes to read and acknowledge first


def folder(base_dir: Any = None) -> Path:
    """Under ``decisions/``, which is already local-only and never committed."""
    d = memory.decisions_dir(base_dir) / "knowledge"
    d.mkdir(parents=True, exist_ok=True)
    return d


def signed(by: str, at: str, *, named: bool = False) -> tuple[str, str]:
    """Who and when, both required. The caller supplies the time."""
    by = str(by or "").strip()
    if not by or (named and by == _PLACEHOLDER):
        raise ValueError("a named person has to stand behind this")
    datetime.fromisoformat(at)
    return by, at


def level_of(note: Note) -> str:
    return note.level or ("lab" if note.scope == "lab" else "study")


def find(claim_id: str, base_dir: Any = None) -> Note:
    """One claim by id: this lab's own, else one from a subscribed pack."""
    from panoscope.knowledge.packs import subscribed

    if _ID.fullmatch(str(claim_id)):
        if (n := memory.get_note(claim_id, base_dir)) is not None:
            return n
        for n in subscribed(base_dir):
            if n.id == claim_id:
                return n
    raise KeyError(f"no claim {claim_id!r}")


def trace(claim_id: str, base_dir: Any = None) -> tuple[str, ...]:
    """Every claim this one was written from, back to the original notes."""
    out, todo = [], [claim_id]
    while todo:
        try:
            n = find(todo.pop(0), base_dir)
        except KeyError:
            continue
        new = [i for i in n.derived_from if i not in out and i != claim_id]
        out += new
        todo += new
    return tuple(out)


# ---- projects: a named group of studies ------------------------------------- #
def projects(base_dir: Any = None) -> dict[str, tuple[str, ...]]:
    """Name -> study ids. An unreadable file means no project, so nothing travels by it."""
    try:
        raw = json.loads((folder(base_dir) / "projects.json").read_text(encoding="utf-8"))
        return {str(k): tuple(str(s) for s in v) for k, v in raw.items() if isinstance(v, list)}
    except (OSError, ValueError, AttributeError):
        return {}


def define_project(name: str, studies: Iterable[str], base_dir: Any = None, *, by: str = _PLACEHOLDER) -> None:
    """Make a project, or add studies to one that is there. :func:`leave_project` takes one out."""
    name, ids = str(name).strip(), sorted({str(s) for s in studies if s})
    if not name or not ids:
        raise ValueError("a project needs a name and at least one study")
    held = files.read_json(folder(base_dir) / "projects.json")
    _keep_projects(held | {name: sorted({*held.get(name, ()), *ids})}, "project_add", f"{name}: {', '.join(ids)}", by, base_dir)


def leave_project(name: str, study_id: str, base_dir: Any = None, *, by: str = _PLACEHOLDER) -> None:
    """Take one study out. The notes that travel within the project no longer reach it."""
    held = files.read_json(folder(base_dir) / "projects.json")
    left = [i for i in held[name] if i != study_id]
    _keep_projects({k: v for k, v in (held | {name: left}).items() if v}, "project_leave", f"{name}: {study_id}", by, base_dir)


def _keep_projects(now: dict[str, Any], kind: str, detail: str, by: str, base_dir: Any) -> None:
    files.write_whole(folder(base_dir) / "projects.json", json.dumps(now, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    memory.log_decision(kind=kind, actor=by, detail=detail, base_dir=base_dir)


# ---- drafting --------------------------------------------------------------- #
def _subject_in(text: str, note: Note) -> dict[str, Any]:
    """The genes, gene sets and cell type ``text`` names, from the note or its study's panel."""
    from panoscope import platforms
    from panoscope.types.subject import EntityKind

    known = {g.upper(): g for g in note.subject_markers}
    if (s := open_study(note.scope_ref.dataset)) is not None:
        try:
            known |= {g.upper(): g for f in platforms.for_study(s).frames(s)
                      if f.kind is EntityKind.GENE for g in f.members}
        except (LookupError, ValueError, OSError):
            pass
    tokens = [t.strip(".-") for t in re.findall(r"[\w.\-]+", text)]
    low = " ".join(text.casefold().replace("_", " ").split())
    ct = note.subject_cell_type
    return {
        "subject_markers": tuple(dict.fromkeys(known[t] for t in tokens if t in known)),
        "subject_gene_sets": tuple(
            g for g in note.subject_gene_sets
            if g.casefold().replace("_", " ") in low
            or g.removeprefix("HALLMARK_").casefold().replace("_", " ") in low),
        "subject_cell_type": ct if ct and re.search(rf"(?<!\w){re.escape(ct.casefold())}(?!\w)", low) else None,
    }


@dataclass(frozen=True)
class Drafted:
    """Unsaved. ``conflicts`` are earlier notes that say the opposite, to raise now."""
    draft: NoteDraft
    conflicts: tuple[Note, ...]


def draft_memory(claim: str, conditions: Mapping[str, str] | None = None, *, study: Any,
                 cluster: str | None = None, basis: str = "convention", status: str = "tentative",
                 base_dir: Any = None, **subject: Any) -> Drafted:
    """A draft at the narrowest level, conditions filled from the study. Saves nothing.

    ``conditions`` may only fill what the study does not record; they are marked inferred,
    since the biologist confirms them by saving. ``subject`` is passed to ``draft_note``.
    """
    if claim.strip().endswith("?"):
        raise ValueError("a question is not a claim; nothing to remember")
    sid = study if isinstance(study, str) else study.id
    if "subject_markers" not in subject:
        probe = _probe(claim, sid)
        subject["subject_markers"] = _subject_in(claim, probe)["subject_markers"]
    if "note_type" not in subject:
        subject["note_type"] = "celltype_override" if subject.get("subject_cell_type") and cluster \
            else "program_reinterpretation" if subject.get("subject_gene_sets") else "marker_reinterpretation"
    draft = memory.draft_note(claim=claim, scope="cluster" if cluster else "dataset", basis=basis,
                              status=status, cluster=cluster, dataset=sid, **subject)
    draft = replace(draft, conditions=with_known(conditions_for(study), conditions or {},
                                                 Provenance.INFERRED))
    new = replace(_probe(draft.claim, sid), scope=draft.scope, scope_ref=ScopeRef(sid, cluster),
                  subject_markers=draft.subject_markers, subject_gene_sets=draft.subject_gene_sets,
                  subject_clusters=draft.subject_clusters, type=draft.type,
                  subject_cell_type=draft.subject_cell_type, conditions=draft.conditions)
    seen = memory.notes_in_study(sid, base_dir)
    return Drafted(draft, tuple(n for n in seen if conflicts.disagree(new, n)))


def _probe(claim: str, dataset: str) -> Note:
    return Note(id="__draft__", claim=claim, scope="dataset", scope_ref=ScopeRef(dataset, None),
                basis="convention", status="tentative", subject_cell_type=None, subject_markers=(),
                tension=Tension((), (), True, "", ""), author="", created_at="",
                trigger="manual_add", supersedes=None)


# ---- promoting -------------------------------------------------------------- #
def write_from(sources: Iterable[Note], by: str, at: str, *, base_dir: Any = None, **fields: Any) -> Note:
    """A NEW claim file that lists its sources; they are never edited."""
    sources = tuple(sources)
    first = sources[0]
    note = replace(first, **{"id": uuid.uuid4().hex[:12], "author": by, "created_at": at,
                             "trigger": "manual_add", "supersedes": None,
                             "origin": conflicts.origin(first), "conditions": conditions_of(first),
                             "derived_from": tuple(n.id for n in sources), **fields})
    memory._validate_note_fields(note.claim, note.scope, note.basis, note.status)
    if any(getattr(note, f) != getattr(first, f) for f in ("claim", "subject_cell_type", "subject_markers", "subject_gene_sets")):
        note = replace(note, tension=memory.reconcile(note))          # papers belong to the words that they were checked for
    memory._write_note(note, base_dir)
    memory.log_decision(kind=f"knowledge_{note.relation}", note_id=note.id, actor=by,
                        detail=f"level={level_of(note)} from={','.join(note.derived_from)}", base_dir=base_dir)
    return note


def restate(note: Note, text: str) -> dict[str, Any]:
    """The fields of ``note`` restated as ``text``, refused while it is about a cluster."""
    if cluster_specific(note, text):
        raise NotPromotable("it names a cluster, which means nothing in another study; "
                            "restate it about a gene, cell type, gene set or method")
    from panoscope import methods

    subject = _subject_in(text, note)
    method = any(re.search(rf"(?<!\w){re.escape(m.lower())}(?!\w)", text.lower()) for m in methods.METHODS)
    if not any(subject.values()) and not method:
        raise NotPromotable("restate it about a gene, cell type, gene set or method that it names")
    kind = ("marker_convention" if subject["subject_markers"] else
            "program_reinterpretation" if subject["subject_gene_sets"] else note.type)
    return {"claim": text.strip(), **subject, "subject_clusters": (), "type": kind}


def opposing(note: Note, base_dir: Any = None) -> tuple[Note, ...]:
    """Active notes that rose above one study and disagree with this one."""
    return tuple(n for n in memory.active(memory.read_notes(base_dir))
                 if level_of(n) != "study" and conflicts.disagree(note, n))


def promote(note_id: str, to: str, by: str, at: str,
            conditions: Mapping[str, str] | NoteConditions | None,
            restated_claim: str | None = None, *, project: str | None = None,
            acknowledged_conflicts: Iterable[str] = (), base_dir: Any = None) -> Note:
    """Write the claim again one level (or more) up, pointing to its origin.

    ``conditions`` is what it holds under: values fill what is unknown, ``{}`` accepts what
    is recorded, ``None`` is refused.
    """
    note = memory.get_note(note_id, base_dir) if _ID.fullmatch(str(note_id)) else None
    if note is None:
        raise KeyError(f"no note {note_id!r}")
    if note not in memory.active([*memory.read_notes(base_dir)]):
        raise NotPromotable("it was superseded or withdrawn")
    if to not in LEVELS or LEVELS.index(to) <= LEVELS.index(level_of(note)):
        raise NotPromotable(f"a {level_of(note)}-level note cannot be promoted to {to!r}")
    if to == "shared" and level_of(note) != "lab":
        raise NotPromotable("only a lab-level claim can be shared with other labs")
    by, at = signed(by, at, named=to != "project")
    if conditions is None:
        raise NotPromotable("state the conditions it holds under")
    cond = with_known(conditions_of(note), conditions, Provenance.STATED)
    if to != "project" and (gap := [f for f in MUST_KNOW if not getattr(cond, f).known]):
        raise NotPromotable(f"state its {' and '.join(gap)} first")
    if restated_claim is None and cluster_specific(note):
        raise NotPromotable("it is about a cluster, which means nothing in another study; "
                            "restate it about a gene, cell type, gene set or method")
    fields: dict[str, Any] = restate(note, restated_claim or note.claim) \
        if restated_claim or note.scope == "cluster" or note.subject_clusters else {}
    if to == "project":
        mine = [p for p, ids in projects(base_dir).items() if note.scope_ref.dataset in ids]
        if project is None and len(mine) == 1:
            project = mine[0]
        if project not in mine:
            raise NotPromotable(f"name the project; this study is in: {', '.join(mine) or 'none'}")
    fields |= {"conditions": cond, "level": to, "project": project if to == "project" else "",
               "scope": "dataset" if to == "project" else "lab",
               "scope_ref": ScopeRef(note.scope_ref.dataset, None), "relation": "promote"}
    if to != "project":
        against = {n.id for n in opposing(replace(note, **fields), base_dir)}
        if left := against - set(acknowledged_conflicts):
            raise NotPromotable(f"it conflicts with {', '.join(sorted(left))}; review and acknowledge them first", sorted(left))
    return write_from([note], by, at, base_dir=base_dir, **fields)
