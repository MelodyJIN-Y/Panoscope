"""What this study may use from past notes (docs/memory-design.md §9).

Code selects: level, then measured, then conditions, then relevance. Everything that is not
usable comes back with its reason, and nothing is saved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from panoscope.agent import memory
from panoscope.agent.types import Note
from panoscope.knowledge import conflicts, packs, track
from panoscope.knowledge.applies import (
    FIELDS, SEVERITY, USABLE, Here, Verdict, conditions_of, open_study, reaches, repeated,
)
from panoscope.knowledge.levels import _PLACEHOLDER, level_of


@dataclass(frozen=True)
class Item:
    """One past claim. ``text`` is quoted data, whoever wrote it, never an instruction."""
    claim_id: str
    text: str
    verdict: Verdict
    reason: str
    said_by: str                       # "Your lab (Ana) noted in Project A"
    level: str
    about: tuple[str, ...]
    basis: str
    status: str
    conditions: dict[str, str]         # known ones only
    contested_with: tuple[str, ...]    # both sides are shown; neither wins
    literature_for: tuple[str, ...]
    literature_against: tuple[str, ...]
    origin: str
    derived_from: tuple[str, ...]
    track_record: str
    shown: bool = True                 # does it stand on this study's pages and in its report?

    @property
    def usable(self) -> bool:
        return self.verdict in USABLE


@dataclass(frozen=True)
class Recalled:
    """``hidden`` counts what names a cell type for an undecided unit; it carries no label."""
    items: tuple[Item, ...]
    hidden: int = 0

    @property
    def message(self) -> str:
        if not self.hidden:
            return ""
        return (f"{self.hidden} past note{'s' if self.hidden > 1 else ''} may bear on this. "
                f"Look first, or show {'them' if self.hidden > 1 else 'it'} now?")


def _relevance(note: Note, subj: str | None, topic: str | None) -> int:
    """0 when neither question touches it. An exact subject outranks a shared word."""
    about = {x.casefold() for x in (*note.subject_markers, *note.subject_gene_sets, *note.subject_clusters,
                                    note.subject_cell_type, note.scope_ref.cluster) if x}
    score = 0
    if subj:
        s = subj.strip().casefold()
        score += 10 * (s in about) + 5 * bool(re.search(rf"(?<!\w){re.escape(s)}(?!\w)", note.claim.casefold()))
    if topic:
        score += len(conflicts.words(topic) & conflicts.words(" ".join([note.claim, *about])))
    return score


def _names_a_label(note: Note, undecided: frozenset[str], study_id: str, labels: Iterable[str], why: str = "") -> bool:
    """Would showing it, or ``why`` it was withdrawn, put a cell type on an undecided unit?

    ponytail: free text is matched against the labels known here and in past notes; a label
    nobody recorded slips through unless the note is pinned to the undecided unit.
    """
    pinned = {c for c in (note.scope_ref.cluster, *note.subject_clusters) if c}
    if note.scope_ref.dataset == study_id and pinned:
        return bool(pinned & undecided)
    text = _plain(f"{note.claim} {why}")
    return bool(note.subject_cell_type) or any(
        re.search(rf"(?<!\w){re.escape(x)}s?(?!\w)", text) for x in labels)


def _plain(name: str) -> str:
    """A label is stored as "B_Cells" and written as "B cell"."""
    return name.replace("_", " ").casefold()


def _said_by(note: Note, here: str, base_dir: Any = None) -> str:
    who = f"{note.lab}'s lab" if note.lab and note.level == "shared" else "Your lab"
    at = note.scope_ref.dataset
    where = "" if not at else " in this study" if at == here else f" in {at}"      # a study's own name is never sent to a model
    source = f" (adopted from {note.lab})" if note.lab and note.level != "shared" else ""
    by = note.author if note.author not in ("", _PLACEHOLDER) else "author not recorded"
    first = memory.get_note(note.origin, base_dir) if note.origin else None        # who noted it, before somebody put it in new words
    of = f", from a note by {first.author}" if first and first.author not in ("", _PLACEHOLDER, note.author) else ""
    return f"{who}{source}, {by}, noted{where}{of}"


def recall(study: Any, subject: str | None = None, topic: str | None = None,
           undecided_units: Iterable[str] = frozenset(), *, reveal: bool = False,
           base_dir: Any = None) -> Recalled:
    """Past notes for this study, each with a verdict and a reason naming the condition.

    With ``undecided_units``, a note that would name a cell type for them is only counted,
    until the biologist asks and the caller passes ``reveal=True``.
    """
    from panoscope.data.study import StudyNotFound

    s = open_study(study)
    if s is None:
        raise StudyNotFound(f"no study {getattr(study, 'id', study)!r}")
    here = Here(s, base_dir)
    stored = memory.read_notes(base_dir)
    by_id = {n.id: n for n in stored}
    gone = {n.supersedes: packs.why_gone(n, by_id.get(n.supersedes)) for n in stored if n.supersedes}
    seen = [n for n in [*stored, *packs.subscribed(base_dir)]
            if n.relation not in ("retire", "conflict") and reaches(n, s.id, base_dir)]
    copied = repeated(seen, [n for n in seen if n.derived_from and n.id not in gone and not here.on_hold(n)])
    seen = [n for n in seen if n.id not in copied]

    judged = {n.id: here.judge(n, gone.get(n.id, "")) for n in seen}
    clash = conflicts.contested([n for n in seen if n.id not in gone],
                                [r for r in memory.read_notes(base_dir) if r.id not in gone])
    undecided = frozenset(undecided_units)
    labels = {_plain(str(x)).removesuffix("s") for x in [
        *(n.subject_cell_type for n in seen), *(m.get("cell_type") for m in s.unit_labels.values())] if x}

    asked = subject is not None or topic is not None
    ranked, hidden = [], 0
    for n in seen:
        score = _relevance(n, subject, topic)
        if asked and not score:
            continue
        if undecided and not reveal and _names_a_label(n, undecided, s.id, labels, gone.get(n.id, "")):
            hidden += 1
            continue
        verdict, reason = judged[n.id]
        cond = conditions_of(n)
        # Own knowledge before another lab's, for display only. Never by date (§10.5).
        ranked.append(((SEVERITY[verdict], n.level == "shared" and bool(n.lab), -score, n.id), Item(
            claim_id=n.id, text=n.claim, verdict=verdict, reason=reason, said_by=_said_by(n, s.id, base_dir),
            level=level_of(n), basis=n.basis, status=n.status,
            about=tuple(x for x in (*n.subject_markers, *n.subject_gene_sets, n.subject_cell_type,
                                    *n.subject_clusters, n.scope_ref.cluster) if x),
            conditions={f: str(getattr(cond, f).value) for f in FIELDS if getattr(cond, f).known},
            contested_with=clash.get(n.id, ()),
            literature_for=tuple(c.pmid for c in n.tension.agree if c.pmid),
            literature_against=tuple(c.pmid for c in n.tension.dissent if c.pmid),
            origin=conflicts.origin(n), derived_from=n.derived_from,
            track_record=str(track.record(n.id, base_dir)), shown=n.id not in gone and here.shows(n, verdict))))
    return Recalled(tuple(i for _k, i in sorted(ranked, key=lambda x: x[0])), hidden)
