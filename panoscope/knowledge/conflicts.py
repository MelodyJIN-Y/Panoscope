"""Notes that disagree under the same conditions. Found and shown, never resolved."""
from __future__ import annotations

import re
from itertools import combinations
from typing import Any, Iterable, Mapping

from panoscope.agent.types import Note
from panoscope.knowledge.applies import compare, conditions_of

_NOT = re.compile(r"\b(?:not|never|no|cannot|without|\w+n['’]t)\b|\bun(?=reliabl)", re.I)
_STOP = frozenset("a an and are as at be by for from here i in is it its of on or our that the this "
                  "to use used was we were with does do did always than".split())


def negated(text: str) -> bool:
    return len(_NOT.findall(text)) % 2 == 1


def words(text: str) -> frozenset[str]:
    """The content words, without cluster ids, negations or a plural s."""
    text = _NOT.sub(" ", re.sub(r"\bc\d+\b", " ", text))
    return frozenset(w.rstrip("s") for w in re.findall(r"[a-z0-9][a-z0-9+\-]*", text.lower())
                     if w not in _STOP)


def anchors(note: Note) -> frozenset[tuple[str, ...]]:
    """What it is about: its clusters in their study, else its genes and gene sets, else its cell type."""
    units = note.subject_clusters or ((note.scope_ref.cluster,) if note.scope_ref.cluster else ())
    if units:
        return frozenset(("unit", note.scope_ref.dataset, u) for u in units)
    named = [("gene", g.upper()) for g in note.subject_markers]
    named += [("gene_set", s.upper()) for s in note.subject_gene_sets]
    if not named and note.subject_cell_type:
        named = [("cell_type", note.subject_cell_type.casefold())]
    return frozenset(named)


def origin(note: Note) -> str:
    return note.origin or note.id


def same_conditions(a: Note, b: Note) -> bool:
    return not compare(conditions_of(a), conditions_of(b)).differ


def disagree(a: Note, b: Note) -> bool:
    """Same subject, conditions that do not differ, and either another cell type or the
    opposite statement.

    ponytail: opposite means one side is negated and they share a word beyond the subject. A
    paraphrase is missed; a person can record one through ``review.accept``.
    """
    shared = anchors(a) & anchors(b)
    if not shared or origin(a) == origin(b):
        return False
    ct = {(n.subject_cell_type or "").casefold() for n in (a, b)}
    by_type = a.type == b.type and len(ct) == 2 and "" not in ct
    subject = words(" ".join(x[-1] for x in shared))
    opposite = negated(a.claim) != negated(b.claim) and bool((words(a.claim) & words(b.claim)) - subject)
    return (by_type or opposite) and same_conditions(a, b)


def measured_otherwise(claim: str, book: Any, calls: Mapping[str, str]) -> str:
    """What this study found against a note on a gene in a cell type, in words, or "". A note that calls it absent is
    contradicted where it marks such a cluster, or where their cells hold it. One that says it is there is not: the
    method may have given it to another cluster, and that is what is said. ``calls`` gives each cluster the cell type
    a reader sees now.

    ponytail: only a plain claim that names both a gene and a cell type is read (``agents/words.py::claims``).
    """
    from panoscope.agents import words as W

    for call in W.kinds_in(claim, book) & set(calls.values()):
        there, said = [u for u, c in calls.items() if c == call], claim
        for row in W.KINDS:
            if row.search(re.sub(r"[-_]", " ", call)):
                said = row.sub(there[0], said)
        for sym, _units, says, words, _clause in W.claims(said, book):
            states = {u: f.state for u in there if (f := W.fact(book, sym, u))}
            marked, held = [u for u, s in states.items() if s == "observed"], [u for u in states if book.held_here(sym, u)]
            if says == "absent" and W.GONE.search(claim) and (marked or held):
                return (f"contradicted by what this study measured: {sym} is a marker of {', '.join(marked)}" if marked else
                        f"contradicted by what this study measured: the cells of {', '.join(held)} hold more {sym} than those of {', '.join(book.marks(sym))}, which it marks")
            if says == "present" and set(states.values()) == {"tested_absent"} and (not held or W.MARKING.search(words)) and book.marks(sym):
                return f"in this study {sym} is a marker of {', '.join(book.marks(sym))}, not of {', '.join(there)}"
    return ""


def contested(notes: Iterable[Note], records: Iterable[Note] = ()) -> dict[str, tuple[str, ...]]:
    """Note id -> the notes it conflicts with. ``records`` are conflicts a person confirmed."""
    notes = list(notes)
    ids, out = {n.id for n in notes}, {}
    pairs = [(a.id, b.id) for a, b in combinations(notes, 2) if disagree(a, b)]
    pairs += [p for r in records if r.relation == "conflict"
              for p in combinations([i for i in r.derived_from if i in ids], 2)]
    for a, b in pairs:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return {k: tuple(sorted(v)) for k, v in out.items()}
