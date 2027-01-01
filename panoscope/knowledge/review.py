"""Consolidation, prepared here and decided by a person (docs/memory-design.md §6).

``propose`` runs only when called and writes nothing. ``accept`` writes a new claim that
lists its sources; no original is edited or deleted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Final, Iterable, Mapping

from panoscope.agent import memory
from panoscope.agent.types import Note, NoteConditions, ScopeRef
from panoscope.data import files
from panoscope.knowledge import conflicts, track
from panoscope.knowledge.applies import FIELDS, STOPS, conditions_for, conditions_of
from panoscope.knowledge.levels import (
    LEVELS, cluster_specific, folder, level_of, opposing, projects, promote, restate, signed, write_from,
)
from panoscope.types.conditions import UNKNOWN

KINDS: Final = ("link", "generalise", "narrow", "conflict", "retire", "promote")
PROMOTE_AFTER: Final = 2
"""Independent studies before a promotion is suggested (§6). A prompt to look, not a threshold of truth."""


@dataclass(frozen=True)
class Proposal:
    kind: str
    sources: tuple[str, ...]
    originals: tuple[tuple[str, str], ...]     # (id, text), to show side by side
    text: str                                  # the claim that would be written
    reason: str
    needs_restatement: bool = False            # refused unless a person rewrites the text
    conflicts: tuple[str, ...] = ()            # reviewed by accepting
    fields: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}:{','.join(sorted(self.sources))}"


# ---- small shared rules ----------------------------------------------------- #
def _alike(a: Note, b: Note) -> bool:
    wa, wb = conflicts.words(a.claim), conflicts.words(b.claim)
    types = {t.casefold() for t in (a.subject_cell_type, b.subject_cell_type) if t}
    return (conflicts.negated(a.claim) == conflicts.negated(b.claim) and len(types) < 2
            and len(wa & wb) * 2 >= len(wa | wb))   # ponytail: word overlap; paraphrases are missed


def _common(notes: list[Note]) -> NoteConditions:
    """A condition survives only where every source agrees on it. The rest are unknown."""
    all_ = [conditions_of(n) for n in notes]
    keep = {f: getattr(all_[0], f) if len({getattr(c, f).value for c in all_}) == 1 else UNKNOWN
            for f in FIELDS}
    panel = keep["panel"].known
    return NoteConditions(**keep, panel_name=all_[0].panel_name if panel else "",
                          panel_size=all_[0].panel_size if panel else 0)


def _home(notes: list[Note], base_dir: Any) -> dict[str, Any] | None:
    """The narrowest level that already holds every source; None when a promotion must come first."""
    if any(level_of(n) == "shared" for n in notes):
        return None
    studies = {n.scope_ref.dataset for n in notes}
    if len(studies) == 1 and all(level_of(n) == "study" for n in notes):
        return {"level": "study", "scope": "dataset", "scope_ref": ScopeRef(studies.pop(), None), "project": ""}
    if all(level_of(n) == "lab" for n in notes):
        return {"level": "lab", "scope": "lab", "project": ""}
    for name, ids in sorted(projects(base_dir).items()):
        if all(n.scope != "lab" and n.scope_ref.dataset in ids and n.project in ("", name) for n in notes):
            return {"level": "project", "scope": "dataset", "project": name,
                    "scope_ref": ScopeRef(notes[0].scope_ref.dataset, None)}
    return None


def _groups(notes: list[Note], same) -> list[list[Note]]:
    out: list[list[Note]] = []
    for n in notes:
        home = next((g for g in out if all(same(n, m) for m in g)), None)
        home.append(n) if home else out.append([n])
    return [g for g in out if len(g) > 1]


def _free(note: Note) -> frozenset:
    """What it says something about apart from its cluster."""
    return frozenset([*(g.upper() for g in note.subject_markers), *(s.upper() for s in note.subject_gene_sets)]
                     or ([note.subject_cell_type.casefold()] if note.subject_cell_type else []))


def _pins(note: Note) -> frozenset[tuple[str, str]]:
    return frozenset((note.scope_ref.dataset, c) for c in (*note.subject_clusters, note.scope_ref.cluster) if c)


def _log(base_dir: Any) -> list[dict]:
    path, out = folder(base_dir) / "reviews.jsonl", []
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else ():
        try:
            row = json.loads(line)
            out.append(row) if isinstance(row, dict) else None
        except ValueError:
            continue
    return out


# ---- proposing -------------------------------------------------------------- #
def propose(base_dir: Any = None, *, panels_in_use: Iterable[str] | None = None) -> tuple[Proposal, ...]:
    """Every proposal not already decided. ``panels_in_use`` are panel digests; without them
    no note is proposed for retirement over its panel."""
    stored = memory.read_notes(base_dir)
    by_id = {n.id: n for n in stored}
    notes = memory.active(stored)
    out: list[Proposal] = []

    def add(kind: str, src: list[Note], reason: str, text: str | None = None, **kw: Any) -> None:
        out.append(Proposal(kind, tuple(n.id for n in src), tuple((n.id, n.claim) for n in src),
                            text or src[0].claim, reason, **kw))

    def linked(a: Note, b: Note) -> bool:
        return conflicts.origin(a) != conflicts.origin(b) and _alike(a, b)

    for g in _groups(notes, lambda a, b: linked(a, b) and _pins(a) == _pins(b)
                     and conflicts.anchors(a) & conflicts.anchors(b) and conflicts.same_conditions(a, b)):
        if home := _home(g, base_dir):
            add("link", g, f"These {len(g)} notes say the same thing.", fields=home)

    for g in _groups([n for n in notes if _pins(n)], lambda a, b: linked(a, b) and _free(a) & _free(b)
                     and not _pins(a) & _pins(b)):
        if home := _home(g, base_dir):
            seen = ", ".join(sorted({c for n in g for _s, c in _pins(n)}))
            add("generalise", g, f"Seen in {seen}: restate it about what they share.",
                needs_restatement=True, fields=home)

    for a, b in combinations(notes, 2):
        if conflicts.disagree(a, b):
            add("conflict", [a, b], "These disagree under the same conditions. Both are kept.",
                f"Contested: “{a.claim}” / “{b.claim}”", fields=_home([a, b], base_dir) or {})

    use_panels = None if panels_in_use is None else set(panels_in_use)
    for n in notes:
        panel = conditions_of(n).panel
        if use_panels is not None and panel.known and panel.value not in use_panels:
            add("retire", [n], "Its panel is no longer used.", f"Retired: {n.claim}")
    for n in stored:
        old = by_id.get(n.supersedes or "")
        if old and not n.relation and not any(r.relation == "retire" and r.supersedes == old.id for r in stored):
            add("retire", [old], f"Its author replaced it with {n.id}.", f"Retired: {old.claim}")

    done: set[str] = set()
    for n in notes:
        o = conflicts.origin(n)
        if o in done:
            continue
        done.add(o)
        n = max((m for m in notes if conflicts.origin(m) == o), key=lambda m: LEVELS.index(level_of(m)))
        out += _from_record(n, base_dir)

    decided = {r.get("key") for r in _log(base_dir)}
    return tuple(p for p in out if p.key not in decided)


def _from_record(n: Note, base_dir: Any) -> list[Proposal]:
    """Narrow and Promote, the two that read the track record."""
    out, me, rec = [], (n.id,), track.record(n.id, base_dir)
    rows = [r for r in track.uses(base_dir) if r["origin"] == conflicts.origin(n)]
    held = {r["study"] for r in rows if r["outcome"] == "upheld"} - set(rec.overridden)
    formed = conditions_of(n)
    for f in FIELDS:
        here = getattr(formed, f)
        good = {getattr(conditions_for(s), f).value for s in held}
        bad = {getattr(conditions_for(s), f).value for s in rec.overridden}
        if (f in STOPS or f in n.requires or not here.known or not bad
                or None in bad or good != {here.value} or here.value in bad):
            continue
        # A panel's value is a digest; the sentence must not print one.
        said = "on the same panel" if f == "panel" else f"with {f} {here.value}"
        failed = "on another panel" if f == "panel" else f"with {' or '.join(sorted(bad))}"
        out.append(Proposal("narrow", me, ((n.id, n.claim),), f"{n.claim} (only {said})",
                            f"Held {said}, failed {failed}.",
                            fields={"requires": (*n.requires, f)}))
    if len(rec.upheld_independently) >= PROMOTE_AFTER and level_of(n) in ("study", "project"):
        out.append(Proposal("promote", me, ((n.id, n.claim),), n.claim,
                            f"Upheld independently in {len(rec.upheld_independently)} other studies.",
                            needs_restatement=cluster_specific(n),
                            conflicts=tuple(x.id for x in opposing(n, base_dir))))
    return out


# ---- deciding --------------------------------------------------------------- #
def _decide(p: Proposal, decision: str, by: str, at: str, base_dir: Any, **more: Any) -> None:
    row = {"key": p.key, "kind": p.kind, "sources": list(p.sources), "decision": decision,
           "by": by, "at": at, **more}
    files.add_row(folder(base_dir) / "reviews.jsonl", dict(sorted(row.items())))


def _open_sources(p: Proposal, base_dir: Any) -> list[Note]:
    if p.kind not in KINDS or not p.sources:
        raise ValueError(f"not a proposal: {p.kind!r}")
    if p.key in {r.get("key") for r in _log(base_dir)}:
        raise ValueError("this proposal was already decided")
    stored = {n.id: n for n in memory.read_notes(base_dir)}
    if lost := [i for i in p.sources if i not in stored]:
        raise KeyError(f"no note {', '.join(lost)}")
    live = {n.id for n in memory.active(stored.values())}
    if p.kind != "retire" and (old := [i for i in p.sources if i not in live]):
        raise ValueError(f"{', '.join(old)} was superseded or withdrawn since this was proposed")
    return [stored[i] for i in p.sources]


def accept(proposal: Proposal, by: str, at: str, edited: str | None = None, *,
           conditions: Mapping[str, str] | None = None, base_dir: Any = None) -> Note:
    """Write the proposed claim, as ``edited`` if given, listing its sources."""
    by, at = signed(by, at)
    src = _open_sources(proposal, base_dir)
    if proposal.needs_restatement and not (edited or "").strip():
        raise ValueError("this one needs a person's wording before it can be accepted")
    text = (edited or proposal.text).strip()
    if proposal.kind == "promote":
        new = promote(src[0].id, "lab", by, at, conditions or {}, edited,
                      acknowledged_conflicts=proposal.conflicts, base_dir=base_dir)
    elif proposal.kind in ("retire", "conflict"):
        new = write_from(src, by, at, base_dir=base_dir, claim=text, relation=proposal.kind,
                         supersedes=src[0].id if proposal.kind == "retire" else None)
    elif proposal.kind == "narrow":
        extra = tuple(proposal.fields.get("requires", ()))
        if not extra or set(extra) - set(FIELDS):
            raise ValueError("a narrowing names the condition it adds")
        new = write_from(src, by, at, base_dir=base_dir, claim=text, relation="narrow",
                         requires=extra, supersedes=src[0].id)
    else:
        home = _home(src, base_dir)
        if home is None:
            raise ValueError("these notes sit at different levels; promote them first")
        said = restate(src[0], text) if proposal.kind == "generalise" else {"claim": text}
        if proposal.kind == "link" and any(_pins(n) != _pins(src[0]) for n in src):
            raise ValueError("these notes are about different clusters; generalise them instead")
        if proposal.kind == "link" and src[0].scope == "cluster":   # stays on its cluster
            home |= {"scope": "cluster", "scope_ref": src[0].scope_ref}
        new = write_from(src, by, at, base_dir=base_dir, relation=proposal.kind,
                         conditions=_common(src), **home, **said)
    _decide(proposal, "accepted", by, at, base_dir, claim=new.id)
    return new


def reject(proposal: Proposal, by: str, at: str, reason: str = "", *, base_dir: Any = None) -> None:
    by, at = signed(by, at)
    _open_sources(proposal, base_dir)
    _decide(proposal, "rejected", by, at, base_dir, reason=reason)
