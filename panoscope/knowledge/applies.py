"""Does a note formed there hold here? (docs/memory-design.md §9, steps 2 and 3.)

The one place that compares conditions, so ``memory.notes_in_study``, the claims bridge and
``recall`` cannot disagree. Fail-closed: an unknown never counts as a match.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from typing import Any, Final, Iterable, Mapping

from panoscope.agent import config as cfg
from panoscope.agent import enrichment
from panoscope.agent.types import Note, NoteConditions
from panoscope.claims.evaluability import Evaluable, evaluability
from panoscope.data.study import Study
from panoscope.types.claim import Authority, Claim
from panoscope.types.conditions import UNKNOWN, Condition, Provenance
from panoscope.types.measured import Frame, MeasuredWorld
from panoscope.types.subject import EntityKind, gene, gene_set, subject

FIELDS: Final = ("tissue", "species", "assay", "disease", "panel", "fixation",
                 "segmentation", "method")
STOPS: Final = frozenset({"tissue", "species", "assay"})
"""A difference here means the note does not apply. Elsewhere it is stated as a difference."""
MUST_KNOW: Final = ("tissue", "assay")
"""Unknown here and the note is not shown at all (the study-blocking pair, §6.3)."""


class Verdict(StrEnum):
    APPLIES = "applies"
    DIFFERS = "applies_with_difference"
    CANNOT_TELL = "cannot_tell"
    NO = "does_not_apply"


SEVERITY: Final = {v: i for i, v in enumerate(Verdict)}
USABLE: Final = (Verdict.APPLIES, Verdict.DIFFERS)
"""What an agent may use (§9). A page also shows a note about which one cannot tell, with what is missing."""


@dataclass(frozen=True)
class Match:
    verdict: Verdict
    reason: str
    differ: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


# ---- what a study, or a note, was formed under ------------------------------ #
_SPECIES = (("human", r"human|homo sapiens"), ("mouse", r"mouse|mus musculus|murine"),
            ("rat", r"rat|rattus norvegicus"))


def open_study(study: Any) -> Study | None:
    """The study by id, looked up beside the open one; None when it is not on disk."""
    if not isinstance(study, str):
        return study
    if not study:
        return None
    here = cfg.current_study()
    s = here if here.id == study else Study.open(study, data_root=here.data_root)
    return s if s.exists else None


def _species(manifest: Mapping[str, Any]) -> Condition:
    declared = str(manifest.get("species") or manifest.get("organism") or "").strip()
    text = (declared or str(manifest.get("tissue") or "")).lower()
    found = {name for name, rx in _SPECIES if re.search(rf"\b(?:{rx})\b", text)}
    if len(found) == 1:
        return Condition(found.pop(), Provenance.READ)
    return Condition(declared, Provenance.READ) if declared else UNKNOWN


def conditions_for(study: Any) -> NoteConditions:
    """Read off the study's own files. Whatever they do not say is unknown."""
    from panoscope import methods, platforms

    s = open_study(study)
    if s is None:
        return NoteConditions()
    try:
        adapter = platforms.for_study(s)
        reads, frames = adapter.reads(s), adapter.frames(s)
    except (LookupError, ValueError, OSError):   # no reader for this store: nothing is known
        return NoteConditions(species=_species(s.manifest))
    panel = next((f for f in frames if f.kind is EntityKind.GENE
                  and not f.name.startswith("detect:") and f.members), None)
    if not (method := reads.get("method", UNKNOWN)).known:       # the study's own table of markers says it
        by = {m.display_name for m in methods.recognise_inputs(s.inputs).values() if m and m.workflow == "marker-interpretation"}
        method = Condition(", ".join(sorted(by)), Provenance.READ) if by else UNKNOWN
    return NoteConditions(
        **{f: reads.get(f, UNKNOWN) for f in ("tissue", "assay", "fixation", "segmentation")}, method=method,
        disease=reads.get("disease_state", UNKNOWN), species=_species(s.manifest),
        panel=Condition(panel.digest, Provenance.READ) if panel else UNKNOWN,
        # The frame's name carries the study id, so only a declared panel name is kept.
        panel_name=str(s.manifest.get("panel_name") or ""), panel_size=len(panel.members) if panel else 0)


def conditions_of(note: Note) -> NoteConditions:
    """The note's own, else (an older file) read from the study it names, else unknown."""
    return note.conditions if note.conditions is not None else conditions_for(note.scope_ref.dataset)


def with_known(have: NoteConditions, add: Mapping[str, str] | NoteConditions,
               how: Provenance) -> NoteConditions:
    """Fill unknown conditions. What the study already says is never overwritten."""
    if isinstance(add, NoteConditions):
        add = {f: getattr(add, f).value for f in FIELDS if getattr(add, f).known}
    new = {}
    for f, value in add.items():
        if f not in FIELDS:
            raise ValueError(f"{f!r} is not a condition; one of {', '.join(FIELDS)}")
        value, old = str(value).strip(), getattr(have, f)
        if not value:
            raise ValueError(f"{f} is blank; leave it out if it is not known")
        if old.known and _norm(old.value) != _norm(value):
            raise ValueError(f"{f} is already recorded as {old.value!r}; it cannot be restated as {value!r}")
        if not old.known:
            new[f] = Condition(value, how)
    return replace(have, **new)


# ---- measured here? --------------------------------------------------------- #
def world_of(study: Any) -> MeasuredWorld:
    """What the study could measure; empty when that cannot be read."""
    from panoscope import platforms

    s = open_study(study)
    if s is None:
        return MeasuredWorld()
    with cfg.use_study(s):                    # which gene sets were tested is in the result, not in the instrument's files
        try:
            sets = frozenset(p.gene_set for c in cfg.CLUSTER_ORDER for p in enrichment.load_or_compute(c).all_tested)
        except (LookupError, ValueError, OSError):
            sets = frozenset()
    try:
        return MeasuredWorld((*platforms.for_study(s).frames(s),
                              *([Frame(EntityKind.GENE_SET, f"tested:{s.id}", sets)] if sets else ())))
    except (LookupError, ValueError, OSError):
        return MeasuredWorld()


def measured(note: Note, world: MeasuredWorld) -> tuple[Verdict, str]:
    """Were the genes and gene sets it rests on measured here? Cell types are labels, not
    measurements, so they are not asked about."""
    from panoscope.agents.evidence import pretty_set

    things = [gene(g) for g in note.subject_markers] + [gene_set(s) for s in note.subject_gene_sets]
    if not things:
        return Verdict.APPLIES, ""
    # A probe for the capability question only: ``evaluability`` reads its entities and it is
    # never stored. LITERATURE because a LAB claim cannot exist without full conditions.
    subj = subject("gene", g=things[0]) if note.subject_markers else subject("gene_set", set=things[0])
    got = evaluability(Claim(id=f"probe:{note.id}", subject=subj, predicate="means_here", object=None,
                             authority=Authority.LITERATURE, source=f"note:{note.id}", scope="lab",
                             depends_on=tuple(things[1:])), world).value
    named = ", ".join(pretty_set(e.id) if e.kind is EntityKind.GENE_SET else e.id for e in got.blocked_by)
    if got.state is Evaluable.NO_FRAME:
        return Verdict.CANNOT_TELL, f"this study does not say whether {named} could be measured"
    if got.state is Evaluable.NEVER_MEASURED:
        return Verdict.NO, f"{named} was never measured in this study"
    if got.state is Evaluable.UNDETECTABLE:
        return Verdict.NO, f"{named} was measured here, but jazzPanda gave it to no cluster"
    return Verdict.APPLIES, ""


# ---- comparing -------------------------------------------------------------- #
def _norm(v: str | None) -> str:
    # ponytail: text equality, so "breast" and "human breast cancer" differ (withheld, never
    # leaked). Compare ontology ids once intake records them.
    return " ".join(str(v).casefold().split())


def _show(c: NoteConditions, field: str) -> str:
    if field == "panel":
        return c.panel_name or (f"a {c.panel_size}-gene panel" if c.panel_size else "another panel")
    return str(getattr(c, field).value)


def compare(formed: NoteConditions, here: NoteConditions,
            requires: tuple[str, ...] = ()) -> Match:
    """Four outcomes, with every condition that decided it named."""
    differ = tuple(f for f in FIELDS if getattr(formed, f).known and getattr(here, f).known
                   and _norm(getattr(formed, f).value) != _norm(getattr(here, f).value))
    unknown = tuple(f for f in FIELDS if not (getattr(formed, f).known and getattr(here, f).known))
    said = "; ".join(f"{f} differs (noted in {_show(formed, f)}, this study is {_show(here, f)})"
                     for f in differ)
    if set(differ) & (STOPS | set(requires)):
        return Match(Verdict.NO, said, differ, unknown)
    if unknown:
        gaps: dict[str, list[str]] = {}
        for f in unknown:
            gaps.setdefault("either study" if not getattr(formed, f).known and not getattr(here, f).known
                            else "where it was noted" if not getattr(formed, f).known else "this study", []).append(f)
        left = "; ".join(f"{' and '.join(filter(None, (', '.join(fs[:-1]), fs[-1])))} {'is' if len(fs) == 1 else 'are'} "
                         f"not recorded for {where}" for where, fs in gaps.items())
        return Match(Verdict.CANNOT_TELL, "; ".join(x for x in (left, said) if x), differ, unknown)
    if differ:
        return Match(Verdict.DIFFERS, said, differ)
    return Match(Verdict.APPLIES, "every recorded condition matches this study")


_CLUSTER = re.compile(r"\bc\d+\b|\b[Cc]lusters?\s+\w*\d+\b")


def cluster_specific(note: Note, text: str | None = None) -> bool:
    """Is it about a cluster? Then it means nothing in another study (§4)."""
    if text is None and (note.scope == "cluster" or note.subject_clusters):
        return True
    text = note.claim if text is None else text
    named = [c for c in (note.scope_ref.cluster, *note.subject_clusters) if c]
    return bool(_CLUSTER.search(text)) or any(
        re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text,
                  0 if c.upper() in note.subject_markers else re.I) for c in named)   # C3 is also a gene


def reaches(note: Note, study_id: str, base_dir: Any = None) -> bool:
    """Step 1, the level: may this study see the note at all?"""
    from panoscope.knowledge.levels import projects

    if note.scope_ref.dataset == study_id:
        return True
    if note.level == "project":
        return study_id in projects(base_dir).get(note.project, ())
    return note.scope == "lab"


class Here:
    """One study, as notes are judged against it. What the study says of itself, and which notes were taken back, is read once
    for all of them. The pages, the reports and the agents all go by this, so a note is never used in one place and withheld in
    another."""

    def __init__(self, study: Any, base_dir: Any = None) -> None:
        self.id = study if isinstance(study, str) else study.id
        self.study, self.base_dir = study, base_dir

    @cached_property
    def world(self) -> MeasuredWorld:
        return world_of(self.study)

    @cached_property
    def conditions(self) -> NoteConditions:
        return conditions_for(self.study)

    @cached_property
    def taken_back(self) -> frozenset[str]:
        from panoscope.agent import memory

        return frozenset(n.supersedes for n in memory.read_notes(self.base_dir) if n.relation == "retire" and n.supersedes)

    def on_hold(self, note: Note) -> str:
        """Why a claim is on hold although nobody withdrew it by name: what it was written from was taken back, here or by the
        lab that it came from. ponytail: one source taken back holds a note made from several; a person can save it again."""
        from panoscope.knowledge.levels import trace
        from panoscope.knowledge.packs import withdrawn_reason

        if note.derived_from and not self.taken_back.isdisjoint(trace(note.id, self.base_dir)):
            return "the note it was written from was taken back"
        return withdrawn_reason(note, self.base_dir)

    def judge(self, note: Note, inactive: str = "") -> tuple[Verdict, str]:
        """Measured, then conditions. The more restrictive answer stands; every reason is kept."""
        if why := inactive or self.on_hold(note):
            return Verdict.NO, why
        found = [measured(note, self.world)]
        if note.scope_ref.dataset == self.id:                    # it holds where it was made; what was not measured is still said
            return Verdict.APPLIES, "; ".join(x for x in ("it was noted in this study", found[0][1]) if x)
        if cluster_specific(note):
            found.append((Verdict.NO, "it is about a cluster, which means nothing in another study"))
        else:
            m = compare(conditions_of(note), self.conditions, note.requires)
            found.append((m.verdict, m.reason))
        worst = max((v for v, _ in found), key=SEVERITY.get)
        kept = [r for v, r in found if r and (v is not Verdict.APPLIES or worst is Verdict.APPLIES)]
        return worst, "; ".join(kept)

    def shows(self, note: Note, verdict: Verdict | None = None) -> bool:
        """Does the note stand on this study's pages and in its report? Where one cannot tell, it stands there with what is
        missing (:meth:`noted_elsewhere`), unless that is the tissue or the assay."""
        if note.scope_ref.dataset == self.id:                    # made here, so there is nothing to compare
            return not (note.derived_from and self.on_hold(note))
        if verdict is None:
            verdict = self.judge(note)[0] if reaches(note, self.id, self.base_dir) else Verdict.NO
        return verdict in USABLE or verdict is Verdict.CANNOT_TELL and all(
            getattr(c, f).known for c in (conditions_of(note), self.conditions) for f in MUST_KNOW)

    def differs(self, note: Note) -> str:
        """What is different, or not known, for a note from another study. It stands wherever such a note is shown (§9)."""
        verdict, why = (Verdict.APPLIES, "") if note.scope_ref.dataset == self.id else self.judge(note)
        return "" if verdict is Verdict.APPLIES else why

    def noted_elsewhere(self, note: Note) -> str:
        """The same, after the study it comes from; "" for a note of this study."""
        if note.scope_ref.dataset == self.id:
            return ""
        where = note.scope_ref.dataset or (f"{note.lab}'s lab" if note.lab else "a study that is not named")
        return "; ".join(x for x in (f"noted in {where}", self.differs(note)) if x)


def repeated(notes: Iterable[Note], standing: Iterable[Note] | None = None) -> set[str]:
    """The notes that a later one in ``standing`` repeats: joined into it, or widened in the same words. The later one stands
    for them, so one judgement is not listed twice."""
    notes = list(notes)
    return {n.id for d in (notes if standing is None else standing) for n in notes
            if n.id in d.derived_from and (d.relation == "link" or d.claim == n.claim)}
