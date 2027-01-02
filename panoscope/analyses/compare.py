"""What several methods say about the same thing: agree, differ as expected, conflict, or not comparable.

Each method's rows are read as the answers they allow ("up", "down", "nothing clear"). Two
methods disagree when no answer fits both. Whether that is a conflict comes from what each
declares it looks at (``MethodSpec.looks_at``): with the same words, one of them needs
explaining; with different words, both can be right, and those words are the reason.

**Silence is not an answer.** A subject with no row in a package's table may never have been
tested, and every method says so in ``missing_row_means``. Only the study's own jazzPanda
result can be silent and still count, because the book knows what was tested.

**Agreement is not extra proof.** The methods read the same cells.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from panoscope.agent import config as cfg
from panoscope.agents.evidence import Book, UnknownEvidence
from panoscope.analyses import ANALYSES, SPECS, MethodSpec, Row
from panoscope.analyses.spec import is_complex, p_of, region_name, strongest_first
from panoscope.results import not_tested, too_few
from panoscope.types.subject import SHAPES, EntityKind

# core/reconcile.py does not fit. It compares by state and sign alone, so a row with an adjusted
# p-value of 0.9 would count as a finding; it has no "differ as expected"; and its reasons retype
# the numbers, which here may only appear in a fact's own wording.

CONFLICT, EXPECTED, AGREE, CANNOT = OUTCOMES = ("conflict", "differ as expected", "agree", "not comparable")
CLEAR_P = cfg.ENRICH_Q_MAX       # the cut-off this project already uses for a gene set
MOST, ROWS, LONG = 20, 3, 100    # for a model: subjects, rows of one method, and letters of a reason given twice
UP, DOWN, NEITHER = 1, -1, 0
WORDS = {"differential-abundance": ("more common", "less common"),
          "neighbourhood-analysis": ("more than chance", "less than chance")}
_FILLER = frozenset("A AND AT BETWEEN CLUSTER CONTRAST FOR FROM GENE HALLMARK IN MODULE OF ON OR PAIR PROGRAM REGION "
                    "SET THE TO VS WITH WITHIN".split())


@dataclass(frozen=True, slots=True)
class Reading:
    """What one method says about one subject, or what stopped it."""

    method: str                              # "markers_limma"
    package: str                             # "limma", as the package names itself
    says: str = ""                           # "up"; empty when it was stopped
    stopped: str = ""                        # why it could not speak; empty when it could
    evidence: tuple[str, ...] = ()           # IDs to show and cite, strongest first
    fits: frozenset[Any] = frozenset()       # the answers it allows: UP (or found), DOWN, NEITHER.
                                             # For a module, the genes it puts beside this one


@dataclass(frozen=True, slots=True)
class Compared:
    """One subject, and how the methods stand on it. A screen can draw it as it is."""

    about: str                               # "CD3E in c8"
    outcome: str                             # one of OUTCOMES
    why: str                                 # in words; a number is only ever shown through its evidence ID
    readings: tuple[Reading, ...]            # one for each method, the study's own first


def comparisons(book: Book, analysis: str, about: str = "") -> tuple[Compared, ...]:
    """One record for each subject that ``about`` names: conflicts first, then the strongest.
    An empty ``about`` means everything. Raises ``UnknownEvidence`` when nothing goes by that name."""
    t = _Table(book, analysis)
    if len(t.methods) < 2:
        return ()
    out = []
    for s in t.asked(about) if about.strip() else t.subjects.values():
        readings = tuple(t.reading(m, s) for m in t.methods)
        outcome, why = _judge(readings)
        out.append((OUTCOMES.index(outcome), s.strength, s.name, Compared(s.name, outcome, why, readings)))
    return tuple(c for *_, c in sorted(out, key=lambda x: x[:3]))


def compare(book: Book, analysis: str, about: str) -> str:
    """The same as text for a model. Every number is inside a fact's own wording, beside its ID."""
    found = comparisons(book, analysis, about)
    if not found:
        return "Fewer than two methods report on this, so there is nothing to compare."
    n = Counter(c.outcome for c in found)
    out = [f"{len(found)} compared: " + ", ".join(f"{n[o]} {o}" for o in OUTCOMES if n[o]) + ".",
           "The methods read the same cells, so where they agree it is not extra proof.",
           f"Clear means a p-value below {CLEAR_P:g}, or the method's own line where it gives no p-value."]
    told: set[str] = set()
    for c in found[:MOST]:
        out.append(f"\n{c.about}: {c.outcome}. {c.why}".rstrip())
        for r in c.readings:
            out += _lines(book, r, told)
    if len(found) > MOST:
        out.append(f"\n{len(found) - MOST} more are not shown. Name one gene, pair or contrast to see it.")
    return "\n".join(out)


def silence(book: Book, analysis: str, gene: str) -> tuple[str, ...]:
    """Why each imported method has no row on a gene. Never a result."""
    t, s = _Table(book, analysis), _Subject(gene, gene, "", set(), (gene,))
    return tuple(f"{SPECS[m].package}: {t._silent(SPECS[m], s)}" for m in t.packages)


def _lines(book: Book, r: Reading, told: set[str]) -> list[str]:
    """One method's part. A long reason is written once and pointed back to after that."""
    if r.stopped:
        why = "for the reason given above" if r.stopped in told else r.stopped
        if len(r.stopped) > LONG:
            told.add(r.stopped)
        return [" ".join([f"- {r.package} cannot speak to it: {why}", *(f"[{i}]" for i in r.evidence)])]
    more = len(r.evidence) - ROWS
    return [f"- {r.package}: {r.says}", *(f"  [{f.id}] {f.text}" for f in map(book.get, r.evidence[:ROWS])),
            *([f"  and {more} more of its rows"] if more > 0 else [])]


# ---------------------------------------------------------------- one method, one subject
def ways(spec: MethodSpec) -> tuple[str, ...]:
    """What this method's up and down are called, on the page and in a comparison."""
    return spec.ways or WORDS.get(spec.analysis, ("up", "down"))


def clear(spec: MethodSpec, r: Row) -> bool | None:
    """Is this row a result by the method's own measure? ``None`` when its p-value is missing."""
    if spec.adjusted_p or spec.p_value:
        p = p_of(spec, r)
        return None if p is None else p < CLEAR_P
    return spec.clear_above is not None and abs(r.statistic) > spec.clear_above


def _direction(spec: MethodSpec, rows: Sequence[tuple[str, Row]]) -> Reading:
    """The answers one method's rows allow, strongest row first. Its clear rows decide; when there
    is none, all of them do."""
    ids, two_sided = tuple(fid for fid, _ in rows), spec.signed or bool(spec.direction)
    judged = [({"up": UP, "down": DOWN}.get(r.direction, NEITHER) if two_sided else UP, c)
              for _, r in rows if (c := clear(spec, r)) is not None]
    if not judged:
        return Reading(spec.name, spec.package, stopped="its row gives no adjusted p-value", evidence=ids)
    found, leans = {way for way, clear in judged if clear}, {way for way, _ in judged}
    if len(found) > 1:
        return Reading(spec.name, spec.package, stopped="its rows for this point both ways", evidence=ids)
    up, down = ways(spec) if two_sided else ("found", "")
    if found:
        way = found.pop()
        says = {UP: up, DOWN: down, NEITHER: "no difference"}[way]
        says += "" if sum(clear for _, clear in judged) == len(rows) else ", though not in every row"
        says += ", by a p-value that is not adjusted" if spec.p_value and rows[0][1].adjusted_p is None else ""
        return Reading(spec.name, spec.package, says, evidence=ids, fits=frozenset({way}))
    lean = leans.pop() if two_sided and len(leans) == 1 else NEITHER
    says = "nothing clear" if lean == NEITHER else f"{up if lean == UP else down}, but not clearly"
    return Reading(spec.name, spec.package, says, evidence=ids,
                   fits=frozenset({NEITHER, lean} if two_sided else {NEITHER, DOWN}))


def _judge(readings: Sequence[Reading]) -> tuple[str, str]:
    """The outcome and its reason, from the answers each method allows and what each looks at."""
    speak = [r for r in readings if not r.stopped]
    if len(speak) < 2:
        return CANNOT, f"Only {speak[0].package} could speak to it." if speak else "No method could speak to it."
    looks = {r.method: SPECS[r.method].looks_at for r in speak}
    apart = [(a, b) for a, b in combinations(speak, 2) if not a.fits & b.fits]
    for a, b in apart:
        if looks[a.method] == looks[b.method]:
            return CONFLICT, (f"{a.package} and {b.package} both look at {looks[a.method]}, and no answer fits both. "
                              "Compare the settings they were run with first.")
    if apart:
        differ = dict.fromkeys(r for pair in apart for r in pair)
        return EXPECTED, ("They look at different things, so each can be right: "
                          + "; ".join(f"{r.package} looks at {looks[r.method]}" for r in differ) + ".")
    shared = sorted(x for x in frozenset.intersection(*(r.fits for r in speak)) if isinstance(x, str))
    if shared:
        return AGREE, f"Each puts it with {_some(shared)}."
    return AGREE, "" if len({r.fits for r in speak}) == 1 else "Nothing that one says rules out what another says."


# ---------------------------------------------------------------- every method, joined
@dataclass
class _Subject:
    """One thing that some method reported, with what is needed to look it up in the others."""

    name: str
    entity: str                              # its gene or gene set, or else its first name
    unit: str                                # its cluster, "" when it has none
    names: set[str]                          # everything it can be asked for by
    genes: tuple[str, ...] = ()              # what a method must have been given to speak to it
    bare: tuple = ()                         # its key without the contrast
    rows: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))      # method -> row IDs
    strength: tuple[float, float] = (math.inf, 0.0)


class _Table:
    """Every method's rows for one analysis, joined by what they are about.

    ponytail: built again on every call; keep it on the book if a whole transcriptome is slow."""

    def __init__(self, book: Book, analysis: str) -> None:
        self.book, self.analysis, self.methods = book, analysis, book.methods(analysis)
        self.own = {"marker-analysis": "markers_jazzpanda" if book.builds else "",
                    "gene-set-analysis": "genesets_jazzpanda" if book._sets else ""}.get(analysis, "")
        self.packages = {p.spec.name: p for p in book.packages if p.spec.analysis == analysis and p.spec.name != self.own}
        self.not_tested = {name: not_tested(p) for name, p in self.packages.items()}
        self.conditions = {name: set(p.groups.get("condition", ())) for name, p in self.packages.items()}      # read once: it lists every cell
        self.units = {_norm(u): u for u in book.units}
        self.spelled: dict[str, str] = {}    # what a subject can be named after -> how the study writes it
        self.subjects: dict[tuple, _Subject] = {}
        self.bare: set[tuple] = set()        # (method, subject without its contrast)
        self._add_own()
        self._add_rows()

    def _add_own(self) -> None:
        if self.own == "markers_jazzpanda":
            self.spelled = dict(self.book.panel)
            for g, hits in self.book._peak.items():
                for u, _ in hits:
                    self._own_subject(self.spelled.get(g, g), u)
        elif self.own:
            self.spelled = {_norm(x): x for sets in self.book._sets.values() for x in sets}
            for u, sets in self.book._sets.items():
                for x, p in sets.items():
                    if p.tier != "untestable":
                        self._own_subject(x, u, p.drivers)

    def _own_subject(self, name: str, unit: str, leading: Sequence[str] = ()) -> _Subject:
        genes = (name,) if self.analysis == "marker-analysis" else ()
        return self.subjects.setdefault((frozenset({_norm(name)}), _norm(unit)), _Subject(
            f"{name} in {unit}", name, unit, set(map(_norm, (name, unit, *leading))), genes))

    def _add_rows(self) -> None:
        shape = SHAPES[ANALYSES[self.analysis].shape]
        # What only one method has (Celina's cell type, histoCAT's image) is no part of what is compared.
        joined = [role for role in shape.roles if not role.many or is_complex(role)]
        rows = [(fid, spec, r) for fid, (spec, r) in self.book.rows.items() if spec.name in self.packages]
        contrasts = defaultdict(set)
        for _, spec, r in rows:
            contrasts[spec.name] |= {e.id for e in r.subject.all("contrast")}
        for fid, spec, r in rows:
            who = {role.name: [e.id for e in r.subject.all(role.name)] for role in joined}
            if "contrast" in who:
                who["contrast"] = [self._contrast(spec.name, contrasts[spec.name], who["contrast"][0])]
            if "niche" in who:
                who["niche"] = [region_name(spec, who["niche"][0])]
            key = {role: frozenset(map(_norm, names)) for role, names in who.items()}
            s = self.subjects.setdefault((*key.values(), _norm(r.unit)), _Subject(
                shape.display.format(**{k: "+".join(v) for k, v in who.items()}) + (f" in {r.unit}" if r.unit else ""),
                next(iter(who.values()))[0], r.unit, set(),
                tuple(x for role in joined if role.kind is EntityKind.GENE for x in who[role.name]),
                tuple(v for k, v in key.items() if k != "contrast") if "contrast" in key else ()))
            s.names |= set().union(*key.values(), {_norm(x) for e in r.subject.entities() for x in (e.id, e.label)},
                                   {_norm(r.unit)}) - {""}
            for name in [e.id for e in r.subject.entities()] if "hub" in who else [s.entity]:
                self.spelled.setdefault(_norm(name), name)
            s.rows[spec.name].append(fid)
            s.strength = min(s.strength, strongest_first(spec, r))
            self.bare.add((spec.name, s.bare))

    def _contrast(self, method: str, written: set[str], own: str) -> str:
        """What was compared, in words two methods can share. scCODA writes "Condition[T.treated]",
        which does not say what it was compared with, so the package's own sentence is used for it."""
        p = self.packages[method]
        said, both = p.info.get("contrast"), sum(_holds(own, c) for c in self.conditions[method]) > 1
        return own if both or len(written) > 1 or not isinstance(said, str) or not said.strip() else said

    # ------------------------------------------------------------ what one method says
    def reading(self, method: str, s: _Subject) -> Reading:
        if method == self.own:
            return self._own_reading(s)
        spec = SPECS[method]
        if self.analysis == "gene-coexpression":
            return self._module(spec, s)
        rows = sorted(((fid, self.book.rows[fid][1]) for fid in s.rows.get(method, ())),
                      key=lambda x: strongest_first(spec, x[1]))
        if not rows:
            return Reading(method, spec.package, stopped=self._silent(spec, s))
        if few := too_few(self.packages[method]):
            return Reading(method, spec.package, stopped=f"{few}, too few to judge a change", evidence=tuple(fid for fid, _ in rows))
        if self.analysis == "spatial-domains":
            return Reading(method, spec.package, "it drew this region", evidence=tuple(fid for fid, _ in rows))
        settings = self.packages[method].info.get("settings") or {}
        if spec.fixed_by and _holds(str(settings.get(spec.fixed_by, "")), s.entity) and not any(
                r.statistic for _, r in rows):
            return Reading(method, spec.package, stopped=f"{s.entity} is its reference, which it assumes does not change",
                           evidence=tuple(fid for fid, _ in rows))
        return _direction(spec, rows)

    def _own_reading(self, s: _Subject) -> Reading:
        """The study's own jazzPanda result: a finding, a tested absence, or a reason it says nothing."""
        spec, markers = SPECS[self.own], self.analysis == "marker-analysis"
        name = self.spelled.get(_norm(s.entity), s.entity)
        try:
            f = self.book.gene(name, s.unit) if markers else self.book.program(name, s.unit)
        except UnknownEvidence as e:
            return Reading(spec.name, spec.package, stopped=str(e))
        if f.state == "tested_absent":
            says, fits = "measured, but not a marker here", {NEITHER, DOWN}
        elif f.state != "observed":
            return Reading(spec.name, spec.package, stopped=f.text, evidence=(f.id,))
        elif markers or self.book._sets[s.unit][name].tier == "enriched":
            says, fits = "a marker here" if markers else "enriched", {UP}
        else:
            says, fits = "enriched, but not clearly", {UP, NEITHER}
        return Reading(spec.name, spec.package, says, evidence=(f.id,), fits=frozenset(fits))

    def _module(self, spec: MethodSpec, s: _Subject) -> Reading:
        """Methods pick different hubs, so a gene is looked for in the whole of every module."""
        gene = _norm(s.entity)
        for fid, (other, r) in self.book.rows.items():
            genes = {_norm(e.id) for e in r.subject.entities()}
            if other.name == spec.name and gene in genes:
                beside = genes - {gene}
                if not beside:
                    return Reading(spec.name, spec.package, stopped="its row names no gene beside it", evidence=(fid,))
                return Reading(spec.name, spec.package, f"it goes with {_some(sorted(beside))}", evidence=(fid,),
                               fits=frozenset(beside))
        return Reading(spec.name, spec.package, stopped=self._silent(spec, s))

    def _silent(self, spec: MethodSpec, s: _Subject) -> str:
        """Why a method has no row on a subject. Never a result."""
        if self.analysis == "spatial-domains":
            return "it draws and numbers its own regions, so none of them can be matched to this one by name"
        for g in s.genes:
            if why := self.not_tested[spec.name].get(g.upper(), "was not among the genes measured"):
                return f"{g} {why}"
        if s.bare and (spec.name, s.bare) in self.bare:
            return "it names the comparison differently, so its direction cannot be lined up"
        return f"it has no row for this. About a missing row: {spec.missing_row_means}"

    # ------------------------------------------------------------ what was asked
    def asked(self, about: str) -> list[_Subject]:
        """The subjects that hold every name in ``about``. A name nobody reports is never passed over."""
        names, rest = self._names(about)
        units, others = [self.units[n] for n in names if n in self.units], {n for n in names if n not in self.units}
        if len(rest) == 1 and not others and units and self.analysis == "marker-analysis":
            others = {self.spelled.setdefault(rest[0], rest[0])}         # a gene nobody measured is an answer too
        elif rest:
            raise UnknownEvidence(f"no result here is called {' '.join(rest)!r}. {self._examples()}")
        one = self.spelled.get(next(iter(others))) if len(others) == 1 else None
        if one and self.own and units:       # in every cluster asked about, whether or not anyone reported it there
            return [self._own_subject(one, u) for u in units]
        if one and self.analysis == "gene-coexpression" and not units:
            return [_Subject(f"{one} module", one, "", set(), (one,))]   # its module, whichever hub it is named after
        held = [s for s in self.subjects.values() if others <= s.names]
        # Some results are listed by cluster, others by its cell type.
        by = [{_norm(u), _norm(self.book._type_of(u))} - {""} for u in units]
        hits = [s for s in held if all(b & s.names for b in by)] or [s for s in held if any(b & s.names for b in by)]
        if hits:
            return hits
        if self.book.hidden & set(units) and not any(s.unit for s in self.subjects.values()):
            raise UnknownEvidence(f"these results are listed by cell type, and the label of {', '.join(units)} is hidden")
        more = " Name a cluster too, to see what each method can say about it." if self.own and not units else ""
        raise UnknownEvidence(f"no method reported anything on {about.strip()}.{more} {self._examples()}")

    def _names(self, about: str) -> tuple[list[str], list[str]]:
        """The names in what was asked, and the words left over."""
        text, names = _norm(about), []
        known = set(self.units) | set(self.spelled) | set().union(*(s.names for s in self.subjects.values()))
        for n in sorted(known, key=lambda n: (-len(n), n)):               # "T CELL" before "T"
            if n in text and re.search(pattern := rf"(?<!\w){re.escape(n)}S?(?!\w)", text):
                names.append(n)
                text = re.sub(pattern, " ", text)
        return names, [w for w in re.findall(r"\w[\w.-]*", text) if w not in _FILLER]

    def _examples(self) -> str:
        return f"Ask about a cluster, or something reported, such as {_some([s.name for s in self.subjects.values()], 3)}."


def _holds(text: str, name: str) -> bool:
    """Is this name in the text, as whole words?"""
    return re.search(rf"(?<!\w){re.escape(_norm(name))}(?!\w)", _norm(text)) is not None


def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").upper().split()).removeprefix("HALLMARK ")


def _some(names: Sequence[str], n: int = 5) -> str:
    return ", ".join(names[:n]) + (" and others" if len(names) > n else "")
