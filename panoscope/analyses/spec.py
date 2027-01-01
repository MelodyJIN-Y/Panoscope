"""What an analysis and a method must declare. Data, not logic.

An **analysis** is a question a biologist asks. A **method** is a package that produced a
result. Adding a method is a :class:`MethodSpec` plus its skill; nothing else changes.

Reading a table never recomputes anything: :func:`read` renames columns, keeps the
method's own numbers, and refuses a table it does not recognise.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import pandas as pd

from panoscope.types.subject import SHAPES, Entity, EntityKind, Gate, Role, Shape, Subject, subject

# Shapes the existing registry lacks. The first two are ordered: a change is in one cell type.
SHAPES.setdefault("gene_in_type", Shape(
    "gene_in_type", (Role("g", EntityKind.GENE), Role("ct", EntityKind.CELL_TYPE),
                     Role("contrast", EntityKind.CONTRAST)),
    display="{g} in {ct}, {contrast}"))
SHAPES.setdefault("type_change", Shape(
    "type_change", (Role("ct", EntityKind.CELL_TYPE), Role("contrast", EntityKind.CONTRAST)),
    display="{ct}, {contrast}"))
# A gene tested inside one cell type, so one gene has a row for each type.
SHAPES.setdefault("gene_within_type", Shape(
    "gene_within_type", (Role("g", EntityKind.GENE), Role("ct", EntityKind.CELL_TYPE)),
    display="{g} within {ct}"))
# A pair tested in each image alone, so one pair has a row for each image.
SHAPES.setdefault("adjacency_in_image", Shape(
    "adjacency_in_image", (Role("centre", EntityKind.CELL_TYPE), Role("neighbour", EntityKind.CELL_TYPE),
                           Role("image", EntityKind.SAMPLE, Gate.CONTEXT)),
    display="{centre} -> {neighbour} in {image}"))
# A ligand or receptor may be a complex. Each part is its own gene, because each must be measured.
SHAPES.setdefault("signal", Shape(
    "signal", (Role("ligand", EntityKind.GENE, many=True), Role("receptor", EntityKind.GENE, many=True),
               Role("source", EntityKind.CELL_TYPE), Role("target", EntityKind.CELL_TYPE)),
    display="{ligand}->{receptor} ({source}->{target})"))


@dataclass(frozen=True, slots=True)
class Rival:
    """An explanation to rule out, and the approved test that addresses it."""

    id: str                      # "mixture"
    text: str                    # "two cell types are mixed in this cluster"
    technical: bool              # an artefact, not biology
    test: str = ""               # a test id in tests_library, or "" when none exists
    literature: bool = False     # a question for papers rather than for the data


@dataclass(frozen=True, slots=True)
class Analysis:
    id: str                      # "marker-analysis"
    question: str
    prefix: str                  # method-skill prefix: "markers"
    shown_as: str                # "Cell Type Investigator"
    shape: str                   # subject shape of one result row
    case_about: str              # "a cluster"
    has_label: bool              # it judges a supplied cell-type call; only that carries a band
    rivals: tuple[Rival, ...]
    cannot_show: str             # printed with every result
    needs_conditions: bool = False     # compares conditions, so needs replicates in each
    fewest_donors: int = 2             # in each condition. With fewer, no change can be judged and no number is shown
    depends_on: tuple[str, ...] = ()   # analyses whose calls it rests on


class NotThisMethod(ValueError):
    """The table is not this method's output. Never guessed around."""


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """One package's result table, declared."""

    name: str                              # "de_deseq2" (skill: "de-deseq2")
    package: str                           # how the package names itself
    analysis: str
    roles: Mapping[str, str]               # subject role -> column holding it
    statistic: str                         # the column that is the method's own effect or score
    signed: bool                           # True when the sign of the statistic is a direction
    corroborating: tuple[str, ...]         # other numeric columns kept beside it
    required: tuple[str, ...]              # columns that identify the table
    measures: str
    looks_at: str                          # what its number is about, in a few words. Two methods with the same
                                           # words answer the same question, so only they can contradict each other
    does_not_measure: str
    assumptions: tuple[str, ...]
    missing_row_means: str                 # what a subject absent from the table tells us
    tests_everything: bool                 # True only if every measured subject gets a row
    settings_to_record: tuple[str, ...]    # settings that change the result
    citation: str                          # looked up live, with a DOI; never from memory
    source: str                            # the page the column names were read from
    adjusted_p: str = ""                   # column with the adjusted p-value, if any
    p_value: str = ""                      # the method's own p-value, only where it may give no adjusted one
    clear_above: float | None = None       # where it gives no p-value: further from zero than this is a result
    direction: str = ""                    # column with the word Up or Down, where the statistic has no sign
    fixed_by: str = ""                     # the setting naming a subject whose zero is assumed, not measured
    unit: str = ""                         # column naming the cluster, when the subject does not
    shape: str = ""                        # its own subject shape, when a row needs more than the analysis's
    list_sep: str = ";"                    # what separates the names in one cell: a gene list, or a complex
    pair_in: str = ""                      # column that spells out a complex, as in "A - (B+C)"
    forbids: tuple[str, ...] = ()          # columns whose presence means it is another method's table
    ways: tuple[str, ...] = ()             # what up and down mean here, where the words of its analysis would claim too much
    also: str = ""                         # a kept column its sentence gives beside a direction that alone can mislead

    def __post_init__(self) -> None:
        for f in ("measures", "looks_at", "does_not_measure", "assumptions", "missing_row_means", "citation",
                  "source"):
            if not getattr(self, f):
                raise ValueError(f"{self.name}: {f} is mandatory")
        if self.p_value and self.p_value not in (self.statistic, *self.corroborating):
            raise ValueError(f"{self.name}: p_value must be a column that is kept")
        if self.also and self.also not in self.corroborating:
            raise ValueError(f"{self.name}: also must be a column that is kept")
        if self.fixed_by and self.fixed_by not in self.settings_to_record:
            raise ValueError(f"{self.name}: fixed_by must be a setting that is recorded")

    @property
    def skill(self) -> str:
        return self.name.replace("_", "-")

    @property
    def smaller_is_stronger(self) -> bool:
        """Some packages report nothing but a p-value."""
        return bool(self.p_value) and self.statistic == self.p_value


@dataclass(frozen=True, slots=True)
class Row:
    """One reported result, in one shape for every method."""

    subject: Subject
    statistic: float
    corroborating: tuple[tuple[str, float], ...] = ()
    adjusted_p: float | None = None
    direction: str = ""          # "up" | "down" | "" (unsigned, or exactly zero)
    unit: str = ""               # the cluster this row is about, where one gene has a row per cluster


def recognises(spec: MethodSpec, table: pd.DataFrame) -> bool:
    cols = set(map(str, table.columns))
    return set(spec.required) <= cols and not (set(spec.forbids) & cols)


def read(spec: MethodSpec, table: pd.DataFrame) -> tuple[Row, ...]:
    """The method's table as rows. A row with no statistic is left out, never filled in, and
    counted by :func:`unreadable`. A row with a statistic but no name is refused."""
    if not recognises(spec, table):
        missing = sorted(set(spec.required) - set(map(str, table.columns)))
        raise NotThisMethod(f"not a {spec.package} table for {spec.analysis}: missing {missing}")
    shape = SHAPES[shape_of(spec)]
    roles = [r for r in shape.roles if r.name in spec.roles]
    images = {r.name: codes((str(v).strip() for v in table[spec.roles[r.name]] if not _blank(v)), "image ")
              for r in roles if r.kind is EntityKind.SAMPLE}
    out: list[Row] = []
    for rec in table.to_dict(orient="records"):
        stat = _num(rec.get(spec.statistic))
        if stat is None:
            continue
        who = {r.name: named(spec, r, rec) for r in roles}
        unit = _name(rec, spec.unit) if spec.unit else ""
        lost = [spec.roles[r.name] for r in roles if not who[r.name] and (is_complex(r) or not r.many)]
        if lost := lost + ([spec.unit] if spec.unit and not unit else []):
            raise NotThisMethod(f"a {spec.package} row has a {spec.statistic} but no {', '.join(lost)}")
        for role, code in images.items():
            who[role] = [Entity(e.kind, code[e.id]) for e in who[role]]
        out.append(Row(
            subject=subject(shape.name, **who), statistic=stat,
            corroborating=tuple(sorted((c, v) for c in spec.corroborating
                                       if (v := _num(rec.get(c))) is not None)),
            adjusted_p=_num(rec.get(spec.adjusted_p)) if spec.adjusted_p else None,
            direction=_way(spec, rec, stat), unit=unit))
    return tuple(out)


def unreadable(spec: MethodSpec, table: pd.DataFrame) -> int:
    """Rows present in the file that carry no statistic (NA). Reported, never hidden."""
    return sum(_num(v) is None for v in table[spec.statistic])


def named(spec: MethodSpec, role: Role, rec: Mapping[str, Any]) -> list[Entity]:
    """What one row names in one role: one thing, or every item of a list or a complex."""
    # In a table read as text, "NA" is a missing value, except where it could be one gene's name.
    raw = _name(rec, spec.roles[role.name], one_gene=role.kind is EntityKind.GENE and not role.many)
    if not role.many:
        return [Entity(role.kind, raw)] if raw else []
    if spec.pair_in and len(sides := str(rec[spec.pair_in]).split(" - ")) == 2:
        raw = sides[role.name == "receptor"].strip(" ()")
    parts = list(dict.fromkeys(p.strip() for p in raw.split(spec.list_sep) if p.strip()))
    whole = "+".join(parts) if is_complex(role) and len(parts) > 1 else ""       # shown as one name
    return [Entity(role.kind, p, whole) for p in parts]


def is_complex(role: Role) -> bool:
    """Several genes that act as one: each must be measured. Other lists may be empty: a set's
    leading genes, or the cell types of a region where none is common enough to be listed."""
    return role.many and role.kind is EntityKind.GENE and role.gate is Gate.REQUIRED


#: How a donor is called wherever a name may not go. It names nobody.
DONOR_CODE = re.compile(r"D\d{1,3}")


def codes(names: Iterable[str], word: str) -> dict[str, str]:
    """A neutral name for each image or donor, numbered in sorted order. The names of patients
    and samples may never reach a model, so rows and test results carry these instead."""
    return {n: f"{word}{i}" for i, n in enumerate(sorted(set(names)), 1)}


def region_name(spec: MethodSpec, region: str) -> str:
    """Each method numbers its own regions, so a region's name says whose it is."""
    return f"{spec.package} region {region}"


def p_of(spec: MethodSpec, r: Row) -> float | None:
    """The adjusted p-value, or the method's own where it gives no adjusted one."""
    if r.adjusted_p is not None or not spec.p_value:
        return r.adjusted_p
    return r.statistic if spec.smaller_is_stronger else dict(r.corroborating).get(spec.p_value)


def strongest_first(spec: MethodSpec, r: Row) -> tuple[float, float]:
    """Sort key, whichever way the method's number runs. A row that should have a p-value and
    has none goes last."""
    p = p_of(spec, r)
    if p is None:
        p = math.inf if spec.adjusted_p or spec.p_value else 0.0
    return p, r.statistic if spec.smaller_is_stronger else -abs(r.statistic)


def shape_of(spec: MethodSpec) -> str:
    from panoscope.analyses import ANALYSES
    return spec.shape or ANALYSES[spec.analysis].shape


def _way(spec: MethodSpec, rec: Mapping[str, Any], stat: float) -> str:
    if spec.direction:
        word = str(rec[spec.direction]).strip().lower()
        return word if word in ("up", "down") else ""
    return ("up" if stat > 0 else "down" if stat < 0 else "") if spec.signed else ""


def _name(rec: Mapping[str, Any], col: str, one_gene: bool = False) -> str:
    raw = "" if _blank(rec[col]) else str(rec[col]).strip()
    return "" if not one_gene and raw in ("NA", "NaN", "nan") else raw


def _blank(v: Any) -> bool:
    return v is None or v != v or not str(v).strip()


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f
