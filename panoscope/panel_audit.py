"""What a gene panel would miss, asked before the experiment (docs/analysis-skills.md §11).

It answers four questions about a PANEL, never about a result:

1. which cell types have no gene on it to separate them from their closest rival
2. which programs have too few genes on it to test
3. which of its genes jazzPanda gave to no cluster in earlier runs
4. which genes would fix each blind spot

It never says a panel is good. A cell type with no reference markers is one the audit cannot
speak about, and says so. Reference data chooses the question here and supplies no value.
"""

from __future__ import annotations

import csv
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from panoscope.data.study import NOT_YET_CALLED, Study
from panoscope.methods.jazzpanda_cgst import MIN_PANEL_HITS
from panoscope.platforms.xenium import is_control_annotation, is_control_probe
from panoscope.reference.gene_names import symbol_for
from panoscope.reference.sources import TISSUE_KEYS


class Finding(StrEnum):
    BLIND = "blind"                # nothing usable on the panel separates it
    HAS_GENES = "has genes"        # something does; not a promise that it is enough
    CANNOT_SAY = "cannot say"


@dataclass(frozen=True, slots=True)
class TypeAudit:
    cell_type: str
    finding: Finding
    why: str
    rival: str = ""                       # the type sharing most markers; "" when none shares any
    separating: tuple[str, ...] = ()      # its markers on the panel that the rival does not have
    would_fix: tuple[str, ...] = ()       # its markers off the panel that the rival does not have


@dataclass(frozen=True, slots=True)
class ProgramAudit:
    program: str
    finding: Finding
    size: int
    usable: int                           # members on the panel, less the no-signal genes
    would_fix: tuple[str, ...] = ()       # members off the panel, when it is blind
    needs: int = 0                        # how many more it takes to reach the floor


@dataclass(frozen=True, slots=True)
class PanelAudit:
    tissue: str
    n_genes: int
    types: tuple[TypeAudit, ...]
    programs: tuple[ProgramAudit, ...]    # empty when no gene sets were given
    no_signal: tuple[str, ...] | None     # None: no earlier run was given
    reference: str = ""
    tested: bool = False                  # the programs are those that this study's own gene-set result lists
    read_as: tuple[tuple[str, str], ...] = ()     # (a name on the list, the gene it was read as): HER2, ERBB2
    unknown: tuple[str, ...] = ()                 # names on the list that no gene known here goes by


@dataclass(frozen=True, slots=True)
class Validation:
    """Predicted against lost, over the types both could be asked about."""

    lost: tuple[str, ...]
    predicted: tuple[str, ...]
    precision: float | None               # None: nothing was predicted blind
    recall: float | None                  # None: nothing was lost
    not_asked: tuple[tuple[str, str], ...]     # (cell type, why)


def _genes(genes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(genes, str):
        raise TypeError("a gene list is needed, not one piece of text")
    return tuple(dict.fromkeys(g for g in (str(v).strip() for v in genes) if g))


def _markers(reference: object, cell_type: str) -> tuple[str, ...]:
    """From a plain mapping or a ``reference.view.View``."""
    if isinstance(reference, Mapping):
        return _genes(reference.get(cell_type, ()))
    return _genes(reference.canonical(cell_type))


def audit(panel: Iterable[str], cell_types: Iterable[str], *, tissue: str, reference: object,
          gene_sets: Mapping[str, Iterable[str]] | None = None,
          no_signal: Collection[str] | None = None, reference_name: str = "") -> PanelAudit:
    genes = tuple(g for g in _genes(panel) if not is_control_probe(g))
    if not genes:
        raise ValueError("the panel lists no genes")
    if not str(tissue or "").strip():
        raise ValueError("say which tissue the panel is for: markers differ between tissues")
    expected = _genes(cell_types)
    if not expected:
        raise ValueError("name the cell types you expect to see")
    silent = tuple(g for g in genes if g in set(no_signal)) if no_signal is not None else None
    usable = set(genes) - set(silent or ())
    marks = {t: _markers(reference, t) for t in expected}
    return PanelAudit(
        tissue, len(genes), tuple(_type(t, marks, set(genes), usable) for t in expected),
        tuple(_program(n, _genes(m), set(genes), usable) for n, m in sorted((gene_sets or {}).items())),
        silent, reference_name)


def _type(t: str, marks: Mapping[str, tuple[str, ...]], panel: set[str], usable: set[str]) -> TypeAudit:
    mine = marks[t]
    if not mine:
        return TypeAudit(t, Finding.CANNOT_SAY, "no reference markers: cannot say")

    others = {r: m for r, m in marks.items() if r != t and m}
    shared = {r: len(set(mine) & set(m)) for r, m in others.items()}
    # Closest rival: the type sharing most markers. When none shares any, the reference cannot
    # tell which is closest, and no name is made up for it.
    rival = max(sorted(shared), key=shared.get) if any(shared.values()) else ""
    apart = [g for g in mine if g not in others.get(rival, ())]
    on, off = tuple(g for g in apart if g in usable), tuple(g for g in apart if g not in panel)
    versus = f" that {rival.replace('_', ' ')} lacks" if rival else ""
    if not apart:
        return TypeAudit(t, Finding.CANNOT_SAY, f"the reference lists no marker{versus}: cannot say", rival)
    if not on:
        silent = [g for g in apart if g in panel]
        why = f"none of its markers{versus} is on the panel" if not silent else \
            (f"its only marker{'s' * (len(silent) > 1)} on the panel{versus} {'were' if len(silent) > 1 else 'was'} given to no cluster "
             f"by jazzPanda before: {', '.join(silent)}")
        return TypeAudit(t, Finding.BLIND, why, rival, (), off)
    if not others:
        return TypeAudit(t, Finding.CANNOT_SAY, "no other expected type has reference markers, so there is "
                         "no rival to separate it from: cannot say", "", on, off)
    held = f"{len(on)} marker{'s' * (len(on) > 1)} on the panel{versus}"
    return TypeAudit(t, Finding.HAS_GENES, held if rival else f"{held}; the reference does not show which type is closest",
                     rival, on, off)


def _program(name: str, members: tuple[str, ...], panel: set[str], usable: set[str]) -> ProgramAudit:
    n = len(set(members) & usable)
    if not members:
        return ProgramAudit(name, Finding.CANNOT_SAY, 0, 0)
    if n >= MIN_PANEL_HITS:
        return ProgramAudit(name, Finding.HAS_GENES, len(members), n)
    return ProgramAudit(name, Finding.BLIND, len(members), n, tuple(g for g in members if g not in panel),
                        MIN_PANEL_HITS - n)


def _tested(study: Study) -> tuple[ProgramAudit, ...]:
    """The programs that the study's gene-set result lists, by its own counts. It does not say which genes would help."""
    from panoscope.agent import config as cfg
    from panoscope.agent import enrichment
    from panoscope.agents.evidence import pretty_set

    with cfg.use_study(study):
        try:
            found = {p.gene_set: p for c in cfg.CLUSTER_ORDER for p in enrichment.load_or_compute(c).all_tested}
        except (LookupError, ValueError, OSError):
            return ()
    return tuple(ProgramAudit(pretty_set(name), Finding.BLIND if p.panel_hits < MIN_PANEL_HITS else Finding.HAS_GENES,
                              p.set_size_full, p.panel_hits, needs=max(0, MIN_PANEL_HITS - p.panel_hits))
                 for name, p in sorted(found.items()))


def validate(full_table: pd.DataFrame, panel: Iterable[str], *, reference: object,
             no_signal: Collection[str] = (), fold: float = 2.0, floor: float = 0.1) -> Validation:
    """Cut whole-transcriptome data to a panel; compare predicted blind spots with real losses.

    ``full_table``: mean expression, one row per gene, one column per cell type. A type is LOST
    when the full table has a gene at least ``fold`` times higher in it than in its closest rival
    (the best-correlated type) and at least ``floor``, and the panel keeps none of them.
    ``reference`` must not come from this table, or the check would test itself.
    """
    t = full_table
    if t.shape[1] < 2 or not len(t) or t.index.has_duplicates or t.columns.has_duplicates:
        raise ValueError("the table needs one row per gene and at least two cell types, none repeated")
    values = t.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("mean expression must be zero or more, with nothing missing")
    if fold <= 1 or floor <= 0:
        raise ValueError("fold must be above 1 and floor above 0")
    kept = set(_genes(panel)) - set(no_signal)
    if not kept & set(t.index):
        raise ValueError("no usable panel gene is in the table: are the gene names of the same kind?")
    near = np.log1p(t).corr().to_numpy(copy=True)
    np.fill_diagonal(near, -np.inf)
    near = np.nan_to_num(near, nan=-np.inf)
    lost, not_asked = set(), {}
    for i, ct in enumerate(t.columns):
        a, b = values[:, i], values[:, int(near[i].argmax())]
        telling = set(t.index[(a >= floor) & (a >= fold * b)])
        if not telling:
            not_asked[str(ct)] = "not separable even with every gene"
        elif not telling & kept:
            lost.add(str(ct))
    said = audit(panel, map(str, t.columns), tissue="validation", reference=reference, no_signal=no_signal)
    for a in said.types:
        if a.finding is Finding.CANNOT_SAY:
            not_asked.setdefault(a.cell_type, a.why)
    lost -= set(not_asked)
    predicted = {a.cell_type for a in said.types if a.finding is Finding.BLIND} - set(not_asked)
    hits = len(lost & predicted)
    return Validation(tuple(sorted(lost)), tuple(sorted(predicted)), hits / len(predicted) if predicted else None,
                      hits / len(lost) if lost else None, tuple(sorted(not_asked.items())))


# ---- words --------------------------------------------------------------------- #
def _some(genes: tuple[str, ...], n: int = 8) -> str:
    return ", ".join(genes[:n]) + (f" and {len(genes) - n} more" if len(genes) > n else "")


def render(a: PanelAudit) -> str:
    a = replace(a, types=tuple(replace(t, cell_type=t.cell_type.replace("_", " "), rival=t.rival.replace("_", " "))
                               for t in a.types))
    out = ["# What this panel would miss", "",
           f"{a.n_genes} genes, for {a.tissue}." + (f" Markers from {a.reference}." if a.reference else ""), ""]
    if a.read_as:
        out += [f"Read by another name: {_some(tuple(f'{g} as {n}' for g, n in a.read_as), 20)}.", ""]
    if a.unknown:
        out += [f"Counted as genes, but not known here, please check: {_some(a.unknown, 20)}.", ""]
    out += ["## Cell types with nothing to separate them from their closest rival", ""]
    blind = [t for t in a.types if t.finding is Finding.BLIND]
    for t in blind:
        out.append(f"- **{t.cell_type}**: {t.why}." + (f" Would fix it: {_some(t.would_fix)}." if t.would_fix
                                                        else " The reference lists no gene that would fix it."))
    if not blind:                         # "none found" would read as a clean bill where nothing was compared
        checked = any(t.rival for t in a.types if t.finding is Finding.HAS_GENES)
        out.append("- None found among the types that could be checked." if checked else
                   "- None of these types could be checked." if any(t.rival for t in a.types) else
                   "- No rival is known for any of these types, so this could not be checked.")
    unsure = [t for t in a.types if t.finding is Finding.CANNOT_SAY]
    out += [f"- {t.cell_type}: {t.why}." for t in unsure]
    if rest := [t for t in a.types if t.finding is Finding.HAS_GENES]:
        out += ["", "Types with at least one separating gene. This does not show that they will be found:", ""]
        out += [f"- {t.cell_type}" + (f" against {t.rival}" if t.rival else "") + f": {_some(t.separating)}." for t in rest]
        if alone := [t.cell_type for t in rest if not t.rival]:
            who = "these types" if len(alone) == len(rest) > 1 else ", ".join(alone)
            out += ["", f"The closest rival of {who} is not known: no expected type shares a listed marker with "
                    f"{'any of them' if len(alone) > 1 else 'it'}."]
    out += ["", "## Programs with too few genes to test", ""]
    if not a.programs:
        out.append("- No gene sets were given: cannot say.")
    else:
        few = [p for p in a.programs if p.finding is Finding.BLIND]
        out += [f"- **{p.program}**: {p.usable} of {p.size} genes usable; needs {p.needs} more"
                + (f", from {_some(p.would_fix)}." if p.would_fix else ".") for p in few]
        out += [f"- {p.program}: the set lists no genes: cannot say." for p in a.programs if p.finding is Finding.CANNOT_SAY]
        out.append(f"- {len(few)} of {len(a.programs)} programs{' in the gene-set result of this study' * a.tested} fall below "
                   f"{MIN_PANEL_HITS} usable genes." + " Nothing is said about a program that it does not list." * a.tested)
    out += ["", "## Genes that jazzPanda gave to no cluster in earlier runs", ""]
    out.append("- No earlier run was given: cannot say." if a.no_signal is None else
               f"- {len(a.no_signal)} of {a.n_genes}: {_some(a.no_signal, 60)}. Each was measured, so this does not show that a "
               "probe failed." if a.no_signal else "- None in the runs given.")
    return "\n".join(out) + "\n"


# ---- a study's own panel, and the command line ---------------------------------- #
def read_gmt(path: Path | str) -> dict[str, tuple[str, ...]]:
    """Gene sets in the usual GMT layout: name, description, genes, tab separated."""
    out = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            name, *rest = line.split("\t")
            if len(rest) < 2 or name in out:
                raise ValueError(f"{path}, line {i}: not a gene set, or a name used twice")
            out[name] = _genes(rest[1:])
    return out


#: The columns of a panel file, and the names that each goes by. 10x writes "Name", which is taken last: other tables have it too.
_COLUMNS = {"gene": ("gene", "genes", "gene_name", "symbol", "name"), "ensembl_id": ("ensembl_id",), "annotation": ("annotation",)}


def read_panel(text: str) -> pd.DataFrame:
    """The rows of a panel file: one gene a line, or a table with a column called gene. Excel writes a semicolon in many countries."""
    rows = [r for r in csv.reader(text.splitlines(), delimiter=next((d for d in "\t;" if d in text), ",")) if any(c.strip() for c in r)]
    head = [c.strip().lower().replace(" ", "_") for c in rows[0]] if rows else []
    at = {c: next((head.index(n) for n in names if n in head), None) for c, names in _COLUMNS.items()}
    if at["gene"] is None and any(len(r) > 1 for r in rows):
        raise ValueError("the gene list has several columns and none is called gene, symbol or name")
    body = rows[at["gene"] is not None:]
    at["gene"] = at["gene"] or 0
    table = pd.DataFrame({c: [r[i].strip() if i is not None and i < len(r) else "" for r in body] for c, i in at.items()}, dtype=str)
    return table[table["gene"] != ""].drop_duplicates("gene", ignore_index=True)


def read_genes(text: str) -> tuple[str, ...]:
    """The genes of a panel file. What it calls a control is none, and neither is what goes by the name of one."""
    t = read_panel(text)
    return tuple(g for g, note in zip(t["gene"], t["annotation"]) if not (is_control_probe(g) or is_control_annotation(note)))


def _known(panel: Iterable[str], known: Iterable[str],
           sets: Mapping[str, Iterable[str]] | None) -> tuple[tuple[str, ...], dict[str, tuple]]:
    """A typed list in the spelling used here, HER2 as ERBB2, and what to tell the person about its names. A name that
    nothing here knows stays. When none is known, this is no list of gene symbols, and all that could be said about it
    would be wrong."""
    known = dict.fromkeys((*(g for m in (sets or {}).values() for g in m), *known))
    names = {(symbol_for(g) or g).upper(): g for g in known} | {g.upper(): g for g in known}      # an older study may say FAM49A for CYRIA
    here = {g: names.get(g.upper()) or names.get((symbol_for(g) or g).upper()) or symbol_for(g) for g in _genes(panel)}
    if here and names and not any(here.values()):
        raise ValueError("none of its names is a gene known here. Give official symbols, such as EPCAM, one a line")
    return tuple(n or g for g, n in here.items()), {
        "read_as": tuple((g, n) for g, n in here.items() if n and n.upper() != g.upper()),
        "unknown": tuple(g for g, n in here.items() if not (n or is_control_probe(g)))}


def for_study(study: Study, *, panel: Iterable[str] | None = None, cell_types: Iterable[str] | None = None,
              gene_sets: Mapping[str, Iterable[str]] | None = None) -> PanelAudit:
    """Audit the panel of a study already loaded, with its own no-signal genes. Or, with ``panel``, one that has not
    been run yet, on the same tissue: the study then gives the markers, and the genes given to no cluster in it."""
    from panoscope import platforms
    from panoscope.agents.evidence import Book
    from panoscope.cases.view import expected_markers
    from panoscope.reference import view

    study.require()
    frames = {f.name.split(":")[0]: f.members for f in platforms.for_study(study).frames(study)}
    if "panel" not in frames:
        raise ValueError(f"{study.id} declares no panel")
    v = view.for_study(study)
    # In order of name: in the order of the clusters, the list would say which call each cluster has.
    tested = _tested(study) if gene_sets is None and panel is None else ()
    types = [t for t in cell_types or sorted({str(m.get("cell_type") or "") for m in study.unit_labels.values()})
             if t not in ("", NOT_YET_CALLED)]
    # A study that came without cell types is asked about those that its biologist expects to find.
    marks = v if types else expected_markers(Book(study))
    if not (types := types or list(marks)):
        raise ValueError("no cluster came with a cell type, and nobody said at setup which ones to expect")
    names, said = (sorted(frames["panel"]), {}) if panel is None else _known(
        panel, (*frames["panel"], *(g for t in types for g in _markers(marks, t))), gene_sets)
    a = audit(names, types,
              tissue=study.tissue or "", reference=marks, gene_sets=gene_sets,
              no_signal=frames["panel"] - frames["detect"] if "detect" in frames else None,
              reference_name=", ".join(n for n, _ in v.releases))
    return replace(a, **said, **({"programs": tested, "tested": True} if tested else {}))


def cmd_audit(study_id: str, *, cell_types: Iterable[str] | None = None, gene_sets: str | None = None,
              panel: str | None = None, tissue: str = "", species: str = "", markers: str | None = None) -> int:
    """With ``tissue``, no study is needed: the public sources and ``markers`` say what marks each cell type."""
    from panoscope.reference import view

    try:
        genes = read_genes(Path(panel).read_text(encoding="utf-8-sig")) if panel else None
        sets = read_gmt(gene_sets) if gene_sets else None
        if tissue:
            v = view.for_tissue(tissue, species, Path(markers) if markers else None)
            if not v.candidates():
                raise ValueError(f"no cell-type markers are known here for {tissue}. Give your own list with --markers, "
                                 f"or one of these tissue IDs once its source is downloaded: {', '.join(TISSUE_KEYS)}")
            genes, said = _known(genes or (), (g for t in v.candidates() for g in v.canonical(t)), sets)
            a = replace(audit(genes, cell_types or v.candidates(), tissue=tissue, reference=v, gene_sets=sets,
                              reference_name=", ".join(n for n, _ in v.releases)), **said)
        else:
            a = for_study(Study.open(study_id), panel=genes, cell_types=cell_types, gene_sets=sets)
        print(render(a))
    except (ValueError, OSError) as exc:
        print(exc)
        return 1
    return 0
