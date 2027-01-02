"""The evidence book: every fact an agent may cite, each with an ID and a code-written sentence.

An agent never types a value. It names an ID and code writes the sentence, so a number,
a measurement state or a band cannot be misquoted. IDs are deterministic:

    ERBB2@c1                 a gene in a cluster, in one of the four states
    HALLMARK_X@c8            a gene set in a cluster
    band@c8  label@c8        the call and its confidence, both refused while hidden
    sets@c8                  whether fixed rules want the gene sets of a cluster re-checked, and why
    markers@c8               how many genes mark a cluster, strongest first
    markers:Dendritic@c8     the reference markers of a cell type, looked for in a cluster
    condition:tissue         a study condition
    markers_limma:ERBB2@c1   what another method reported, from a signed result package
    test:mixture@c8#3fa2c1   a test result                  (added as it happens)
    note:<id>  quote:<id>    lab knowledge, a checked quote  (added as it happens)

Gene facts resolve for ANY gene in ANY cluster, through ``core.measure``: a gene nobody
measured is a fact too, and says so. A gene may be asked for by any name it goes by
(HER2@c1 is ERBB2@c1); a name that belongs to no gene is an error, never "not measured".
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd

from panoscope import analyses, platforms, results
from panoscope.agent import config as cfg
from panoscope.agent import data, enrichment
from panoscope.agents.words import kinds_in
from panoscope.analyses.spec import p_of, strongest_first
from panoscope.core.measure import Reading, measure
from panoscope.data.study import NOT_YET_CALLED, Study, natural_key, seen
from panoscope.pipeline import records
from panoscope.reference.gene_names import symbol_for
from panoscope.tests_library.base import TestResult
from panoscope.tests_library.rival_markers import MIN_RATE
from panoscope.types.measured import MeasuredState, MeasuredWorld
from panoscope.types.subject import SHAPES, Gate, gene, subject

FACT_KINDS = ("measured", "curated", "lab", "literature")
NOT_MARKERS = "measured but not markers of"       # said of a cell type's reference markers that do not mark a cluster


class UnknownEvidence(KeyError):
    """No such ID. The message is safe to show a model."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class Hidden(UnknownEvidence):
    """The fact exists but this reader has not been given it."""


@dataclass(frozen=True, slots=True)
class Fact:
    id: str
    kind: str                                   # one of FACT_KINDS
    units: tuple[str, ...]                      # clusters it bears on; () = the whole study
    text: str                                   # the ONLY wording in which it is shown
    state: str = ""                             # MeasuredState value, for a measurement
    values: tuple[tuple[str, float], ...] = ()  # numbers in the text, full precision
    names: tuple[str, ...] = ()                 # genes, sets, cell types it lets a sentence name
    source: str = ""                            # where a person can check it

    def __post_init__(self) -> None:
        if self.kind not in FACT_KINDS:
            raise ValueError(f"{self.id}: unknown kind {self.kind!r}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def to_no_cluster(genes: Sequence[str], lead: str) -> str:
    """Names genes that were measured and scored, and that jazzPanda gave to no cluster. Empty when there are none."""
    return f"{lead}jazzPanda gave {' and '.join(filter(None, (', '.join(genes[:-1]), genes[-1])))} to no cluster" if genes else ""


#: Written in capitals by biologists too. A word with a digit in it always is.
_CAPITALS = frozenset(("AKT", "DNA", "JAK", "KRAS", "MTOR", "MYC", "NFKB", "TGF", "TNFA", "UV", "WNT"))


_SHORT = {"emt": "epithelial mesenchymal transition", "oxphos": "oxidative phosphorylation"}     # what a biologist writes


NO_SETS = "the gene-set result lists no set for this cluster, so nothing is known of its programs"         # which is not "none is enriched"


def pretty_set(name: str) -> str:
    """``HALLMARK_UV_RESPONSE_DN`` -> ``UV response down``."""
    words = name.removeprefix("HALLMARK_").split("_")
    said = " ".join(w if w in _CAPITALS or any(map(str.isdigit, w)) else "down" if w == "DN" else w.lower() for w in words)
    return said[:1].upper() + said[1:]


class Book:
    """All facts for one study. Read-only over the build; results are appended, never edited.

    It reads the study's files as they are now. ``kept``: it takes the reading that the app's pages share."""

    def __init__(self, study: Study, *, hidden: Iterable[str] = (), kept: bool = False) -> None:
        self.study = study
        self.hidden: set[str] = set(hidden)      # clusters whose label and band are not shown
        self.bands = True                        # False for a reader who must judge without them
        self._added: dict[str, Fact] = {}
        self.look_again: Callable[[], bool] = lambda: False      # adds what the cases found since; says whether that was anything
        self._built = kept and seen(study) or study.stamp
        with cfg.use_study(study):
            # A study may hold gene sets or an imported table and no marker result.
            read = records.kept if kept else records.build_all
            self.builds = read(study) if (study.inputs / "markers_top.csv").is_file() else {}
            self.units: tuple[str, ...] = tuple(self.builds) or tuple(cfg.CLUSTER_ORDER)
            try:
                found = [enrichment.load_or_compute(c) for c in self.units]
            except FileNotFoundError:
                found = []
            self._found = {ce.cluster: ce for ce in found}
            self._sets = {ce.cluster: {p.gene_set: p for p in ce.all_tested} for ce in found}
        signed = results.for_study(study)
        self.packages = signed + results.unsigned(study, besides={p.spec.name for p in signed})

    @cached_property
    def unmarked(self) -> dict[str, str]:
        """Clusters that have cells and to which jazzPanda assigned no marker -> a sentence for the reader. Nothing can be called
        there, and it must not look as if the cluster were not in the data."""
        try:
            of = pd.read_parquet(self.study.viz / "cells.parquet", columns=["cluster"])["cluster"]
        except (OSError, ValueError):                            # no table of cells, or one that names no cluster
            return {}
        if not self.builds:
            return {}
        n = of.replace("", None).dropna().astype(str).value_counts()
        return {u: f"{u} has {n[u]:,} cells, and jazzPanda assigned no marker to it, so no cell type can be called there. It may mix "
                   "two cell types, or be part of another cluster." for u in sorted(set(n.index) - set(self.units), key=natural_key)}

    def for_reader(self, hidden: Iterable[str] = (), *, bands: bool = True) -> "Book":
        """The same facts, with other calls hidden. Added results are shared, never copied."""
        b = copy.copy(self)
        b.hidden, b.bands = set(hidden), bands
        return b

    @property
    def stands(self) -> bool:
        """Has the study neither been built again nor been given a result since this was read?"""
        return self.study.stamp == self._built

    def as_built(self) -> "Book":
        """The study as a new reading would hold it, without what the cases of this session added."""
        b = self.for_reader()
        b._added = {}
        return b

    # ------------------------------------------------------------------ genes
    @cached_property
    def _peak(self) -> dict[str, list[tuple[str, Any]]]:
        """Gene (upper) -> [(cluster, item)] wherever the method reported it."""
        out: dict[str, list[tuple[str, Any]]] = {}
        for u, b in self.builds.items():
            for i in b.evidence.items:
                if i.measured.carries_number:
                    for e in i.subject.entities():
                        out.setdefault(e.id.upper(), []).append((u, i))
        return out

    @cached_property
    def panel(self) -> dict[str, str]:
        """Upper-cased symbol -> the panel's own spelling. Empty when nothing says what was measured."""
        return {g.upper(): g for f in self._world.frames if f.name.startswith("panel:") for g in f.members}

    @cached_property
    def _world(self) -> MeasuredWorld:
        """What could be measured at all, with or without a marker result."""
        built = next(iter(self.builds.values()), None)
        return built.world if built else MeasuredWorld(platforms.for_study(self.study).frames(self.study))

    def where(self, symbol: str) -> str:
        """``observed_in:c1`` | ``no_signal`` | ``off_panel``: the study-wide answer. ``no_result`` for a
        gene on the panel of a study that holds no marker result, because then nobody knows."""
        hits = self._peak.get(symbol.upper())
        if hits:
            return "observed_in:" + ",".join(u for u, _ in hits)
        return "off_panel" if symbol.upper() not in self.panel else "no_signal" if self.builds else "no_result"

    def marks(self, symbol: str) -> tuple[str, ...]:
        """The clusters this gene is a marker of."""
        return tuple(u for u, _ in self._peak.get(symbol.upper(), ()))

    @cached_property
    def _cells(self) -> dict[str, dict[str, tuple[float, float]]]:
        with cfg.use_study(self.study):
            return data.in_cells()

    def mean(self, symbol: str, unit: str) -> float | None:
        """A gene's mean in a cluster's exported cells, or None when none were exported with it."""
        return self._cells.get(symbol.upper(), {}).get(unit, (None,))[0]

    def fullest(self, symbol: str) -> str:
        """The cluster whose exported cells hold the most of a gene, on average, or ""."""
        cells = self._cells.get(symbol.upper(), {})
        return max(cells, key=cells.__getitem__) if any(m for m, _ in cells.values()) else ""

    def held_here(self, symbol: str, unit: str) -> bool:
        """No marker of this cluster, and yet its exported cells hold more of the gene than those of the cluster it marks.
        A method that gives each gene to one cluster says "not a marker" here, which is not "absent"."""
        with cfg.use_study(self.study):
            return unit not in self.marks(symbol) and data.holds_more(symbol, unit, self.marks(symbol))

    def share(self, symbol: str, unit: str) -> float:
        """In how many of a cluster's exported cells a gene was found, from 0 to 1. 0 when none were exported with it."""
        return self._cells.get(symbol.upper(), {}).get(unit, (0.0, 0.0))[1]

    def mostly(self, symbol: str, unit: str) -> bool:
        return self.share(symbol, unit) > 0.5

    def found(self, symbol: str, unit: str) -> bool:
        """Whether a gene may be said to lie in the cells of a cluster. Below this, a tested gene may be called absent."""
        return self.share(symbol, unit) >= MIN_RATE

    def few(self, symbol: str, unit: str) -> bool:
        """Whether few of a cluster's exported cells hold a gene: a quarter of them at most."""
        return self.mean(symbol, unit) is not None and self.share(symbol, unit) <= 0.25

    def cells_with(self, symbol: str) -> Fact | None:
        """How many of each cluster's exported cells hold a gene, or None when none were exported with it."""
        held = sorted(((s, u) for u, (_, s) in self._cells.get(symbol.upper(), {}).items() if u in self.units), key=lambda x: (-x[0], x[1]))
        if not held:
            return None
        some, rare = [f"{u} {s:.0%}" for s, u in held if s >= MIN_RATE], [u for s, u in held if s < MIN_RATE]
        text = "; ".join([*([", ".join(some)] if some else []), *([f"under {MIN_RATE:.0%} in {', '.join(rare)}"] if rare else [])])
        return Fact(f"cells:{symbol}", "measured", tuple(self.units), f"Share of each cluster's exported cells that hold {symbol}: {text}.",
                    MeasuredState.OBSERVED.value, names=(symbol,), source="exported cells")

    def lacks(self, symbol: str, unit: str) -> bool:
        """Whether a gene may be called absent from a cluster: tested, no marker of it, and found in too few of its cells. Without
        its cells nobody knows: a method may give each gene to one cluster only."""
        return self.gene(symbol, unit).state == MeasuredState.TESTED_ABSENT.value and self.mean(symbol, unit) is not None and \
            not self.found(symbol, unit)

    @cached_property
    def _own_spelling(self) -> dict[str, str]:
        """Official symbol -> the spelling this study uses, for a panel that prints an older name."""
        return {symbol_for(g) or g: g for g in (*self.left_out, *self.panel.values())}

    def symbol(self, name: str) -> str:
        """The gene this name stands for here, or "" when no single gene goes by it."""
        n = name.strip().upper()
        if n in self.panel:
            return self.panel[n]
        if n in self.left_out:
            return n
        official = symbol_for(n)
        return self._own_spelling.get(official, official)

    @cached_property
    def genes(self) -> frozenset[str]:
        """Every gene this study has something to say about, in upper case."""
        return frozenset(self.panel) | self.left_out | {g.upper() for gs in self.reference.values() for g in gs}

    def gene(self, symbol: str, unit: str) -> Fact:
        b = self.builds.get(self.known(unit))
        sym = self.symbol(symbol)
        if not sym:
            raise UnknownEvidence(f"no single gene is called {symbol!r}; ask by the official symbol, such as ERBB2 for HER2")
        if b is None and sym.upper() in self.panel:
            raise UnknownEvidence(f"{sym} is on the panel, but this study has no marker result to say what it does in {unit}")
        fid = f"{sym}@{unit}"
        item = next((i for u, i in self._peak.get(sym.upper(), ()) if u == unit), None)
        if item is not None:
            extra = dict(item.corroborating)
            vals = {item.statistic_name: float(item.statistic)}
            text = f"{sym} is a marker of {unit}: {item.statistic_name} {item.statistic:.2f}"
            if "pearson" in extra:
                vals["pearson"] = extra["pearson"]
                text += f", correlation {extra['pearson']:.2f}"
            text += "."
            if (most := self.fullest(sym)) not in ("", *self.marks(sym)):
                vals |= {f"mean in {u}": self.mean(sym, u) for u in (unit, most)}
                text += f" Its mean in the exported cells is {self.mean(sym, unit):.2f} in {unit}, and highest in {most}, {self.mean(sym, most):.2f}."
            return Fact(fid, "measured", (unit,), text, MeasuredState.OBSERVED.value,
                        tuple(sorted(vals.items())), (sym,), item.measured.frame)
        m, vals = measure(Reading(subject("gene", g=gene(sym)), None, ""), self._world, b.reported if b else frozenset()).value.measured, {}
        if m.state is MeasuredState.TESTED_ABSENT:
            text = f"{sym} was measured but is not a marker of {unit}; it is a marker of {' and '.join(self.marks(sym))}." if self.marks(sym) \
                else f"{sym} was measured and is not a marker of {unit}."
        elif sym.upper() in self.panel:
            text = f"{sym} was measured, but jazzPanda gave it to no cluster, so that says nothing about {unit}."
        elif sym in self.left_out:
            text = f"{sym} was left out of this analysis, although the instrument measured it, so there is no result for it in {unit}."
        elif not self.panel:
            text = f"Nothing in this study says which genes were measured, so nothing can be said of {sym} in {unit}."
        else:
            text = f"{sym} is not on this panel, so its absence says nothing about {unit}."
        if sym.upper() in self.panel and self.mean(sym, unit) is not None:
            vals = {f"mean in {u}": x for u in (unit, *self.marks(sym)) if (x := self.mean(sym, u)) is not None}
            text += f" Its mean in the exported cells is {' and '.join(f'{x:.2f} {n[5:]}' for n, x in vals.items())}."
        return Fact(fid, "measured", (unit,), text, m.state.value, tuple(vals.items()), (sym,), m.frame)

    @cached_property
    def left_out(self) -> frozenset[str]:
        """Genes the instrument measured but this analysis did not include. The person can ask for them to be added."""
        return self.study.left_out - set(self.panel)

    def _marking(self, unit: str) -> list[str]:
        """The genes the method reported for a cluster, strongest first."""
        b = self.builds.get(self.known(unit))
        return [next(iter(i.subject.entities())).id for i in b.evidence.items if i.measured.carries_number] if b else []

    def top_markers(self, unit: str, n: int = 15) -> tuple[Fact, ...]:
        return tuple(self.gene(g, unit) for g in self._marking(unit)[:n])

    def markers(self, unit: str, n: int = 12) -> Fact:
        """How many genes mark a cluster, and their order: what a count or a rank must agree with."""
        found = self._marking(unit)
        if unit not in self.builds:
            raise UnknownEvidence("this study has no marker result")
        listed = found[:n]
        head = f"{len(found)} genes are markers of {unit}" if len(found) != 1 else f"One gene is a marker of {unit}"
        tail = "" if not found else f": {found[0]}" if len(found) == 1 else \
            f". The strongest {len(listed)}, in order, are {', '.join(listed)}" if len(found) > n else \
            f", strongest first: {', '.join(listed)}"
        return Fact(f"markers@{unit}", "measured", (unit,), f"{head}{tail}.", MeasuredState.OBSERVED.value if found else "",
                    (("markers", len(found)),), tuple(listed), "marker result")

    # --------------------------------------------------------------- gene sets
    def program(self, name: str, unit: str) -> Fact:
        p = self._sets.get(self.known(unit), {}).get(name.upper())
        if p is None:
            raise UnknownEvidence(f"the gene-set result lists no {name} for {unit}, which does not say that it is inactive there")
        # The method's own counts and genes. Only the floors are stricter, and then the sentence names what they leave out.
        nice, seen = pretty_set(p.gene_set), f"{p.genes_scored} of its {p.set_size_full} genes"
        vals: tuple[tuple[str, float], ...] = (("genes_measured", p.genes_scored), ("set_size", p.set_size_full))
        n, lost, named = len(p.drivers), [g for g in p.drivers if g not in p.leading_edge], p.drivers
        state = p.measured_state                  # its tier alone would call a tested, negative set untestable
        if state is MeasuredState.UNDERPOWERED and p.panel_hits < cfg.MIN_PANEL_HITS:
            text, named = f"{nice} could not be tested in {unit}: only {seen} were analysed{to_no_cluster(p.left_out, ', and ')}", p.left_out
        elif state is MeasuredState.UNDERPOWERED:
            text = (f"{nice} cannot be judged in {unit}: {seen} were analysed, and {f'only {n}' if n else 'none'} of them "
                    f"point{'s' if n == 1 else ''} to it, too few to rest on{to_no_cluster(lost, ', because ')}")
        elif state is MeasuredState.TESTED_ABSENT:
            text = f"{nice} was tested in {unit} and is not enriched there, resting on {seen}"
        elif state is MeasuredState.NEVER_MEASURED:
            text = f"{nice} has no test result in {unit}, so it says nothing either way"
        else:
            word = "enriched" if p.tier == "enriched" else "suggestive only, and needs re-checking,"
            vals += (("score", float(p.score)),)
            text = (f"{nice} is {word} in {unit} (score {p.score:.1f}), resting on {seen}"
                    f", led by {', '.join(p.drivers)}{to_no_cluster(lost, '. ')}")
        return Fact(f"{p.gene_set}@{unit}", "measured", (unit,), text + ".", state.value, vals,
                    (p.gene_set, nice, *named), p.source)

    def programs_in(self, text: str) -> tuple[str, ...]:
        """The gene sets tested anywhere in this study that a text names, as HALLMARK_HYPOXIA, as hypoxia, or as OXPHOS."""
        def bare(x: str) -> str:
            return f" {re.sub(r'[^a-z0-9]+', ' ', x.lower()).strip()} "
        said = bare(text)
        for short, full in _SHORT.items():
            said = said.replace(f" {short} ", f" {short} {full} ")
        return tuple(s for s in dict.fromkeys(x for sets in self._sets.values() for x in sets)
                     if bare(s) in said or bare(pretty_set(s)) in said)

    def programs(self, unit: str) -> tuple[Fact, ...]:
        """Every gene set tested in a cluster: the enriched ones first, by their score."""
        found = [self.program(s, unit) for s in self._sets.get(self.known(unit), {})]
        return tuple(sorted(found, key=lambda f: (f.state != MeasuredState.OBSERVED.value, "suggestive" in f.text, -dict(f.values).get("score", 0))))

    def sets(self, unit: str) -> Fact:
        """What the fixed rules say of a cluster's gene sets taken together. It names no cell type, so it is never hidden."""
        if (ce := self._found.get(self.known(unit))) is None:
            raise UnknownEvidence("this study has no gene-set result")
        if not ce.verify:
            return Fact(f"sets@{unit}", "measured", (unit,), f"Fixed rules do not ask for the gene sets of {unit} to be re-checked.", source="rubric")
        top = ce.enriched[0] if ce.enriched else None
        why = "the result lists none for it" if not ce.all_tested else "none is clearly enriched" if top is None else \
            f"only {top.genes_scored} of the {top.set_size_full} genes of the strongest, {pretty_set(top.gene_set)}, were analysed" \
            f"{to_no_cluster(top.left_out, ', and ')}" \
            if top.n_leading_edge >= cfg.MIN_LEADING_EDGE else f"only {top.n_leading_edge} genes point to the strongest, {pretty_set(top.gene_set)}"
        return Fact(f"sets@{unit}", "measured", (unit,), f"Fixed rules say the gene sets of {unit} need re-checking: {why}.",
                    values=(("genes_measured", top.genes_scored), ("set_size", top.set_size_full), ("leading", top.n_leading_edge)) if top else (),
                    names=(top.gene_set, pretty_set(top.gene_set), *top.left_out) if top else (), source="rubric")

    def against_call(self, call: str, p: Any) -> tuple[str, str]:
        """How a program stands against a cell type call, and why, by whose reference markers drive it.

        The two answer different questions, so a program fits the call or speaks against it, and never confirms it."""
        whose = {t: [g for g in p.drivers if g in genes] for t, genes in self.reference.items()}
        own = self.listed(call)
        called = {own} | kinds_in(call, self) & set(self.reference) if own else set()
        mine = [g for t in sorted(called) for g in whose[t]]
        others = "; ".join(f"{', '.join(g)} ({plain(t)})" for t, g in whose.items() if g and t not in called)
        if not called:
            return "not comparable", f"There is no list of reference markers for {plain(call)}."
        if mine:
            return "coherent", f"Coherent with {plain(call)}, through {', '.join(mine)}. That is not a second proof of the call." + (
                f" It is also driven by reference markers of other cell types: {others}." if others else "")
        if others:
            return "in tension", f"In tension with {plain(call)}: the reference markers that drive it are those of other cell types: {others}."
        return "not comparable", "None of the genes that drive it is a reference marker of a cell type here."

    # -------------------------------------------- results imported from other methods
    def methods(self, analysis: str) -> tuple[str, ...]:
        """Declared methods whose results this study holds, the built-in ones first."""
        own = ({"marker-analysis": "markers_jazzpanda"} if self.builds else {}) \
            | ({"gene-set-analysis": "genesets_jazzpanda"} if self._sets else {})
        out = [own[analysis]] if analysis in own else []
        return tuple(dict.fromkeys(out + [p.spec.name for p in self.packages if p.spec.analysis == analysis]))

    @property
    def analyses(self) -> tuple[str, ...]:
        return tuple(a for a in analyses.ANALYSES if self.methods(a))

    @cached_property
    def rows(self) -> dict[str, tuple[analyses.MethodSpec, analyses.Row]]:
        """ID -> what a signed package reported. The package's own number, never recomputed."""
        out: dict[str, tuple[analyses.MethodSpec, analyses.Row]] = {}
        for p in self.packages:
            for r in analyses.read(p.spec, p.results):
                fid = base = _row_id(p.spec, r)
                n = 1
                while fid in out:
                    n += 1
                    fid = f"{base}#{n}"           # one method may report a subject more than once
                out[fid] = (p.spec, r)
        return out

    def row(self, fid: str) -> Fact:
        spec, r = self.rows[fid]
        ids, by = _identity(r), [p for p in self.packages if p.spec is spec]
        units = tuple(u for u in self.units if u in ids or u == r.unit or self._type_of(u) in ids)
        names = tuple(dict.fromkeys([*ids, *map(plain, ids), *(e.id for e in r.subject.entities())]))
        source = f"{spec.name} result " + ("table, signed by nobody" if not all(map(results.signed_by, by)) else
                                           "package, signed with warnings" if any(map(results.cautions, by)) else "package")
        if few := next(filter(None, map(results.too_few, by)), ""):
            return Fact(fid, "measured", units, f"{spec.package} compared {called(spec, r)}, but {few}. That is too few to judge a "
                                                "change, so its numbers are not shown.", MeasuredState.UNDERPOWERED.value, (), names, source)
        text = f"{spec.package} reports {called(spec, r)}" + (f" in {r.unit}" if r.unit else "") + _made_of(r)
        text += f", {r.direction}" if spec.direction and r.direction else ""     # the number itself has no sign
        nums = [(spec.statistic, r.statistic, ".3g", "")]
        if r.direction and (x := dict(r.corroborating).get(spec.also)) is not None:
            nums.append((spec.also, x, ".3g", ""))
        if r.adjusted_p is not None:
            nums.append(("adjusted p", r.adjusted_p, ".2g", ""))
        elif not spec.smaller_is_stronger and (p := p_of(spec, r)) is not None:
            nums.append(("p", p, ".2g", " (not adjusted)"))
        text += ": " + ", ".join(f"{name} {x:{how}}{more}" for name, x, how, more in nums)
        text += "; it gave no adjusted p-value" if spec.adjusted_p and r.adjusted_p is None else ""
        return Fact(fid, "measured", units, text + ".", MeasuredState.OBSERVED.value, tuple(n[:2] for n in nums), names, source)

    def rows_about(self, analysis: str, unit: str = "", names: Iterable[str] = (), n: int = 20) -> tuple[Fact, ...]:
        """What imported methods reported on a cluster (or its cell type) and these names, strongest first."""
        return tuple(map(self.row, self.row_ids(analysis, unit, names)[:n]))

    def row_ids(self, analysis: str, unit: str = "", names: Iterable[str] = ()) -> tuple[str, ...]:
        """The same, as IDs only: a whole transcriptome in every cell type makes many rows."""
        want = {x.upper().replace("_", " ") for x in names}
        out = []
        for fid, (spec, r) in self.rows.items():
            ids = _identity(r)
            if spec.analysis != analysis or (unit and unit != r.unit and unit not in ids and self._type_of(unit) not in ids):
                continue
            shown = {e.label for e in r.subject.entities()}       # a complex may be asked for by its shown name
            if want and not want & {i.upper().replace("_", " ") for i in (*ids, *shown)}:
                continue
            out.append((*strongest_first(spec, r), fid))
        return tuple(fid for *_x, fid in sorted(out))

    def leading(self, units: Sequence[str], analysis: str, n: int) -> list[Fact]:
        """What a case on these clusters starts from: their top markers, then what other methods reported. With no
        cluster, the strongest results of the whole study."""
        return [f for u in units for f in self.top_markers(u, n)] + [*self.rows_about(analysis, *units[:1], n=n)]

    def _type_of(self, unit: str) -> str:
        return "" if unit in self.hidden else self.supplied(unit)

    def supplied(self, unit: str) -> str:
        """The supplied label, hidden or not: for code that must keep it hidden, never for a reader."""
        b = self.builds.get(unit)
        t = b.label.cell_type if b and b.label else self.study.label_for(unit) if b is None else ""
        return "" if t == NOT_YET_CALLED else t

    # -------------------------------------------------------- the call itself
    def label(self, unit: str) -> Fact:
        self._shown(unit)
        if not (t := self.supplied(unit)):
            raise UnknownEvidence(f"{unit} has no label yet")
        return Fact(f"label@{unit}", "curated", (unit,), f"The supplied label for {unit} is {plain(t)}.",
                    names=(t, plain(t)), source="annotation")

    def band(self, unit: str) -> Fact:
        self._shown(unit)
        if unit not in self.builds:
            raise UnknownEvidence("there is no confidence level: it is set from a marker result, and this study has none")
        v = self.builds[unit].verdict
        if not self.bands:
            raise Hidden("you are asked to judge this call without its confidence level")
        if not v.band:
            raise UnknownEvidence(f"nobody has proposed a cell type for {unit}, so there is no confidence level")
        t = self.supplied(unit)
        again = "Fixed rules say this needs re-checking." if v.verify else "Fixed rules do not ask for a re-check."
        if v.support and v.support.n and not v.support.ok:
            again += f" Only {v.support.k} of the label's {v.support.n} measured reference markers are markers of {unit}."
        if v.differs:
            again += f" The samples do not agree on {', '.join(v.differs)}."
        return Fact(f"band@{unit}", "measured", (unit,),
                    f"Confidence in the supplied call for {unit}, {plain(t)}, is {v.band}, set by fixed rules from the marker results. {again}",
                    names=(t, plain(t)), source="rubric")

    def markers_of(self, cell_type: str, unit: str) -> Fact:
        """How many of a cell type's reference markers this study could see, and what they did here."""
        self.known(unit)
        if not (own := self.listed(cell_type)):
            raise UnknownEvidence(f"there are no reference markers here for {cell_type!r}")
        cell_type, ref = own, self.reference[own]
        odd = [g for g in ref if not self.symbol(g)]                       # CD3 is three genes. A lab's own list may hold it
        facts = [self.gene(g, unit) for g in ref if g not in odd]
        by = {s: [f.names[0] for f in facts if f.state == s.value] for s in MeasuredState}
        t, silent = plain(cell_type), by[MeasuredState.NEVER_MEASURED]
        nowhere, left = [g for g in silent if g.upper() in self.panel], [g for g in silent if g in self.left_out]
        seen = len(facts) - len(silent) + len(nowhere)
        parts = [f"Of {len(ref)} reference markers for {t}, this panel holds {seen}"]
        for words, genes in ((f"markers of {unit}", by[MeasuredState.OBSERVED]),
                             (f"{NOT_MARKERS} {unit}", by[MeasuredState.TESTED_ABSENT]),
                             ("measured but given to no cluster by jazzPanda", nowhere),
                             ("left out of this analysis", left),
                             ("never measured", [g for g in silent if g not in (*nowhere, *left)]),
                             ("not the name of a single gene", odd)):
            if genes:
                parts.append(f"{words}: {', '.join(genes)}")
        text = "; ".join(parts) + "."
        if held := [g for g in by[MeasuredState.TESTED_ABSENT] if self.held_here(g, unit)]:
            text += (f" In the exported cells the mean of {' and '.join(held)} is higher in {unit} than in the cluster "
                     f"{'it marks' if len(held) == 1 else 'each one marks'}.")
        return Fact(f"markers:{cell_type}@{unit}", "curated", (unit,), text,
                    values=(("measured", seen), ("reference", len(ref))),
                    names=(cell_type, t, *(f.names[0] for f in facts)), source="reference")

    @cached_property
    def _reference_view(self) -> tuple[dict[str, tuple[str, ...]], tuple[tuple[str, str], ...], Callable[[str], str]]:
        from panoscope.reference import view
        with cfg.use_study(self.study):
            v = view.for_study(self.study)
            return ({c: tuple(sorted(v.canonical(c))) for c in sorted(v.candidates(), key=str.casefold) if v.canonical(c)},
                    tuple((plain(s), t) for s, t in v.synonyms()), v.key)

    @property
    def reference(self) -> dict[str, tuple[str, ...]]:
        """Cell type -> reference markers, from the study's own reference view. In order of name: a lab's list is often
        written in the order of the clusters, and would say which call each cluster has."""
        return self._reference_view[0]

    def same_type(self, a: str, b: str) -> bool:
        """Whether two names are one cell type in other words, by the rule that gives a call its reference markers."""
        key = self._reference_view[2]
        return key(a) == key(b)

    def listed(self, cell_type: str) -> str:
        """The name under which this study has reference markers for a cell type, or "" where it has none."""
        return next((t for t in self.reference if self.same_type(t, cell_type)), "")

    @property
    def synonyms(self) -> tuple[tuple[str, str], ...]:
        """(another name, cell type), from the same view."""
        return self._reference_view[1]

    # ---------------------------------------------------------------- the rest
    @cached_property
    def setting(self) -> tuple[str, ...]:
        """The study in a few lines: its conditions, what was measured, and what nobody recorded."""
        out = [f"[condition:{n}] {self.condition(n).text}" for n in ("tissue", "platform", "panel size")]
        marking = sum(1 for g in self.panel if self.where(g).startswith("observed_in"))
        out.append((f"jazzPanda gave {marking} of the panel's {len(self.panel)} genes to a cluster"
                    + (". The others were measured too, and nothing follows from their absence." if marking < len(self.panel) else ".")
                    if self.builds else
                    f"The panel has {len(self.panel)} genes. This study has no marker result, so which of them mark a "
                    "cluster is not known.")
                   + (f" {len(self.left_out)} more genes were measured by the instrument but left out of this analysis."
                      " Any other gene was never measured." if self.left_out else " A gene outside the panel was never measured."))
        if unknown := [n for n in ("fixation", "segmentation", "species", "disease") if not self.study.manifest.get(n)]:
            out.append(f"Not recorded for this study: {', '.join(unknown)}.")
        if (kind := self.study.manifest.get("species")) and not re.search("human|sapiens", str(kind), re.I):
            out.append("Genes are recognised by their human names. No code checks what is said of a gene off the panel that has none.")
        out.append("Results held: " + ("; ".join(
            f"{a} ({', '.join(analyses.SPECS[x].package for x in self.methods(a))})" for a in self.analyses) or "none") + ".")
        out += [f"{said}." for said in map(results.compared, self.packages) if said]
        if none := [a for a in analyses.ANALYSES if a not in self.analyses]:
            out.append(f"No result held for: {', '.join(none)}.")
        return (*out, *self.cautions())

    def limits(self, analysis: str) -> tuple[str, ...]:
        """What the results on this question cannot show, as their methods declare it, and what the person
        who signed an imported one was warned of."""
        return (f"This kind of result cannot show {analyses.ANALYSES[analysis].cannot_show}.",
                *(f"{analyses.SPECS[m].package} does not measure {analyses.SPECS[m].does_not_measure.rstrip('.')}."
                  for m in self.methods(analysis)),
                *self.cautions(analysis))

    def cautions(self, analysis: str = "") -> tuple[str, ...]:
        """What was known to be wrong with an imported result when a person signed it, and whether its clusters may be others."""
        those = [p for p in self.packages if analysis in ("", p.spec.analysis)]
        return (*(f"{f'When the {p.spec.package} result was checked' if results.signed_by(p) else f'About the {p.spec.package} result'}: "
                  f"{'; '.join(c).rstrip('.')}." for p in those if (c := results.cautions(p))),
                *(f"In the {p.spec.package} result, {said}." for p in those if (said := results.by_our_ids(p))))

    def condition(self, name: str) -> Fact:
        value = {"tissue": self.study.manifest.get("tissue"), "platform": self.study.manifest.get("platform"),
                 "panel size": str(len(self.panel))}.get(name)
        if name not in ("tissue", "platform", "panel size"):
            raise UnknownEvidence("study conditions are: tissue, platform, panel size")
        text = f"The study's {name} is {value}." if value else f"The study's {name} was not stated."
        return Fact(f"condition:{name}", "measured", (), text, names=(value,) if value else (), source="manifest")

    def add_test(self, r: TestResult, units: tuple[str, ...], names: tuple[str, ...] = (),
                 params: Mapping[str, Any] | None = None) -> Fact:
        """A test result becomes citable. The ID depends on what was run and what came out, never
        on the order things ran in, so it is the same in every case and after a restart."""
        key = hashlib.sha256(json.dumps([r.version, dict(params or {}), r.summary, r.numbers],
                                        sort_keys=True, default=str).encode()).hexdigest()[:6]
        return self.add(Fact(f"test:{r.test}@{'+'.join(units)}#{key}", "measured", units, r.summary, r.outcome.value,
                             r.numbers, names, f"{r.test} {r.version}"))

    def add(self, fact: Fact) -> Fact:
        old = self._added.get(fact.id)
        if old is not None and old != fact:
            raise ValueError(f"{fact.id} already exists and facts are never changed")
        self._added[fact.id] = fact
        return fact

    def note(self, i: Any) -> Fact:
        """A lab note (``knowledge.recall.Item``) as it stands now. It keeps its ID, although what is said of it can change:
        unlike a result, a person can withdraw it or another note can come to disagree."""
        from panoscope.cases.report import BASIS
        from panoscope.knowledge.conflicts import measured_otherwise

        bits = [i.said_by, f"rests on {BASIS.get(i.basis, i.basis)}", i.reason]
        if i.contested_with:
            bits.append("another note disagrees")
        bits.append(measured_otherwise(i.text, self, {u: self.supplied(u) for u in self.units if u not in self.hidden}))
        if i.literature_against:
            bits.append(f"literature against: {', '.join(f'pmid:{p}' if p.isdigit() else p for p in i.literature_against)}")
        on = tuple(dict.fromkeys(x for x in i.about if x in self.units))             # a note on c3 is not evidence on c8
        f = self._added[f"note:{i.claim_id}"] = Fact(f"note:{i.claim_id}", "lab", on, f"“{i.text}” ({'; '.join(b for b in bits if b)})",
                                                     names=i.about, source=i.said_by)
        return f

    def lab_note(self, fid: str) -> Fact:
        """A note as it stands now, whether or not this conversation has looked it up. To cite one, ``get`` asks for that first."""
        from panoscope.agent.tools import memory_base_dir
        from panoscope.knowledge.recall import recall

        held = recall(self.study, undecided_units=sorted(self.hidden), base_dir=memory_base_dir()).items
        i = next((i for i in held if i.claim_id == fid[5:]), None)
        if i is None:
            raise UnknownEvidence(f"no evidence called {fid!r}")
        if not i.usable:
            raise UnknownEvidence(f"{fid} is no evidence here: {i.reason}")
        return self.note(i)

    def get(self, fid: str) -> Fact:
        """Resolve any ID, or raise :class:`UnknownEvidence` with a message a model can act on."""
        fid = fid.strip()
        if fid in self._added:
            return self.lab_note(fid) if fid.startswith("note:") else self._added[fid]
        if fid.startswith("condition:"):
            return self.condition(fid[10:])
        if fid in self.rows:
            return self.row(fid)
        head, at, unit = fid.rpartition("@")
        found = fid.startswith(("test:", "quote:"))            # by the work on a case
        if found or not at:
            if found and self.look_again():
                return self.get(fid)
            raise UnknownEvidence(f"no evidence called {fid!r}")
        if head == "band":
            return self.band(unit)
        if head == "label":
            return self.label(unit)
        if head == "sets":
            return self.sets(unit)
        if head == "markers":
            return self.markers(unit)
        if head.startswith("markers:"):
            return self.markers_of(head[8:], unit)
        if head.upper() in self._sets.get(unit, {}):
            return self.program(head, unit)
        return self.gene(head, unit)

    def known(self, unit: str) -> str:
        """The cluster itself, or a message naming the ones there are."""
        if unit not in self.units:
            raise UnknownEvidence(f"no cluster {unit!r}; clusters are {', '.join(self.units)}")
        return unit

    def no_call(self, unit: str) -> str:
        """Why this cluster has no cell type to decide on, or nothing."""
        return "" if self.known(unit) in self.builds else (
            f"there is no call to make here: a call is made from jazzPanda’s markers, and {unit} has none")

    def _shown(self, unit: str) -> None:
        if self.known(unit) in self.hidden:
            raise Hidden(f"the supplied label and confidence for {unit} are hidden until the biologist asks to see them")

    @cached_property
    def fingerprint(self) -> str:
        """Changes when any number, state or call the book would show changes, or a table that a test reads."""
        h, inputs, viz = hashlib.sha256(), self.study.inputs, self.study.viz
        for p in (viz / "cells.csv", viz / "cells.parquet", viz / "expr.parquet", inputs / "left_out.csv", inputs / "samples.csv"):
            h.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ''}".encode())
        h.update(json.dumps(self.reference, sort_keys=True).encode())
        for u in self.units:
            if u not in self.builds:
                h.update(f"{u}:{self.supplied(u)}".encode())
            if b := self.builds.get(u):
                h.update(json.dumps([u, b.verdict.band, b.verdict.verify,
                                     b.label.cell_type if b.label else None, sorted(b.reported),
                                     [(i.subject.key, i.statistic, i.corroborating) for i in b.evidence.items]],
                                    default=str).encode())
            h.update(json.dumps({s: [p.score, p.p_value, p.q_value, p.tier, p.set_size_full, p.panel_hits, p.gc_corr, p.leading_edge,
                                     p.drivers, p.left_out] for s, p in self._sets.get(u, {}).items()}, default=str).encode())
        h.update(",".join(sorted(self.panel.values())).encode())
        for p in self.packages:
            h.update(json.dumps(p.signoff["files"], sort_keys=True).encode())
        return h.hexdigest()


def plain(cell_type: str) -> str:
    return cell_type.replace("_", " ")


def no_list(cell_type: str) -> str:
    """Why a call has no judgement of the fixed rules. Its markers are not missing: nobody has listed any for this name."""
    return f"There is no reference marker list for {plain(cell_type)} here, so the rules cannot judge it"


def called(spec: analyses.MethodSpec, r: analyses.Row) -> str:
    """What a row is about, in words. A region is only a number in its method's own table."""
    return ("region " if r.subject.shape == "niche" else "") + r.subject.display()


def _made_of(r: analyses.Row, n: int = 12) -> str:
    """The genes of a set or a module, or the cell types of a region: without them its name says little."""
    parts = [e.id for role, e in r.subject.parts if role in ("member", "component")]
    word = {"gene_set": "resting on", "module": "with", "niche": "made of"}.get(r.subject.shape)
    return f" ({word} {', '.join(map(plain, parts[:n]))}{f' and {len(parts) - n} more' if len(parts) > n else ''})" if parts and word else ""


def _identity(r: analyses.Row) -> list[str]:
    """What the row is about, without the member genes of a set or module."""
    shape = SHAPES[r.subject.shape]
    return [e.id for role, e in r.subject.parts if shape.role(role).gate is not Gate.MEMBER]


def _row_id(spec: analyses.MethodSpec, r: analyses.Row) -> str:
    return f"{spec.name}:{'~'.join(_identity(r)).replace(' ', '_')}" + (f"@{r.unit}" if r.unit else "")
