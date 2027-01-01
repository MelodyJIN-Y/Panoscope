"""The bench: approved tests run on one study's data, their results filed in a case.

An agent chooses a test. Code builds what the test reads, runs it, checks that every
prediction was stored first, and files the result. The same request returns the stored
result. :func:`recheck` repeats a finished case without a model.

**The donor is the replicate.** Two samples of one person are not two people, and neither are
their cells, so what a test calls a sample is always one donor. Donors go by a code (D1, D2),
because a test's result reaches a model and the names of patients may not.
"""

from __future__ import annotations

import inspect
import json
import threading
import zlib
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import cached_property, lru_cache
from itertools import count
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from panoscope import tests_library
from panoscope.agent.data import by_name, by_place, genes_of, in_pieces, read_table
from panoscope.agents.evidence import Book, Fact, plain, pretty_set
from panoscope.agents.words import units_in
from panoscope.analyses.spec import DONOR_CODE, region_name
from panoscope.cases import view
from panoscope.cases.store import OVERTAKEN, Case, CaseError, Entry, test_key, units_of
from panoscope.data.study import Study
from panoscope.pipeline import decisions
from panoscope.tests_library._spatial import positions, split
from panoscope.tests_library.base import CannotRun, Outcome, TestContext, TestResult
from panoscope.types.subject import SHAPES


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def when(at: str) -> str:
    """A time of the record as people read it. It names its zone: in Melbourne the morning is still the day before in UTC."""
    return at[:16].replace("T", " ") + (" UTC" if at.endswith(("+00:00", "Z")) else "")


#: How many values (cells times genes) the tests hold at once: every cell of a small panel, 40,000 cells of one with 5,000
#: genes. With another number they would read other cells, and a signed case would not repeat.
MOST_VALUES = 200_000_000


@lru_cache(maxsize=8)
def _size(table: Path, changed: int) -> tuple[int, int]:
    return pq.ParquetFile(table).metadata.num_rows, 1 + len(genes_of(table))


def cells_read(study: Study) -> tuple[int, int]:
    """Of how many cells the tests can read the genes, and of how many they do at most: a cell in no cluster is not read."""
    table = study.viz / "expr.parquet"
    rows, columns = _size(table, table.stat().st_mtime_ns) if table.is_file() else (0, 1)
    return rows, min(rows, MOST_VALUES // columns)


def said_of_cells(study: Study) -> str:
    """The same for a person, or nothing when the tests read every cell."""
    (rows, n), of = cells_read(study), study.manifest.get("n_cells") or 0
    if not n or n >= max(rows, of):
        return ""
    return (f"A test that needs the genes of single cells reads at most {n:,} of the {max(rows, of):,} cells: "
            + ("an even share of every cluster in every sample." if n < rows else "those with exported genes."))


@dataclass
class Bench:
    study: Study
    book: Book
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _made: dict[tuple[str, bool], dict[str, Any]] = field(default_factory=dict, repr=False)    # see _by_donor

    # -------------------------------------------------------- what a test may read
    @cached_property
    def cells(self) -> pd.DataFrame | None:
        """Every cell of the study, with its real sample name; a test gets neither."""
        with suppress(FileNotFoundError):
            return _in_order(read_table(self.study.viz / "cells.parquet", self.study.viz / "cells.csv", "the build"))

    @cached_property
    def _tables(self) -> dict[str, Any]:
        """The study's own files. When all cells of a large panel would not fit in memory, the tests read some of them."""
        path, (rows, n) = self.study.viz / "expr.parquet", cells_read(self.study)
        of = ["cell_id", *genes_of(path)] if rows else []
        expr = None if not rows else by_name(by_place(pd.read_parquet(path, columns=of)) if n == rows else self._some(path, of, n))
        return {"cells": self.cells, "expression": _in_order(expr)}

    def _some(self, path: Path, of: list[str], n: int) -> pd.DataFrame:
        """``n`` cells: an even share of every cluster in every sample, so that a rare type keeps all it has. They are chosen
        by their names alone, never by where they lie, so they are the same each time."""
        held, groups = by_name(by_place(pd.read_parquet(path, columns=["cell_id"]))), self._groups()
        held["row"] = held.index
        if self.cells is not None:
            own = self.cells.reindex(columns=["cell_id", "sample", "cluster"])           # it may hold a row of its own, as an array of cores does
            held = held.merge(own.drop_duplicates("cell_id"), on="cell_id").replace("", np.nan)
        held = held.reindex(columns=["cell_id", "row", "sample", "cluster"])
        if held["cluster"].isna().all():
            held["cluster"] = self._given_clusters(held["cell_id"], groups)
        if (who := _who(held, groups)) is not None:         # only a package may say which sample a cell is from
            held["sample"] = who["sample"].fillna(held["sample"])
        held = held.dropna(subset=["cluster"])              # no test reads a cell that is in no cluster
        held["lot"] = [zlib.crc32(i.encode()) for i in held["cell_id"]]
        turn = held.sort_values(["lot", "cell_id"]).groupby(["sample", "cluster"], dropna=False).cumcount()
        mine = held["row"][turn.sort_values(kind="stable").index[:n]]
        return pd.concat([p[p.index.isin(mine)] for p in in_pieces(path, of)])

    def _groups(self, analysis: str = "") -> list[pd.DataFrame]:
        """Tables that say who a cell or a sample came from: this analysis's own package first, then
        the other packages, then what a person confirmed when the study was loaded."""
        own = self.study.inputs / "samples.csv"
        out = [p.groups for p in sorted(self.book.packages, key=lambda p: p.spec.analysis != analysis)]
        out += [by_name(pd.read_csv(own, dtype=str, keep_default_na=False))] if own.is_file() else []
        return [g for g in out if {"sample", "donor"} <= set(g)]

    @cached_property
    def _donor_of(self) -> dict[str, str]:
        """sample -> donor. A package may call the same people by other names, so what a person confirmed
        when the study was loaded comes last and wins."""
        return {s: d for g in self._groups() for s, d in zip(g["sample"], g["donor"]) if s and d}

    @cached_property
    def donors(self) -> dict[str, str]:
        """Each donor's name -> its code in every result. For a person's screen, never for a model. Donors
        that go by a code already keep it, so D1 is the same person everywhere."""
        names = sorted(set(self._donor_of.values()))
        kept = set(filter(DONOR_CODE.fullmatch, names))
        free = (c for i in count(1) if (c := f"D{i}") not in kept)
        return {n: n if n in kept else next(free) for n in names}

    def _by_donor(self, analysis: str, compares: bool) -> dict[str, Any]:
        """The cells, and what was counted and measured in each donor. A test that compares conditions
        needs a donor's cells in each condition apart; to any other test they are one donor."""
        key = analysis, compares
        if key not in self._made:
            self._made[key] = self._count(analysis, compares)
        return self._made[key]

    def _count(self, analysis: str, compares: bool) -> dict[str, Any]:
        groups, cells = self._groups(analysis), self._tables["cells"]
        if cells is None:                    # a package may list every cell, though not where it lies
            cells = next(self._cell_lists(groups), None)
        if cells is None:
            return {}
        cells = cells.replace("", np.nan)
        c, who = cells.reindex(columns=["cell_id", "cluster", *(x for x in ("x", "y") if x in cells)]), _who(cells, groups)
        if c["cluster"].isna().all():
            c["cluster"] = self._given_clusters(c["cell_id"], groups)
        section = cells["sample"] if "sample" in cells else who["sample"] if who is not None else None
        if "x" in c and section is not None:     # apart, or two sections of one donor would lie on each other
            c["x"] = positions(c.assign(sample=section))[:, 0]
        if who is not None:
            c["sample"], c["condition"] = who["sample"].map(self._donor_of).map(self.donors), who["condition"]
            if compares and who.groupby("donor")["condition"].nunique().gt(1).any():
                c["sample"] += " " + c["condition"]
        c = c[c["cluster"].notna()]
        out: dict[str, Any] = {"cells": c.drop(columns="condition", errors="ignore") if "x" in c and len(c) else None}
        if who is None or (c := c[c["sample"].notna()]).empty:
            return out
        condition = c.groupby("sample")["condition"].agg(lambda v: v.iloc[0] if v.nunique(dropna=False) == 1 else None)
        n = c.groupby(["sample", "cluster"]).size().rename_axis(["sample", "unit"]).reset_index(name="n_cells")
        return out | {"samples": tuple(condition.index), "by_sample": self._levels(c, condition),
                      "abundance": n.assign(condition=n["sample"].map(condition))}

    def each_donor(self, analysis: str, unit: str, gene: str = "") -> pd.DataFrame:
        """Donor by donor, for a person's screen: the condition, how many of its cells are in this cluster, out of how many,
        and the mean level of a gene in them. These are the numbers that the approved tests read. Empty when nothing says
        which donor and which condition a cell came from."""
        made, at = self._by_donor(analysis, True), ["condition", "sample"]
        if (n := made.get("abundance")) is None or (n := n.dropna(subset=at)).empty:
            return pd.DataFrame()
        wide = n.pivot_table(index=at, columns="unit", values="n_cells", fill_value=0).astype(int)
        out = pd.DataFrame({"cells": wide[unit] if unit in wide else 0, "of": wide.sum(axis=1)})
        out["share"] = out["cells"] / out["of"]
        levels = made["by_sample"]
        if gene and levels is not None:
            out["level"] = levels[(levels["gene"] == gene) & (levels["unit"] == unit)].dropna(subset=at).set_index(at)["value"]
        return out.reset_index()

    def _cell_lists(self, groups: Iterable[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        """Packages that say which cluster each cell is in, by this study's names for them."""
        return (g for g in groups if {"cell_id", "cluster"} <= set(g) and g["cluster"].isin(self.book.units).any())

    def _given_clusters(self, cell_id: pd.Series, groups: Iterable[pd.DataFrame]) -> pd.Series:
        """Clusters from a package, for a study loaded without any."""
        for g in self._cell_lists(groups):
            if g["cell_id"].is_unique:
                return cell_id.map(g.set_index("cell_id")["cluster"].replace("", np.nan))
        return pd.Series(np.nan, index=cell_id.index, dtype=object)

    @property
    def _logged(self) -> bool:
        """Whether the expression is known to be logged. Values that came already normalised have a scale nobody stated."""
        made = self.study.inputs / "conversion.json"
        return not made.is_file() or json.loads(made.read_text("utf-8"))["mapping"]["values"] == "counts"

    def _levels(self, c: pd.DataFrame, condition: pd.Series) -> pd.DataFrame | None:
        """The mean level of every gene in each donor's cells of each cluster. The log is undone first,
        because a test may add up what the clusters supply. Values of unknown scale give nothing."""
        e = self._tables["expression"]
        if e is None or not self._logged:
            return None
        genes = e.columns.drop("cell_id")
        x, at = e[genes].to_numpy(), c.set_index("cell_id")[["sample", "cluster"]].reindex(e["cell_id"])
        means = {k: np.expm1(x[i]).mean(0, dtype=float)
                 for k, i in at.reset_index(drop=True).dropna().groupby(["sample", "cluster"]).groups.items()}
        if not means:
            return None
        t = pd.DataFrame(means, index=genes.rename("gene")).rename_axis(columns=["sample", "unit"])
        return t.unstack().reset_index(name="value").assign(condition=lambda d: d["sample"].map(condition))

    @cached_property
    def _domains(self) -> tuple[pd.DataFrame, ...]:
        """The region of each cell, one table for each method that drew regions."""
        return tuple(p.groups.loc[p.groups["domain"] != "", ["cell_id", "domain"]].assign(
            domain=lambda d, spec=p.spec: [region_name(spec, x) for x in d["domain"]])
            for p in self.book.packages if p.spec.analysis == "spatial-domains"
            and {"cell_id", "domain"} <= set(p.groups) and p.groups["cell_id"].is_unique)

    def _region(self, name: str) -> str:
        """A region's full name. Each method numbers its own, so "1" is enough only when one method has it."""
        known = sorted({d for t in self._domains for d in t["domain"]})
        hits = [d for d in known if name.casefold() in (d.casefold(), d.partition(" region ")[2].casefold())]
        if known and len(hits) != 1:
            raise CannotRun(f"which region is {name!r}? There are: {', '.join(known)}")
        return hits[0] if hits else name

    @cached_property
    def _rows(self) -> dict[str, pd.DataFrame]:
        """What every imported method reported, one table for each analysis."""
        out: dict[str, list[dict[str, Any]]] = {}
        for fid, (spec, r) in self.book.rows.items():
            who = {role.name: [e.id for e in r.subject.all(role.name)] for role in SHAPES[r.subject.shape].roles}
            out.setdefault(spec.analysis, []).append(
                {"id": fid, "method": spec.name, "unit": r.unit, **{k: ";".join(v) for k, v in who.items()},
                 "statistic": r.statistic, "adjusted_p": r.adjusted_p, "direction": r.direction})
        return {a: pd.DataFrame(v) for a, v in out.items()}

    def calls(self) -> dict[str, Any]:
        """What is said of the clusters today, the biologist's word first: which share a cell type, and whose call is
        in doubt. No type is named, because a test's result reaches a reader who may not have seen the label."""
        done, judged = decisions.current(self.study.id, self.study.dir.parent), self.book.builds
        kinds: dict[str, str] = {}
        alike = {u: kinds.setdefault(plain(t).casefold(), f"type {len(kinds) + 1}") for u in self.book.units
                 if (t := decisions.call(done, u) or self.book.supplied(u))}
        put_off = {u for u in self.book.units if decisions.state(done, u) == decisions.DEFERRED}
        return {"alike": alike, "doubtful": [u for u in self.book.units if u in put_off or not decisions.call(done, u)
                                             and (u not in judged or judged[u].verdict.verify)]}

    def context(self, subject: str, analysis: str = "marker-analysis", test: str = "",
                params: Mapping[str, Any] | None = None, calls: Mapping[str, Any] | None = None) -> TestContext:
        """Everything the test may read. What the study lacks stays ``None``, and the test names it.

        What the cluster under question is called is left out, always: a test must not lean
        on the answer it is checking. ``calls``: those of an earlier run, to repeat it."""
        blind, region, calls = set(units_of(subject)), (params or {}).get("domain"), calls or self.calls()
        judged = self.book.builds            # empty when the study holds no marker result
        made = self._by_donor(analysis, bool(test) and "condition" in tests_library.get(test).CARD.params)
        rows, sets = [], {}
        for u in self.book.units:
            for name, p in self.book._sets.get(u, {}).items():
                rows.append(dict(unit=u, gene_set=name, score=p.score, leading_edge=tuple(p.drivers),
                                 usable=p.panel_hits, size=p.set_size_full, left_out=p.left_out))
                sets[name] = tuple(sorted(set(sets.get(name, ())) | set(p.drivers)))
        return TestContext(
            units=self.book.units, expression=self._tables["expression"], logged=self._logged, **made, rows=self._rows,
            domains=next((t for t in self._domains if region is None or region in set(t["domain"])), None),
            labels={u: t for u, t in calls["alike"].items() if u not in blind},
            canonical=self.book.reference,
            state=(lambda g, u: self.book.gene(g, u).state) if judged else None,
            detail=self.book.where if judged else None,
            gene_sets=sets, set_scores=pd.DataFrame(rows) if rows else None,
            names={t: plain(t) for t in self.book.reference} | {s: pretty_set(s) for s in sets},
            doubtful=frozenset(calls["doubtful"]))

    # -------------------------------------------------------------------- running
    def clean(self, test: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """Settings as the case will store them, each in one spelling. One question must have one key however it is
        asked, or a prediction could be made after its result was seen. Raises on an unknown test or setting."""
        m = tests_library.get(test)
        given = {k: v for k, v in params.items() if v not in (None, "", [])}
        if bad := sorted(set(given) - set(m.CARD.params)):
            raise CannotRun(f"{test} takes {', '.join(m.CARD.params) or 'no parameters'}; not {', '.join(bad)}")
        usual = inspect.signature(m.run).parameters
        return {k: x for k, v in given.items() if (x := self._spelled(k, v)) != usual[k].default}

    def _spelled(self, setting: str, value: Any) -> Any:
        if setting == "genes":
            return ", ".join(sorted({self.book.symbol(g) or g for g in split(value)}))
        v = " ".join(str(value).split())
        if setting == "gene":
            return self.book.symbol(v) or v
        if setting == "domain":
            return self._region(v)
        if setting == "distance_um":
            try:
                return float(v)
            except ValueError:
                raise CannotRun(f"distance_um is a number of micrometres, not {v!r}") from None
        return self._known.get(_fold(v)) or self.book.listed(v) or v

    @cached_property
    def _known(self) -> dict[str, str]:
        """Every cluster, cell type, gene set and condition here, by any way of writing it."""
        conditions = {c for g in self._groups() if "condition" in g for c in g["condition"] if c}
        return {_fold(x): x for x in (*conditions, *(s for u in self.book._sets.values() for s in u), *self.book.reference, *self.book.units)}

    def run(self, case: Case, test: str, params: Mapping[str, Any], by: str) -> tuple[Entry, bool]:
        """Run and file one test. ``True`` when this was already in the case."""
        params = self.clean(test, params)
        key = test_key(test, params)
        with self._lock:                                   # two agents never race on one case
            for e in case.of("test"):
                if e.data["key"] == key:
                    return e, True
            if not case.any_order and not any(p.data["key"] == key for p in case.of("prediction")):
                raise CaseError(f"state what each explanation predicts for {key} before it runs")
            if test not in {c.id for c in tests_library.for_analysis(case.analysis)}:
                raise CannotRun(f"{test} is not approved for {case.analysis}")
            calls = self.calls()
            r = tests_library.run(test, self.context(case.subject, case.analysis, test, params, calls), **params)
            if not self.book.stands:                       # it may have read files of the newer build, for a case on the evidence from before
                raise CaseError(OVERTAKEN)
            fact = self.book.add_test(r, self._units(case, params), self._names(r), params)
            return case.record_test(test, params, asdict(r), fact.id, by, now(), calls), False

    def _units(self, case: Case, params: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(dict.fromkeys([*units_of(case.subject),
                                    *(v for v in params.values() if isinstance(v, str) and v in self.book.units)]))

    def _names(self, r: TestResult) -> tuple[str, ...]:
        """Genes and cell types the summary names, so a sentence resting on it may name them too."""
        known = set(self.book.panel) | {g.upper() for gs in self.book.reference.values() for g in gs}
        words = {w.strip(".,;:()") for w in r.summary.split()}
        types = [t for t in self.book.reference if plain(t).lower() in r.summary.lower()]
        return tuple(sorted(w for w in words if w.upper() in known)) + tuple(t for t in types)

    def restore(self, case: Case) -> None:
        """Make a saved case's test results citable again."""
        for e in case.of("test"):
            r = result_of(e)
            self.book.add_test(r, self._units(case, e.data["params"]), self._names(r), e.data["params"])


def _fold(name: str) -> str:
    return " ".join(name.replace("_", " ").split()).casefold().removeprefix("hallmark ")


def _who(cells: pd.DataFrame, sources: Iterable[pd.DataFrame]) -> pd.DataFrame | None:
    """The sample, donor and condition of every cell, from the first table that can say. One table
    only, because two may call one donor by two names."""
    mine = cells["sample"] if "sample" in cells else pd.Series("", index=cells.index)
    for g in sources:
        g = g.replace("", np.nan)
        per = g.drop_duplicates("sample").set_index("sample").reindex(columns=["donor", "condition"])
        s = mine.where(mine.isin(per.index))
        if s.isna().all() and "cell_id" in g and g["cell_id"].is_unique:
            s = cells["cell_id"].map(g.set_index("cell_id")["sample"])
            # A team may leave cells out. They still came from the sample that the study puts them in.
            s = s.astype(object).fillna(mine.map(s.groupby(mine).agg(lambda v: v.dropna().iloc[0] if v.nunique() == 1 else np.nan)))
            if s.isna().groupby(mine).nunique().gt(1).any():
                continue                     # some cells cannot be placed, so every count would be short
        if s.notna().any():
            return per.reindex(s).set_axis(cells.index).assign(sample=s)
    return None


def result_of(e: Entry) -> TestResult:
    d = dict(e.data["result"])
    d["outcome"] = Outcome(d["outcome"])
    d["numbers"] = tuple((k, v) for k, v in d["numbers"])
    d["settings"] = tuple((k, v) for k, v in d["settings"])
    d["missing"] = tuple(d["missing"])
    return TestResult(**d)


def _in_order(t: pd.DataFrame | None) -> pd.DataFrame | None:
    """In one order, because a test that shuffles cells must give the same numbers when a file is only saved again."""
    return t if t is None or "cell_id" not in t else t.sort_values("cell_id", kind="stable", ignore_index=True)


# ------------------------------------------------------------------------------ freeze
def cited(case: Case) -> list[str]:
    """Every evidence ID the case relies on, in order."""
    out: list[str] = []
    for e in case.entries:
        out += [i for i in e.data.get("evidence", []) if isinstance(e.data.get("evidence"), list)]
        if e.kind in ("test", "quote"):
            out.append(e.data["id"])
    return list(dict.fromkeys(out))


def freeze(case: Case, bench: Bench) -> dict[str, str]:
    """The wording of every cited fact, as the biologist saw it."""
    bench.restore(case)
    restore_quotes(case, bench.book)
    return {i: view.says(i, bench.book) for i in cited(case)}


def restore_quotes(case: Case, book: Book) -> None:
    for e in case.of("quote"):
        with suppress(ValueError):               # an ID from before it held the case: two cases may have quoted the same sentence
            book.add(quote_fact(e.data, units_of(case.subject)))


def quote_fact(d: Mapping[str, Any], units: tuple[str, ...]) -> Fact:
    where = ", ".join(x for x in (d["tissue"], d["species"], d["assay"]) if x and x != "unknown") or "setting not stated"
    read = "full text" if d["read"] == "full_text" else "abstract only"
    who = f"{d['label']}, " if d.get("label") else ""                      # a case from before papers had one goes without
    return Fact(d["id"], "literature", units, f"“{d['quote']}” [{who}{d['paper']}; {where}; {read}]",
                state=d["stance"], names=tuple(d.get("names", ())), source=d["paper"])


def recheck(case: Case, study: Study) -> list[str]:
    """Repeat a case from its data, with no model. An empty list means everything came out the same."""
    out = []
    if said := case.fault():
        return [said]
    bench = Bench(study, Book(study))
    if bench.book.fingerprint != case.opened["evidence"]:
        out.append("the study's results have changed since this case was opened")
    reader = bench.book.for_reader(view.hidden_now(study))
    for e in case.of("test"):
        told = view.gives_away(e, reader, case)               # its settings and its result would tell what whoever chose it knew
        key = f"a test that is held back, because it may give away the supplied call of {' and '.join(sorted(told))}," if told else e.data["key"]
        try:
            again = json.loads(json.dumps(asdict(tests_library.run(
                e.data["test"], bench.context(case.subject, case.analysis, e.data["test"], e.data["params"], e.data.get("calls")),
                **e.data["params"])), default=str))
        except CannotRun as err:
            out.append(f"{key} can no longer run" + (f": {err}" if not told else ""))
            continue
        for part in ("version", "outcome", "summary", "numbers", "settings"):
            if again[part] != e.data["result"][part]:
                out.append(f"{key} has changed: its {part}" if told else f"{key}: {part} was {e.data['result'][part]!r}, now {again[part]!r}")
    d = case.decision
    if d:
        bench.restore(case)
        restore_quotes(case, bench.book)
        for i, text in d["facts"].items():
            if (new := view.says(i, bench.book)) != text:          # its ID can give the call away as well
                out.append(f"something cited about {' and '.join(sorted(units_in(i, reader)))} has changed; it may give away a call that "
                           "nobody has asked to see" if view.keeps_back(i, f"{text} {new}", reader, case) else f"{i} read {text!r}, now {new!r}")
        if d["verdict"] and d["verdict"] != verdict_of(bench.book, case.subject) and case.subject in view.hidden_now(study):
            out.append("what the confidence rules say of the supplied call has changed; nobody has asked to see that call")
        elif d["verdict"] and d["verdict"] != verdict_of(bench.book, case.subject):
            was, new = (f"{v['band'] or 'no level'}{', re-check' if v['verify'] else ''}, for {plain(v['label']) or 'no label'}" if v else "nothing"
                        for v in (d["verdict"], verdict_of(bench.book, case.subject)))
            out.append(f"the confidence rules gave {was}; now {new}")
    return out


def verdict_of(book: Book, subject: str) -> dict[str, Any]:
    """Band and ``verify`` from the fixed rules, for a single-cluster case; else nothing to say."""
    b = book.builds.get(subject)
    return {"band": b.verdict.band, "verify": b.verdict.verify, "label": book.supplied(subject)} if b else {}
