"""One method result as a folder: a team makes it, a person signs it, Panoscope reads it.

A package is a FLAT folder (no subfolders, no links)::

    package.json   how it was run:
        study               study id
        analysis, method    ids from panoscope.analyses, listed at the end of ``results check --help``
        contrast            what was compared: a sentence, or a list of condition names
                            ("" when the analysis compares none)
        package_versions    {"edgeR": "4.0.1", ...}
        settings            {name: value}; the check names each one that the method has to record
        random_seed         a whole number, or a sentence saying why there is none
        script              the script's file name in this folder
        inputs              [{"name", "sha256"}]
        genes_dropped       [{"gene", "reason"}]
        replicate_unit      "donor" | "sample" | "cell" | "none"
        published_comparison, team_checks, known_problems      free text or lists
        held_out            true keeps it out until the design is frozen (optional)
    results.csv    the method's own table, unedited
    genes.csv      gene, is_control, tested      every measured row, controls included;
                   the last two say true or false; tested may be blank when nobody knows
    groups.csv     [cell_id,] sample, donor, condition[, cluster][, domain]    per cell or per sample;
                   cell_id is the ID that the cell has in the study, and
                   domain is the region each cell was given, for spatial domains
    A cluster may have the name that the study's own files give it, or its ID in the study (c1).
    script.*       the script that made results.csv
    signoff.json   written only when a person signs

The sign-off records the sha256 of every file the person saw. It shows that nothing moved
since; it is not a cryptographic signature and does not prove who typed the name.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Container, Mapping
from functools import lru_cache
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from panoscope import analyses, platforms
from panoscope.agent.data import by_name, cell_names
from panoscope.analyses.spec import (
    SHAPES, MethodSpec, NotThisMethod, Row, named, read, recognises, shape_of, unreadable,
)
from panoscope.data.study import Study, natural_key
from panoscope.platforms.base import digest
from panoscope.platforms.xenium import is_control_probe, is_no_signal
from panoscope.types.subject import EntityKind

SIGNOFF = "signoff.json"
_IGNORED = frozenset({".DS_Store"})      # written by Finder on opening the folder
_REQUIRED = ("study", "analysis", "method", "contrast", "package_versions", "settings", "random_seed",
             "script", "inputs", "genes_dropped", "replicate_unit", "published_comparison",
             "team_checks", "known_problems")
_UNITS = ("donor", "sample", "cell", "none")
_SHA = re.compile(r"[0-9a-f]{64}")
_TRUE, _FALSE = {"true", "1", "yes"}, {"false", "0", "no"}

#: What the person checks (docs/project-plan.md §9). "No" is allowed only with a note.
CHECKLIST: dict[str, str] = {
    "data": "Is this the right data, in the right version?",
    "replicates": "Were donors, not samples or cells, used as the replicates?",
    "settings": "Do the settings suit the design?",
    "dropped": "Is everything that was dropped listed, with a reason?",
    "biology": "Is the known biology present?",
    "published": "Does it agree with published results, or is the difference explained?",
}


class PackageRefused(ValueError):
    """The package may not be signed, loaded or imported. The message says why."""


@dataclass(frozen=True, slots=True)
class Problem:
    severity: Literal["blocks", "warns"]
    text: str


@dataclass(frozen=True, slots=True, eq=False)
class Package:
    """A signed package, unchanged since. Tables are as the method and the team wrote them, all
    of it as text, so a gene called NA is not read as a missing value. One that a study holds has the
    study's IDs for its clusters (:func:`in_study`)."""

    folder: Path
    info: dict[str, Any]
    spec: MethodSpec
    results: pd.DataFrame
    genes: pd.DataFrame
    groups: pd.DataFrame
    signoff: dict[str, Any]


# ---- files --------------------------------------------------------------------- #
def _files(folder: Path) -> dict[str, Path]:
    """Every file but the sign-off. Refuses links and subfolders, so no path can lead elsewhere."""
    if folder.is_symlink():
        raise PackageRefused(f"{folder} is a link; give the real folder")
    if not folder.is_dir():
        raise PackageRefused(f"{folder} is not a folder")
    out = {}
    for p in sorted(folder.iterdir()):
        if p.name in _IGNORED:
            continue
        if p.is_symlink():
            raise PackageRefused(f"{p.name} is a link; a package holds real files only")
        if not p.is_file():
            raise PackageRefused(f"{p.name} is not a plain file; a package has no subfolders")
        if p.name != SIGNOFF:
            out[p.name] = p
    return out


def _hashes(folder: Path) -> dict[str, str]:
    return {n: digest(p) for n, p in _files(folder).items()}


def _json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PackageRefused(f"{path.name} is missing") from None
    except (OSError, ValueError) as exc:
        raise PackageRefused(f"{path.name} cannot be read: {exc}") from None
    if not isinstance(raw, dict):
        raise PackageRefused(f"{path.name} must hold named fields")
    return raw


def _csv(path: Path) -> pd.DataFrame:
    """As text, so a gene called NA or an id like 007 survives."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        raise PackageRefused(f"{path.name} is missing") from None
    except (OSError, ValueError) as exc:
        raise PackageRefused(f"{path.name} cannot be read as a table: {exc}") from None
    t = by_name(df.apply(lambda c: c.str.strip()))
    # A column of cells that is blank in every row, which R writes as NA, names none: there is one row for each sample.
    return t.drop(columns="cell_id") if "cell_id" in t and t["cell_id"].isin(["", "NA"]).all() else t


def _some(items, n: int = 5) -> str:
    items = sorted(items)
    return ", ".join(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


# ---- check --------------------------------------------------------------------- #
def check(folder: Path | str) -> tuple[Problem, ...]:
    """Everything wrong with a package, blocking problems first. Never stops at the first."""
    folder, out = Path(folder), []

    def add(severity, text):
        out.append(Problem(severity, text))

    try:
        files = _files(folder)
        info = _json(folder / "package.json")
    except PackageRefused as exc:
        return (Problem("blocks", str(exc)),)

    for k in _REQUIRED:
        if k not in info:
            add("blocks", f"package.json does not say {k!r}")
    spec = _spec(info, add)
    _run_record(info, files, spec, add)
    tables = {}
    for name in ("results", "genes", "groups"):
        try:
            tables[name] = _csv(folder / f"{name}.csv")
        except PackageRefused as exc:
            add("blocks", str(exc))
    if spec and "results" in tables and not recognises(spec, tables["results"]):
        missing = sorted(set(spec.required) - set(tables["results"].columns))
        why = f"missing columns {', '.join(missing)}" if missing else \
            f"it has {_some(set(spec.forbids) & set(tables['results'].columns))}, another method's column"
        add("blocks", f"results.csv is not a {spec.package} table: {why}")
        del tables["results"]
    rows: tuple[Row, ...] = ()
    if spec and "results" in tables:
        try:
            rows = read(spec, tables["results"])           # as it will be read once it is in the study
        except NotThisMethod as exc:
            add("blocks", f"results.csv: {exc}")
    if "genes" in tables:
        _genes(info, spec, tables["genes"], tables.get("results"), add)
    if "groups" in tables:
        _groups(info, spec, tables["groups"], add)
        if spec and spec.analysis == "spatial-domains":
            _regions(rows, tables["groups"], add)
    return tuple(sorted(out, key=lambda p: p.severity != "blocks"))


def _spec(info, add) -> MethodSpec | None:
    spec = analyses.SPECS.get(str(info.get("method")))
    if spec is None:
        if "method" in info:
            add("blocks", f"no declared method is called {info['method']!r}")
    elif info.get("analysis") != spec.analysis:
        add("blocks", f"{spec.name} belongs to {spec.analysis}, but the package says "
                      f"{info.get('analysis')!r}")
    return spec


def _run_record(info, files, spec, add) -> None:
    """Script, versions, seed, settings, inputs, and what the team says about its own run."""
    script = info.get("script")
    if script is not None and (not isinstance(script, str) or script not in files
                               or not script.startswith("script.")):
        add("blocks", f"the script {script!r} is not a file named script.* in this folder")
    versions = info.get("package_versions")
    if "package_versions" in info and not (isinstance(versions, dict) and versions
                                           and all(str(v or "").strip() for v in versions.values())):
        add("blocks", "no package versions are recorded, so the run cannot be repeated")
    seed = info.get("random_seed")
    if "random_seed" in info and (isinstance(seed, bool) or not (
            isinstance(seed, int) or (isinstance(seed, str) and seed.strip()))):
        add("blocks", "no random seed is recorded; if none was used, say why")
    settings = info.get("settings") if isinstance(info.get("settings"), dict) else {}
    if "settings" in info and not isinstance(info["settings"], dict):
        add("blocks", "settings must be named values")
    for s in spec.settings_to_record if spec else ():
        if settings.get(s) in (None, ""):
            add("blocks", f"the setting {s!r} changes a {spec.package} result and is not recorded")
    inputs = info.get("inputs")
    if "inputs" in info and not (isinstance(inputs, list) and inputs and all(
            isinstance(i, dict) and i.get("name") and _SHA.fullmatch(str(i.get("sha256")))
            for i in inputs)):
        add("blocks", "every input file needs a name and its sha256")
    for k, text in (("team_checks", "the team records no checks of its own"),
                    ("published_comparison", "no comparison with published results is recorded")):
        if k in info and not info[k]:
            add("warns", text)
    if known := info.get("known_problems"):
        add("warns", "the team reports: " + ("; ".join(map(str, known)) if isinstance(known, list)
                                             else str(known)))


def _result_genes(spec: MethodSpec, table: pd.DataFrame) -> set[str]:
    """Every gene the table names, in rows with a number or without: each gene of a list, and
    each part of a complex, because a complex was measured only if all its parts were."""
    roles = [r for r in SHAPES[shape_of(spec)].roles if r.kind is EntityKind.GENE and r.name in spec.roles]
    columns = {spec.roles[r.name] for r in roles} | ({spec.pair_in} - {""})
    return {e.id for rec in table[sorted(columns)].drop_duplicates().to_dict(orient="records")
            for r in roles for e in named(spec, r, rec)}


def _genes(info, spec, genes, results, add) -> None:
    missing = {"gene", "is_control", "tested"} - set(genes.columns)
    if missing:
        return add("blocks", f"genes.csv has no column {', '.join(sorted(missing))}")
    if not len(genes):
        return add("blocks", "genes.csv lists no genes")
    if twice := set(genes["gene"][genes["gene"].duplicated()]):
        add("blocks", f"genes.csv lists a gene more than once: {_some(twice)}")
    flags = {c: genes[c].str.lower() for c in ("is_control", "tested")}
    for c, v in flags.items():
        if bad := set(v) - _TRUE - _FALSE - ({""} if c == "tested" else set()):       # blank: nobody knows whether it was
            add("blocks", f"genes.csv: {c} must be true or false, not {_some(map(repr, bad))}")
    control = flags["is_control"].isin(_TRUE)
    measured, controls = set(genes["gene"][~control]), set(genes["gene"][control])
    tested = set(genes["gene"][~control & flags["tested"].isin(_TRUE)])
    if unmarked := {g for g in measured if is_control_probe(g)}:
        add("blocks", f"control probes are listed as genes: {_some(unmarked)}")

    dropped = info.get("genes_dropped") or []
    if not (isinstance(dropped, list) and all(isinstance(d, dict) and d.get("gene") for d in dropped)):
        add("blocks", "genes_dropped must list a gene and a reason each")
        dropped = []
    explained = {str(d["gene"]) for d in dropped if str(d.get("reason") or "").strip()}
    if bare := {str(d["gene"]) for d in dropped} - explained:
        add("blocks", f"dropped with no reason: {_some(bare)}")
    unsaid = set(genes["gene"][~control & (flags["tested"] == "")]) - explained
    if unsaid:
        add("warns", f"nothing says whether {len(unsaid)} measured gene(s) without a result were tested: {_some(unsaid)}")
    if quiet := measured - tested - explained - unsaid:
        add("warns", f"{len(quiet)} measured gene(s) were not tested and no reason is given: {_some(quiet)}")

    if spec is None or results is None:
        return
    if not len(results):
        add("blocks", "results.csv has no rows")
    elif n := unreadable(spec, results):
        add("warns", f"{n} of {len(results)} result rows carry no {spec.statistic}")
    reported = _result_genes(spec, results)
    if unknown := reported - measured - controls:
        add("blocks", f"{len(unknown)} gene(s) in the results are not in genes.csv: {_some(unknown)}")
    if bad := reported & controls:
        add("blocks", f"control probes are among the results: {_some(bad)}")
    # ponytail: per gene, not per gene and cluster; a gene missing in one cluster only is not caught.
    if spec.tests_everything and reported and (lost := tested - reported - explained):
        add("blocks", f"{len(lost)} tested gene(s) are absent from the results with no explanation, "
                      f"but {spec.package} reports every gene it tests: {_some(lost)}")


def _groups(info, spec, groups, add) -> None:
    compares = bool(spec and analyses.ANALYSES[spec.analysis].needs_conditions)
    need = {"sample", "donor"} | ({"condition"} if compares else set())
    if missing := need - set(groups.columns):
        return add("blocks", f"groups.csv has no column {', '.join(sorted(missing))}")
    if not len(groups):
        return add("blocks", "groups.csv has no rows")
    if blank := [c for c in sorted(need) if (groups[c] == "").any()]:
        add("blocks", f"groups.csv has rows with no {', '.join(blank)}")
    ids = groups.get("cell_id", pd.Series(dtype=str))
    if (nameless := int((ids == "").sum())) > 1:             # one alone is told apart from every other cell
        add("blocks", f"groups.csv has rows without a cell_id ({nameless:,} in all) beside rows with one. Give each cell the ID that it has in "
                      "the study, or take those rows out")
    if len(twice := ids[(ids != "") & ids.duplicated()]):
        add("blocks", f"groups.csv has the same cell_id more than once, such as {twice.iloc[0]}. A cell is found by its ID alone: with several "
                      "samples, put the name of its sample in front, as the study has to")
    for c in need - {"sample"}:
        if (split := groups.groupby("sample")[c].nunique()).gt(1).any():
            add("blocks", f"one sample has more than one {c}: {_some(split[split > 1].index)}")

    alike = groups["donor"].groupby(groups["donor"].str.replace(r"[\W_]+", "", regex=True).str.casefold()).unique()
    if twice := [" and ".join(sorted(v)) for v in alike if len(v) > 1]:
        add("warns", f"these donor names may stand for one person, and are counted as several: {_some(twice)}")

    unit = info.get("replicate_unit")
    n_samples, n_donors = groups["sample"].nunique(), groups["donor"].nunique()
    if "replicate_unit" in info and unit not in _UNITS:
        add("blocks", f"replicate_unit must be one of {', '.join(_UNITS)}, not {unit!r}")
    elif compares and unit in ("cell", "none"):
        add("blocks", f"replicate_unit is {unit!r}: comparing conditions needs donors as replicates")
    elif unit in ("sample", "cell") and n_donors < n_samples:
        add("blocks", f"{unit}s are used as replicates, but {n_samples} samples come from only "
                      f"{n_donors} donors; the donor is the replicate")
    if not compares:
        return
    if not info.get("contrast"):
        add("blocks", "the package does not say which conditions were compared")
    if absent := _named(info) - set(groups["condition"]):
        add("blocks", f"the contrast names conditions groups.csv does not have: {_some(absent)}")
    per = _donors(info, groups)
    if len(per) < 2:
        add("blocks", "fewer than two conditions, so there is nothing to compare")
    floor = analyses.ANALYSES[spec.analysis].fewest_donors
    for cond, n in per.items():
        if n < 3:
            add("blocks" if n < 2 else "warns", f"condition {cond!r} has {n} donor(s)"
                + ("; at least 2 are needed" if n < 2 else "; 3 or more are advised" if n >= floor else
                   f"; {floor} are needed to judge a change, so no number of this result will be shown"))


def _named(info) -> set[str]:
    """The conditions a contrast names one by one. One written as a sentence names none that code can read."""
    return set(map(str, c)) if isinstance(c := info.get("contrast"), list) else set()


def _donors(info, groups) -> pd.Series:
    """How many donors there are in each condition that was compared."""
    per = groups.groupby("condition")["donor"].nunique()
    return per[per.index.isin(named)] if (named := _named(info)) else per


def _regions(rows, groups, add) -> None:
    """A region is only a name until the cells in it are known."""
    if "domain" not in groups or "cell_id" not in groups:
        return add("warns", "groups.csv does not say which region each cell is in, so no region can be tested")
    if empty := {e.id for r in rows for e in r.subject.all("niche")} - set(groups["domain"]):
        add("blocks", f"groups.csv has no cells for region(s) {_some(empty)}")


# ---- sign and load ------------------------------------------------------------- #
def _refuse(problems: tuple[Problem, ...], what: str) -> None:
    if blocking := [p.text for p in problems if p.severity == "blocks"]:
        raise PackageRefused(f"{what}:\n  - " + "\n  - ".join(blocking))


def _unanswered(answers: Mapping[str, Any], notes: Mapping[str, Any]) -> list[str]:
    out = [f"not a checklist question: {k}" for k in sorted((set(answers) | set(notes)) - set(CHECKLIST))]
    for k, q in CHECKLIST.items():
        if not isinstance(answers.get(k), bool):
            out.append(f"not answered yes or no: {q}")
        elif not answers[k] and not str(notes.get(k) or "").strip():
            out.append(f"answered no, without a note: {q}")
    return out


def sign(folder: Path | str, *, by: str, at: str, answers: Mapping[str, bool], role: str = "",
         notes: Mapping[str, str] | None = None) -> Path:
    """Record that a person checked these exact files. ``at`` is an ISO date from the caller."""
    folder, notes = Path(folder), dict(notes or {})
    if not str(by or "").strip():
        raise PackageRefused("a sign-off needs the name of the person who checked it")
    try:
        datetime.fromisoformat(at)
    except (TypeError, ValueError):
        raise PackageRefused(f"the sign-off date {at!r} is not a date") from None
    seen = _hashes(folder)
    problems = check(folder)
    _refuse(problems, "this package cannot be signed yet")
    if gaps := _unanswered(answers, notes):
        raise PackageRefused("the checklist is not finished:\n  - " + "\n  - ".join(gaps))
    if _hashes(folder) != seen:
        raise PackageRefused("a file changed while it was being checked; check it again")
    path = folder / SIGNOFF
    path.write_text(json.dumps({
        "name": by.strip(), "role": role.strip(), "date": at, "answers": dict(answers), "notes": notes,
        "warnings_shown": [p.text for p in problems], "files": seen,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def peek(folder: Path | str) -> Package:
    """The package as it stands, for the person who is about to check it. Nothing else may read an unsigned one."""
    folder = Path(folder)
    _refuse(check(folder), f"{folder.name} no longer passes the checks" if (folder / SIGNOFF).is_file() else
            f"{folder.name} does not pass the checks")
    info = _json(folder / "package.json")
    return Package(folder, info, analyses.SPECS[info["method"]],
                   *(_csv(folder / f"{name}.csv") for name in ("results", "genes", "groups")), {})


def load(folder: Path | str, *, allow_held_out: bool = False) -> Package:
    """The signed package. Refuses one unsigned, changed since signing, or held out."""
    folder = Path(folder)
    now = _hashes(folder)
    if not (folder / SIGNOFF).is_file():
        raise PackageRefused(f"{folder.name} is not signed: a person has to check it first")
    signoff = _json(folder / SIGNOFF)
    seen = signoff.get("files")
    if not isinstance(seen, dict) or not signoff.get("name") or not isinstance(signoff.get("answers"), dict) \
            or _unanswered(signoff["answers"], signoff.get("notes") or {}):
        raise PackageRefused(f"{folder.name}: the sign-off is incomplete; sign it again")
    moved = [f"{n} was changed" for n in sorted(seen.keys() & now.keys()) if seen[n] != now[n]]
    moved += [f"{n} was added" for n in sorted(now.keys() - seen.keys())]
    moved += [f"{n} was removed" for n in sorted(seen.keys() - now.keys())]
    if moved:
        raise PackageRefused(f"{folder.name} is not what {signoff['name']} signed: {'; '.join(moved)}")
    if _json(folder / "package.json").get("held_out", False) is not False and not allow_held_out:
        raise PackageRefused(f"{folder.name} is held out: the design is not frozen yet, and seeing this "
                             "result now would let it shape the design it is meant to test")
    return replace(peek(folder), signoff=signoff)


def signed_by(p: Package) -> str:
    """Who checked it, or "" for a table somebody only put in the study."""
    return p.signoff.get("name", "")


def cautions(p: Package) -> tuple[str, ...]:
    """What a reader of this result has to know: the warnings the person saw when they signed, and what they answered no to."""
    if not signed_by(p):
        return ("nobody signed it, and it does not say who made it, from how many donors, or which condition was compared "
                "with which. So “up” may mean higher in either one",)
    said, notes = p.signoff["answers"], p.signoff.get("notes") or {}
    return (*p.signoff.get("warnings_shown", ()),
            *(f"answered no to “{q}” {notes.get(k, '')}".strip() for k, q in CHECKLIST.items() if not said[k]))


@lru_cache(maxsize=32)                       # asked for every row, and it reads every cell
def compared(p: Package) -> str:
    """The donors behind a comparison, or "" for any other result."""
    if not analyses.ANALYSES[p.spec.analysis].needs_conditions or not {"condition", "donor"} <= set(p.groups):
        return ""
    return f"{p.spec.package} compared " + " with ".join(f"{c} ({n} donor{'' if n == 1 else 's'})" for c, n in _donors(p.info, p.groups).items())


def too_few(p: Package) -> str:
    """Which conditions have too few donors for a change to be judged, or "". It holds for the whole result, not for a row."""
    floor = analyses.ANALYSES[p.spec.analysis].fewest_donors
    if not analyses.ANALYSES[p.spec.analysis].needs_conditions or not {"condition", "donor"} <= set(p.groups):
        return ""
    return " and ".join(f"{c} has only {n} donor{'' if n == 1 else 's'}" for c, n in _donors(p.info, p.groups).items() if n < floor)


def not_tested(p: Package) -> dict[str, str]:
    """Upper-cased gene -> why this result says nothing about it; "" for a gene that was tested. A control is no gene."""
    says = dict.fromkeys(_TRUE, "") | dict.fromkeys(_FALSE, "was measured, but not tested")
    out = {g.upper(): says.get(t.lower(), "was measured, but has no row, and nothing says whether it was tested")
           for g, t, c in zip(p.genes["gene"], p.genes["tested"], p.genes["is_control"]) if c.lower() not in _TRUE}
    return out | {str(d["gene"]).upper(): f"was left out before the run: {d['reason']}"
                  for d in p.info.get("genes_dropped") or ()}


def _same_donors(study: Study, pkg: Package) -> None:
    """Which samples share a donor decides the replicates, so two tables may not differ on it. A
    donor may go by another name elsewhere: only who belongs together is compared."""
    own = study.inputs / "samples.csv"
    known = [("confirmed when the study was loaded", _csv(own))] if own.is_file() else []
    known = [(said, t) for said, t in known if {"sample", "donor"} <= set(t)]
    known += [(f"said by {p.spec.name}", p.groups) for p in for_study(study)]
    mine = dict(zip(pkg.groups["sample"], pkg.groups["donor"]))
    for said, table in known:
        theirs = {s: d for s, d in zip(table["sample"], table["donor"]) if d}
        for a, b in combinations(sorted(mine.keys() & theirs.keys()), 2):
            if (mine[a] == mine[b]) != (theirs[a] == theirs[b]):
                raise PackageRefused(f"groups.csv says that {a} and {b} are from "
                                     f"{'one donor' if mine[a] == mine[b] else 'two donors'}, and the opposite was {said}")


def in_study(p: Package, study: Study) -> Package:
    """The package with every cluster under its ID in this study. The files stay as the team signed them."""
    roles = [r for r in SHAPES[shape_of(p.spec)].roles if r.kind is EntityKind.CELL_TYPE and r.name in p.spec.roles]
    tables, seen = {"results": p.results.copy(), "groups": p.groups.copy()}, {}

    def ours(name: str) -> str:                              # groups.csv names one for every cell
        return seen[name] if name in seen else seen.setdefault(name, study.cluster(name))
    for table, col, many in (("results", p.spec.unit, False), ("groups", "cluster", False), *(("results", p.spec.roles[r.name], r.many) for r in roles)):
        if col in (t := tables[table]):
            t[col] = [p.spec.list_sep.join(ours(n.strip()) for n in v.split(p.spec.list_sep)) if many else ours(v) for v in t[col]]
    return replace(p, info={**p.info, "ids_of_the_study": sorted(seen.keys() & study.worded.keys(), key=natural_key)}, **tables)


def by_our_ids(p: Package) -> str:
    """What to say of a result about c1 in a study whose files call that cluster Tumor. "" for any other result."""
    ids = p.info.get("ids_of_the_study")
    return f"{', '.join(ids)} {'was' if len(ids) == 1 else 'were'} read as the {'cluster' if len(ids) == 1 else 'clusters'} that this study " \
           "calls so. If the team counted its clusters itself, these results stand at the wrong ones" if ids else ""


def _same_clusters(study: Study, pkg: Package) -> None:
    """A table with other cluster names would line up with nothing here, and nobody would be told."""
    reported = {r.unit for r in read(pkg.spec, in_study(pkg, study).results) if not is_no_signal(r.unit)}
    if study.units and (other := reported - set(study.units)):
        raise PackageRefused(f"results.csv has results for clusters that {study.id} does not have: {_some(other)}. "
                             f"It has {_some(study.units)}")


def _measured(study: Study) -> set[str]:
    """Every gene on the study's panel."""
    return {g for f in platforms.for_study(study).frames(study) if f.name.startswith("panel:") for g in f.members}


def _same_genes(study: Study, pkg: Package) -> None:
    """A gene that this study never measured means that the package was made from other data."""
    if not (study.inputs / "panel.parquet").is_file():
        return                                           # nothing recorded to compare with
    own = {g.upper() for g in _measured(study)}
    left = study.inputs / "left_out.csv"
    own |= set(_csv(left)["gene"].str.upper()) if left.is_file() else set()
    genes = pkg.genes["gene"][~pkg.genes["is_control"].str.lower().isin(_TRUE)]
    if other := [g for g in genes if g.upper() not in own]:
        raise PackageRefused(f"{len(other)} gene(s) of this package are not among the genes measured in {study.id}: "
                             f"{_some(other)}. It may have been made from other data")


def _same_cells(study: Study, pkg: Package) -> None:
    """A cell that goes by another name here would be found by nothing, and nobody would be told."""
    files = study.viz / "cells.parquet", study.viz / "cells.csv"
    if "cell_id" not in pkg.groups or not any(p.is_file() for p in files) or "cell_id" not in (own := cell_names(*files)):
        return                                           # nothing here to compare with
    theirs, own = pkg.groups["cell_id"], own["cell_id"]
    if not theirs.isin(own).any():
        raise PackageRefused(f"no cell of groups.csv is in {study.id}: it has IDs such as {theirs.iloc[0]}, and the study such as "
                             f"{own.iloc[0]}. Give each cell the ID that it has in the study, or give one row for each sample and no cell_id")


def import_into(study: Study, folder: Path | str) -> Path:
    """Copy a signed package into the study. Never replaces a different one."""
    study.require()
    pkg = load(folder)
    if pkg.info["study"] != study.id:
        raise PackageRefused(f"this package is for study {pkg.info['study']!r}, not {study.id!r}")
    # Both names come from the registries (checked by load), so they cannot lead out of the folder.
    dest = study.inputs / "packages" / f"{pkg.spec.analysis}__{pkg.spec.name}"
    if dest.exists() or dest.is_symlink():
        if _hashes(dest) == pkg.signoff["files"]:
            load(dest)
            return dest
        raise PackageRefused(f"{study.id} already has a different {pkg.spec.name} result at {dest}; "
                             "move it away first if this one should replace it")
    _same_donors(study, pkg)
    _same_clusters(study, pkg)
    _same_genes(study, pkg)
    _same_cells(study, pkg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".importing-", dir=dest.parent))
    try:
        for name in (*pkg.signoff["files"], SIGNOFF):
            shutil.copyfile(pkg.folder / name, tmp / name)
        load(tmp)
        tmp.chmod(0o755)
        tmp.rename(dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest


def _method(folder: Path) -> str:
    return str(_json(folder / "package.json").get("method"))


def _held(study: Study) -> list[Path]:
    base = study.inputs / "packages"
    return sorted(d for d in base.iterdir() if not d.name.startswith(".")) if base.is_dir() else []


def for_study(study: Study) -> tuple[Package, ...]:
    """Every package the study holds that this install has a reader for; :func:`unknown` names the others.
    One that no longer matches its sign-off stops the read."""
    return tuple(in_study(load(d), study) for d in _held(study) if _method(d) in analyses.SPECS)


def unknown(study: Study) -> tuple[str, ...]:
    """Methods whose results the study holds and this install does not know, as when another lab declared one of its own."""
    return tuple(m for d in _held(study) if (m := _method(d)) not in analyses.SPECS)


def unsigned(study: Study, besides: Container[str] = ()) -> tuple[Package, ...]:
    """Differential expression tables that a person put in the study by hand, read like a package.

    Such a table names clusters and no comparison, so each file is one unnamed comparison. ``besides``:
    methods whose signed result the study holds, because that one is read instead."""
    from panoscope import methods
    from panoscope.workflows.de import WORKFLOW_ID

    out, panel = [], None
    for path, m in sorted(methods.recognise_inputs(study.inputs).items()):
        spec = analyses.SPECS.get(f"de_{m.name}") if m is not None and m.workflow == WORKFLOW_ID else None
        if spec is None or spec.name in besides:
            continue
        table = _csv(path).rename(columns={"cluster": "cell_type"}).assign(contrast=f"unnamed comparison {len(out) + 1}")
        if not recognises(spec, table):
            continue                                     # an older layout, with too few columns to read here
        if panel is None:
            panel = _measured(study)
        rows = set(table["gene"])
        genes = pd.DataFrame([(g, "false", "true" if g in rows else "") for g in sorted(rows | panel)],
                             columns=["gene", "is_control", "tested"], dtype=str)
        out.append(Package(path, {"contrast": "", "settings": {}}, spec, table, genes, pd.DataFrame(dtype=str),
                           {"files": {path.name: digest(path)}}))
    return tuple(out)


# ---- command line -------------------------------------------------------------- #
def cmd_check(folder: str) -> int:
    problems = check(folder)
    for p in problems:
        print(f"[{p.severity}] {p.text}")
    n = sum(p.severity == "blocks" for p in problems)
    print(f"{n} blocking problem(s). The format of a package: panoscope results check --help" if n else
          "nothing blocks this package; a person can now sign it")
    return 1 if n else 0


def cmd_sign(folder: str, *, by: str, at: str, role: str = "", ask: Callable[[str], str] = input) -> int:
    """Show the problems, then ask the checklist one question at a time."""
    if cmd_check(folder):
        return 1
    answers: dict[str, bool] = {}
    notes: dict[str, str] = {}
    for k, q in CHECKLIST.items():
        reply = ask(f"{q} [yes/no] ").strip().lower()
        if reply in ("y", "yes", "n", "no"):
            answers[k] = reply.startswith("y")
        if answers.get(k) is False:
            notes[k] = ask("  What did you find? ")
    return _run(lambda: f"signed: {sign(folder, by=by, at=at, role=role, answers=answers, notes=notes)}")


def cmd_import(study_id: str, folder: str) -> int:
    return _run(lambda: f"imported to {import_into(Study.open(study_id), folder)}")


def _run(do: Callable[[], str]) -> int:
    try:
        print(do())
    except (PackageRefused, FileNotFoundError) as exc:
        print(exc)
        return 1
    return 0
