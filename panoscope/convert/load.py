"""A folder from any platform becomes a study Panoscope can open (``docs/agent-specs.md`` §10).

Two calls, with a person between them::

    p = propose(folder, models=models)          # how the files fit; writes nothing
    study, notes = load(p, Confirmed(...), stated={"assay": ..., "tissue": ...}, by=..., at=...)

``propose`` uses a mapping saved from this format, then a vendor layout we know, and only then the
Data Converter. The agent sees columns and summaries, never a cell, and no name of a sample or a
person. A :class:`Proposal` is plain data, so it can be kept as JSON and finished later.

``load`` converts what the person confirmed, runs every check again and writes the study. A refusal
names the file and the column, and leaves nothing behind.

Results are often made later, by other people. :func:`add` puts them, and a table of clusters, into a study
that is already loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from panoscope import platforms, results
from panoscope.agent import intake
from panoscope.analyses.spec import read as rows_of
from panoscope.convert import inspect as look
from panoscope.convert.adapter import UNFINISHED
from panoscope.convert.convert import (
    Confirmed, ConversionCheck, ConversionRefused, asks_xy, convert, examine, in_clusters, save_mapping, saved_mappings,
    standard_mapping, write_cells,
)
from panoscope.convert.mapping import UNMATCHED, FormatMapping
from panoscope.data import layout, study as study_mod
from panoscope.data.study import Study
from panoscope.platforms.base import digest
from panoscope.platforms.xenium import is_no_signal
from panoscope.types.conditions import UNKNOWN
from panoscope.types.contracts import UndeclaredClustering

if TYPE_CHECKING:  # the agents need an extra install, and a known format needs no agent
    from panoscope.agents.models import Guard, Models

SAVED, STANDARD, CONVERTER = "a saved mapping", "a standard reader", "the data converter"
#: Where the build looks for a method's table, by the question the method answers.
_TABLE = {"marker-interpretation": "markers_top.csv", "enrichment-interpretation": "enrichment.csv",
          "de-interpretation": "de_{method}.csv"}
_NEXT = ("Now build {0}, because its pages show only what was built: panoscope build --study {0}, or the Build button on the "
         "upload page, under “Or go on with a study loaded before”.")


class Question(BaseModel):
    """One thing a person confirms. Together the answers are a :class:`Confirmed`."""

    model_config = ConfigDict(frozen=True)

    key: Literal["genes", "controls", "units", "um_per_pixel", "xy", "donors"]    # the field it answers
    ask: str
    found: int | float | str | tuple[str, str] | dict[str, str] | None = None     # None: only a person can say
    names: tuple[str, ...] = ()          # what to show beside it: every gene, control or sample
    file: str
    column: str = ""
    why: str = ""                        # what the answer rests on


class Proposal(BaseModel):
    """How the files fit together. Nothing has been written, and nothing is until a person confirms."""

    model_config = ConfigDict(frozen=True)

    folder: str
    platform: str = ""                   # as a person stated it
    came_from: Literal["a saved mapping", "a standard reader", "the data converter", ""] = ""
    mapping: FormatMapping | None = None
    checks: tuple[ConversionCheck, ...] = ()
    questions: tuple[Question, ...] = ()
    problems: tuple[str, ...] = ()       # why it cannot load as it stands; each names a file or a column
    notes: tuple[str, ...] = ()          # doubts, what was left out and why, what the agent asks a person
    run: dict[str, Any] = {}             # the agent's record, when it ran


class Loaded(NamedTuple):
    study: Study
    notes: tuple[str, ...]               # what a person should know about what was written


# ---- 1 to 3: find how the files fit ---------------------------------------------- #
def propose(folder: Path | str, *, models: Models | None = None, platform: str = "") -> Proposal:
    """How the files fit together, and what a person has to confirm. Writes nothing.

    ``models`` are used only when no saved mapping and no layout we know passes every check.
    """
    folder, misfits = Path(folder).resolve(), []
    if look.is_table(folder):
        return Proposal(folder=str(folder), platform=platform, problems=(f"{folder} is one table. Give the folder that it lies in",))
    if not folder.is_dir() or not look.file_names(folder):
        return Proposal(folder=str(folder), platform=platform, problems=(f"{folder} is not a folder with files in it",))
    if proteins := platforms.not_rna(platform):                # before a model is asked anything
        return Proposal(folder=str(folder), platform=platform, problems=(proteins,))
    known = [(SAVED, m) for m in saved_mappings(folder)]
    try:
        known += [(STANDARD, m) for m in [standard_mapping(folder)] if m]
    except look.CannotInspect as exc:                          # a file of that layout is broken
        misfits.append(f"{STANDARD} does not fit: {exc}")
    for came_from, m in known:
        p = _proposal(folder, platform, came_from, m)
        if not p.problems:
            return p
        misfits += [f"{came_from} does not fit: {x}" for x in p.problems]
    if (folder / "cell_feature_matrix.tar.gz").is_file() and not (folder / "cell_feature_matrix").is_dir():     # as 10x's website gives it
        return Proposal(folder=str(folder), platform=platform, problems=(
            *misfits, "the counts of this Xenium folder are still packed. Unpack cell_feature_matrix.tar.gz in the same folder (on a Mac, "
                      "open it), then look at the files again"))
    return _ask_the_converter(folder, models, platform, misfits)


def _proposal(folder: Path, platform: str, came_from: str, m: FormatMapping, notes: Iterable[str] = (),
              run: dict[str, Any] | None = None) -> Proposal:
    checks, d = examine(folder, m)
    left_out = {k: v for k, v in m.omitted.items() if k != UNMATCHED}
    if d and d.unmatched:                                   # say how many cells, and not only why
        left_out[UNMATCHED] = next(c.detail for c in checks if c.name == "cell ids match")
    return Proposal(
        folder=str(folder), platform=platform, came_from=came_from, mapping=m, checks=checks,
        questions=_questions(m, d, checks, came_from) if d else (),
        problems=tuple(f"{c.name}: {c.detail}" for c in checks if c.status == "failed"),
        notes=(*m.doubts, *(f"{part.replace('_', ' ')} left out: {why}" for part, why in left_out.items()), *notes),
        run=run or {})


def _ask_the_converter(folder: Path, models: Models | None, platform: str, misfits: list[str]) -> Proposal:
    """The Data Converter proposes a mapping. Code tries it again here, whatever the agent said of it."""
    if why_not := "no model was given" if models is None else models.why_not():
        return Proposal(folder=str(folder), platform=platform, problems=(
            *misfits, f"no saved mapping or standard reader fits the files in {folder}, and the Data Converter "
                      f"cannot run: {why_not}"))
    from panoscope.agents import briefs
    from panoscope.agents.build import run_agent
    from panoscope.agents.desk import Desk

    names, desk = look.stand_ins(folder), Desk("data_converter", folder=folder)

    def review(report: Any) -> list[str]:
        if not report.ready:
            return [] if report.ask_a_person else ["Say which file or column stops you, or what a person has to answer."]
        if not desk.tried:
            return ["Record a mapping and try it before you say that it is ready."]
        return [f"{c.name} still fails: {c.detail}" for c in desk.tried if c.status == "failed"]

    brief = briefs.conversion(desk) + (f" The platform is stated as {names.hide(platform)}." if platform else "")
    run = run_agent("data_converter", desk, brief, models, review=review, guard=_boundary(names))
    said = run.output or run.draft
    notes = [names.reveal(x) for x in said.ask_a_person] if said else []
    if not run.finished:
        notes.append(f"the Data Converter did not finish: {run.ended}")
    if desk.mapping is None:
        return Proposal(folder=str(folder), platform=platform, run=run.record(),
                        problems=(*misfits, "the Data Converter proposed no mapping", *notes))
    m = desk.mapping.reworded({shown: n for n, shown in names.files.items()}, names.reveal)
    return _proposal(folder, platform, CONVERTER, m, [*notes, *misfits], run.record())


def _boundary(names: look.StandIns) -> Guard:
    """A second lock behind :func:`look.inspect_file`: whatever goes wrong there, a request that holds
    a real name is refused. Cells, positions, paths and keys are refused for every agent."""
    from panoscope.agents.models import Guard

    coded = [n for real, shown in names.files.items()
             for n, s in ((real, shown), (Path(real).name, Path(shown).name)) if n != s]
    no_study_yet = SimpleNamespace(id="", manifest={}, units=())
    people = [n for n in names.people if n.lower() not in look._FILE_WORDS]        # the first lock leaves these alone too
    guard = Guard.for_study(no_study_yet, [pd.DataFrame({"donor": people}), pd.DataFrame({"sample": coded})])
    return replace(guard, in_folder=True)


# ---- 4: what a person confirms ---------------------------------------------------- #
def _questions(m: FormatMapping, d: Any, checks: tuple[ConversionCheck, ...], came_from: str) -> tuple[Question, ...]:
    p, xy = m.positions, f"{m.positions.x}, {m.positions.y}"
    genes, controls = (tuple(map(str, d.names[mask])) for mask in (~d.control, d.control))
    spacing = next((c.detail for c in checks if c.name == "positions fit the units"), "")
    out = [
        Question(key="genes", ask=f"{len(genes):,} genes were measured. Are these the genes of the panel, and only genes?",
                 found=len(genes), names=genes, file=m.genes.file, column=m.genes.column, why=m.genes.why),
        Question(key="controls", ask=f"{len(controls):,} rows are controls, not genes. Are these all the controls? If not, name them all."
                 if controls else "No row was found to be a control. Did this instrument measure none? If it did, name them.",
                 found=len(controls), names=controls, file=(m.controls or m.genes).file,
                 column=(m.controls or m.genes).column, why=m.controls.why if m.controls else m.omitted.get("controls", "")),
        Question(key="units", ask="Are the positions in micrometres or in pixels?", found=m.units, file=p.file,
                 column=xy, why="; ".join(filter(None, (p.why, spacing))))]
    # Asked in any case, because a person may know that what was read as micrometres is pixels.
    pixels = m.units == "pixel"
    out.append(Question(key="um_per_pixel", found=m.um_per_pixel, file=p.file, column=xy,
                        ask="How many micrometres is one pixel?" + ("" if pixels else " Needed only if the positions are in pixels."),
                        why="" if not pixels else "no file says it" if m.um_per_pixel is None else
                        "confirmed for an earlier study in this format" if came_from == SAVED else p.why))
    if asks_xy(m, checks):
        out.append(Question(key="xy", ask="Which column is x and which is y? They are drawn as found here.",
                            found=(p.x, p.y), file=p.file, column=xy, why="nothing in the files shows which way round they are"))
    samples = tuple(sorted(set(d.samples))) if m.samples else ()
    out.append(Question(
        key="donors", names=samples, found=d.donor_of or None, file=m.samples.file if m.samples else m.cells.file,
        column=", ".join(filter(None, (m.samples.column, m.samples.donor_column))) if m.samples else "",
        ask="Which donor is each sample from? Samples of one donor are not independent. The study keeps a code for each donor, "
            "never a name. A signed result that you add stays as it was signed." if samples else
            "The files name no sample. What is this sample called, and which donor is it from?",
        why=m.samples.why if m.samples else m.omitted.get("samples", "")))
    return tuple(out)


def answered(p: Proposal, replies: Mapping[str, Any]) -> Confirmed:
    """A person's replies, as typed, made into what :func:`load` compares with the files.

    An empty reply keeps what was found. ``controls`` names any the files did not show, and those come off the
    count of genes. ``donors`` is ``{sample: donor}``, naming the sample too when the files name none."""
    ask, out = {q.key: q for q in p.questions}, {}

    def typed(key: str, kind: type) -> Any:
        text = str(replies.get(key) or "").replace(",", "").strip()
        try:
            return kind(text) if text else ask[key].found
        except ValueError:
            raise ConversionRefused(f"{ask[key].ask} {text!r} is not a number") from None

    more = [n for x in str(replies.get("controls") or "").split(",") if (n := x.strip())]
    if odd := sorted(set(more) - set(ask["genes"].names)):
        raise ConversionRefused(f"{', '.join(odd)} is not among the genes found, so it cannot be a control that was missed")
    out["controls"] = (*ask["controls"].names, *dict.fromkeys(more)) if more else ask["controls"].found
    out["genes"] = typed("genes", int) if str(replies.get("genes") or "").strip() else ask["genes"].found - len(set(more))
    out["units"] = str(replies.get("units") or "").strip().lower().removesuffix("s") or ask["units"].found       # "pixels", as it is asked
    out["um_per_pixel"] = typed("um_per_pixel", float)
    if "xy" in ask:
        out["xy"] = tuple(x.strip() for x in str(replies.get("xy") or "").split(",") if x.strip()) or ask["xy"].found
        if len(out["xy"]) != 2:
            raise ConversionRefused("name two columns, the x one first")
    donors = {**(ask["donors"].found or {}), **{s.strip(): d.strip() for s, d in (replies.get("donors") or {}).items() if d.strip()}}
    out["donors"] = donors or None
    return Confirmed(**out)


# ---- 5: convert what was confirmed ------------------------------------------------- #
def load(proposal: Proposal, confirmed: Confirmed, *, stated: Mapping[str, str], by: str, at: str,
         study_id: str = "", clusters: Path | str | None = None, packages: Iterable[Path | str] = ()) -> Loaded:
    """Make the study a person confirmed. All or nothing.

    ``stated`` is what the person says about the experiment, under the intake's own names: assay (the
    platform), tissue, clustering_mode and the rest. What is not said stays unknown, and the intake
    asks for it. ``clusters`` is a table with a cell id and a cluster. ``packages`` are signed results
    for ``study_id``; one that lists each cell's cluster serves as ``clusters`` too.
    """
    if proposal.mapping is None:
        raise ConversionRefused("there is no mapping to load:\n  - " + "\n  - ".join(proposal.problems))
    folder, packages = Path(proposal.folder), [Path(p) for p in packages]
    said = _stated({"assay": proposal.platform, **stated})
    # A Xenium folder is laid out as no other. A SpatialData store can come from any platform, and does not say which.
    read = {"platform": "Xenium"} if proposal.came_from == STANDARD and proposal.mapping.layout == "mtx" else {}
    if "platform" not in read | said:
        raise ConversionRefused("the platform is not stated, and no file gives it: state it as 'assay'")
    if proteins := platforms.not_rna((read | said)["platform"]):
        raise ConversionRefused(proteins)
    mapping = _as_confirmed(proposal.mapping, confirmed)
    final = Study(id=_study_id(folder, study_id), data_root=layout.user_data_root())
    if final.dir.exists():
        raise ConversionRefused(f"there is already a study at {final.dir}; nothing is overwritten")
    given, record = _clusters(clusters, packages)
    record |= {"came_from": proposal.came_from, "run": proposal.run}

    final.data_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".loading-", dir=final.data_root))     # not where studies are listed
    try:
        made = Study(id=final.id, data_root=stage)
        notes = convert(folder, mapping, made.dir, confirmed=confirmed, confirmed_by=by, at=at, clusters=given, record=record).notes
        # How each field is known: stated by a person; inferred, when the agent found it and a person
        # confirmed it; and otherwise read from a file. A field that is absent is unknown.
        man = {"dataset_id": final.id, **read, **said, "samples": sorted(confirmed.donors),
               "stated": sorted([*said, *([] if mapping.samples else ["samples"])]),
               "inferred": ["samples"] if mapping.samples and proposal.came_from == CONVERTER else [],
               "views_available": {"umap": False}}        # none is made here, and a page may be opened before the build says so
        notes = [*notes, *_finish(made, man, packages)]
        if proposal.came_from != STANDARD:
            save_mapping(re.sub(r"[^a-z0-9]+", "-", said["platform"].lower()).strip("-")[:48] or "format", folder, mapping)
        final.dir.parent.mkdir(parents=True, exist_ok=True)
        made.dir.rename(final.dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        study_mod.clear_cache()
    return Loaded(final, tuple(notes))


def add(study: Study, *, packages: Iterable[Path | str] = (), clusters: Path | str | None = None) -> tuple[str, ...]:
    """Add signed results to a study that is already loaded, and a table of clusters when none of its cells has one.
    All or nothing, and nothing that the study has is replaced. Returns what a person should know.

    Only a study made from raw data takes a result into the tables that the build reads. Any other came with its own
    results, and keeps a package beside them: then there is nothing to build, and nothing to say.
    """
    packages = [Path(p) for p in packages]
    if not (packages or clusters):
        raise ConversionRefused("give the folder of a signed result, a table of clusters, or both")
    if not (study.require().inputs / "conversion.json").is_file():
        if clusters:
            raise ConversionRefused(f"{study.id} was not made from raw data. It came with its own clusters, and they are not replaced")
        for folder in packages:
            results.import_into(study, folder)
        return ()
    # Done on a copy of the files that this can change. They are moved back when everything has passed.
    stage = Path(tempfile.mkdtemp(prefix=".loading-", dir=study.data_root))
    try:
        made = Study(id=study.id, data_root=stage)
        shutil.copytree(study.inputs, made.inputs, ignore=shutil.ignore_patterns("counts.parquet", "reference"))
        made.viz.mkdir()
        made.interp.mkdir()
        for f in (study.dir / "manifest.json", *study.viz.glob("cells.*"), *study.interp.glob("annotation.json")):
            shutil.copyfile(f, made.dir / f.relative_to(study.dir))
        notes = [*_add_clusters(made, clusters, packages), *_finish(made, made.manifest, packages)]
        next_step = (_NEXT if made.units else UNFINISHED).format(study.id)
        return tuple([*notes, next_step] if _move_back(made, study) else notes)
    except results.PackageRefused as exc:                        # one that the study holds is not as it was signed
        raise ConversionRefused(str(exc)) from None
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        study_mod.clear_cache()


def _move_back(made: Study, study: Study) -> bool:
    """Move what is new or changed in the copy into the study. A move that breaks off is finished by adding the same
    things again, so the order matters. Returns whether the build has something new to read."""
    for new in (made.inputs / "packages").glob("[!.]*"):       # whole: a package is there with its sign-off, or not at all
        if not (to := study.inputs / "packages" / new.name).exists():
            to.parent.mkdir(exist_ok=True)
            new.rename(to)
    changed = [(p, to) for p in made.dir.rglob("*") if p.is_file() and made.inputs / "packages" not in p.parents
               if not (to := study.dir / p.relative_to(made.dir)).is_file() or to.read_bytes() != p.read_bytes()]
    # The first results take genes off the panel, and later ones bring some back. On the way each is in one of the two
    # files, or in both, and never in none. The cells decide whether clusters can still be added.
    genes = ["left_out.csv", "panel.parquet"]
    last = [*(reversed(genes) if (study.inputs / "left_out.csv").is_file() else genes), "cells.parquet"]
    for p, to in sorted(changed, key=lambda x: last.index(x[0].name) if x[0].name in last else -1):
        p.replace(to)
    return bool(changed)


def _stated(answers: Mapping[str, str]) -> dict[str, str]:
    """The person's answers, checked by the intake's own rules, under the manifest's names."""
    draft = intake.Draft(**dict.fromkeys((*intake.FIELDS, "clustering"), UNKNOWN), frames=())
    out = {}
    for field, value in answers.items():
        if not str(value or "").strip():
            continue                                           # not said: it stays unknown
        try:
            if (said := draft.stated(field, value).condition(field)).known:
                out["platform" if field == "assay" else field] = said.value
        except (ValueError, UndeclaredClustering) as exc:
            raise ConversionRefused(f"{field}: {exc}") from None
    return out


def _as_confirmed(m: FormatMapping, c: Confirmed) -> FormatMapping:
    """The mapping with the person's word on the units, x and y, and the controls. Every check then runs on it again."""
    new = m.model_dump() | {k: v for k, v in (("units", c.units), ("um_per_pixel", c.um_per_pixel)) if v is not None}
    if not isinstance(c.controls, int | None):
        why = "named by a person"
        new["controls"] = {"file": m.genes.file, "names": c.controls, "why": why} if c.controls else None
        new["omitted"] = {k: v for k, v in m.omitted.items() if k != "controls"} | ({} if c.controls else {"controls": why})
    if c.xy and set(c.xy) == {m.positions.x, m.positions.y}:
        new["positions"] |= {"x": c.xy[0], "y": c.xy[1]}
    try:
        return FormatMapping.model_validate(new)
    except ValidationError as exc:
        raise ConversionRefused("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())) from None


def _study_id(folder: Path, given: str) -> str:
    sid = given or (f"{re.sub(r'[^A-Za-z0-9]+', '-', folder.name).strip('-') or 'study'}-"
                    f"{hashlib.sha1(str(folder).encode()).hexdigest()[:8]}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", sid):
        raise ConversionRefused(f"{sid!r} is not a usable study id: letters, digits, dots, - and _ only")
    return sid


def _write_manifest(study: Study, man: dict[str, Any]) -> None:
    layout.manifest_json(study.id, study.data_root).write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n",
                                                               encoding="utf-8")
    study_mod.clear_cache()
    study_mod.clear_cache()


def _clusters(path: Path | str | None, packages: list[Path]) -> tuple[pd.Series | None, dict[str, Any]]:
    """The cluster of each cell id, from the table given or else from a package that lists them."""
    found: list[tuple[pd.Series | None, dict[str, Any]]] = []
    for t in [Path(path)] if path else [p / "groups.csv" for p in packages]:
        if not t.is_file():
            raise ConversionRefused(f"there is no file {t}")
        try:
            cols = {c.lower(): c for c in look.header(t)}
            cell, cluster = cols.get("cell_id", cols.get("barcode")), cols.get("cluster")
            df = look.read_table(t, columns=(cell, cluster), text=(cell, cluster)).dropna() if cell and cluster else None
        except look.CannotInspect as exc:
            raise ConversionRefused(str(exc)) from None
        if path and df is None:
            raise ConversionRefused(f"{t.name} needs a column cell_id (or Barcode) and a column cluster; "
                                    f"it has {', '.join(cols.values())}")
        if path or (df is not None and len(df)):               # a package need not say, or may leave it blank
            found.append((df.set_index(look.as_text(df[cell]).rename(None))[cluster],
                          {"clusters_from": {"file": t.name, "sha256": digest(t)}}))
    return max(found, key=lambda x: len(x[0]), default=(None, {}))           # the one that names the most cells


def _add_clusters(study: Study, table: Path | str | None, packages: list[Path]) -> list[str]:
    """Give each cell its cluster, in a study where none has one. spatial.zarr stays as it is: nothing here reads clusters from it."""
    cells, record = pd.read_parquet(study.viz / "cells.parquet"), study.inputs / "conversion.json"
    if cells["cluster"].notna().any():
        if table:
            raise ConversionRefused(f"the cells of {study.id} already have clusters, and they are not replaced")
        return []
    given, source = _clusters(table, packages)
    if given is None:
        return []
    if given.index.has_duplicates:
        raise ConversionRefused(f"cell ids repeat in {source['clusters_from']['file']}")
    _same_names(look.as_text(given), study.worded, f"{source['clusters_from']['file']} is")
    cells["cluster"], strays = in_clusters(pd.Index(cells["cell_id"]), given)
    was, has = json.loads(record.read_text(encoding="utf-8")), int(cells["cluster"].notna().sum())
    said = "; ".join(filter(None, (strays, f"{has:,} of {len(cells):,} cells have a cluster")))
    if not has or (strays and UNMATCHED not in was["mapping"]["omitted"]):
        raise ConversionRefused(said)
    if none := sorted(set(cells["sample"]) - set(cells.loc[cells["cluster"].notna(), "sample"])):
        raise ConversionRefused(f"{source['clusters_from']['file']} gives no cluster to any cell of {', '.join(none)}, and those cells would "
                                "be left out for good. Add a table with the clusters of all samples first")
    check = {"name": "clusters belong to the cells", "status": "passed", "detail": said}
    was["checks"] = [c for c in was["checks"] if c["name"] != check["name"]] + [check]
    record.write_text(json.dumps(was | source, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return write_cells(cells, study.viz)


def _named(p: results.Package) -> set[str]:
    """The clusters that a result is about."""
    return {r.unit for r in rows_of(p.spec, p.results) if r.unit and not is_no_signal(r.unit)}


def _import(study: Study, folder: Path) -> Path:
    try:
        return results.import_into(study, folder)
    except results.PackageRefused as exc:                        # said of the study, and not of the copy that is being made
        raise ConversionRefused(f"{folder}: {str(exc).replace(str(study.data_root), str(study.data_root.parent))}") from None


def called(names: Mapping[str, str]) -> str:
    """Which cluster is which, for the names that are more than a number; or ""."""
    others = [f"{i} is {n}" for n, i in sorted(names.items(), key=lambda x: study_mod.natural_key(x[1])) if not study_mod.numbered(n)]
    return f"Clusters are called c and a number here: {', '.join(others)}. A name in words is kept as the cell type that came with the data." \
        if others else ""


def _same_names(units: Iterable[str], words: Mapping[str, str], what: str) -> None:
    """Where the files call a cluster T cells, c1 is the ID that Panoscope gave it. A file that says c1 without having seen that
    ID counted its clusters itself, and its c1 may be the tumour."""
    if own := sorted(set(units) & words.keys(), key=study_mod.natural_key)[:5]:
        raise ConversionRefused(f"{what} about clusters that are called {', '.join(own)}. In this study these are IDs that Panoscope gave: "
                                f"{', '.join(f'{i} is {words[i]}' for i in own)}. Nobody can tell whether the same clusters are meant. "
                                "Call each cluster by the same name in every file, or leave this one out")


def _without_markers(what: str, theirs: Iterable[str], units: set[str], names: Mapping[str, str]) -> list[str]:
    """The clusters with a marker are the ones that the study lists, so of any other no page shows a result. Results that share no
    cluster with the markers are about others, or call them otherwise: left out, they would read as "nothing found"."""
    of, called_there = set(theirs), {i: n for n, i in names.items()}

    def say(some: set[str]) -> str:
        return ", ".join(called_there.get(u, u) for u in sorted(some, key=study_mod.natural_key)[:5])
    if of and not of & units:
        raise ConversionRefused(f"{what} has results for the clusters {say(of)}, and the marker table for {say(units)}. They have none in "
                                "common. Call each cluster by the same name in every file, or leave this one out")
    return [f"{what} has results for {say(of - units)}, to which no marker is assigned, so no page shows them."] if of - units else []


def _apart(units: Iterable[str], names: Mapping[str, str], file: str) -> None:
    """1 and c1 are one cluster in two files. In one file they are two, and may not be taken together."""
    of: dict[str, str] = {}
    for u in units:
        if (other := of.setdefault(names.get(u, u), u)) != u:
            raise ConversionRefused(f"{file} has a cluster {other} and a cluster {u}, which Panoscope cannot tell apart. Give them other names")


def _keep_calls(study: Study, names: Mapping[str, str]) -> None:
    """A cluster that the files call by a word came with its cell type, so the word is the supplied call, and nobody made it here.
    A call that the study has is not replaced."""
    calls = {i: n for n, i in names.items() if not study_mod.numbered(n) and re.search(r"[^\W\d_]{2}", re.sub(r"(?i)^cluster", "", n))
             and not re.fullmatch(r"(?i)un(?:assigned|known|labell?ed|defined|annotated|classified)|none|nan|n/a|other", n)}
    if calls and not {"A", "C"} & names.keys():                                          # beside NK or Mono, B and T are cells and no letters
        calls |= {i: n for n, i in names.items() if n in ("B", "T")}
    if not calls or (study.inputs / "cluster_key.json").is_file():
        return
    to = study.interp / "annotation.json"
    was = json.loads(to.read_text(encoding="utf-8")) if to.is_file() else {"dataset": study.id, "method": "the names of the clusters in the files"}
    was["clusters"] = {i: {"cluster": i, "cell_type": n, "cell_type_short": n, "category": "", "lineage": "", "provenance": "supplied"}
                       for i, n in calls.items()} | was.get("clusters", {})
    to.parent.mkdir(exist_ok=True)
    to.write_text(json.dumps(was, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    study_mod.clear_cache()


def name_clusters(study: Study) -> list[str]:
    """Give each cluster its ID in a study made from a folder of finished results. Its tables are links into the biologist's own
    folder, so one that calls a cluster by another name becomes a copy first, with the date of the original, and the manifest says
    which are copies. Returns what to tell a person."""
    from panoscope import methods

    samples, key, tables = study.inputs / "samples", study.inputs / "cluster_key.json", {}
    for folder in (study.inputs, *samples.glob("*/")):
        for p, m in methods.recognise_inputs(folder).items():
            if m is not None:
                try:
                    t = pd.read_csv(p, dtype=str, keep_default_na=False)
                except (OSError, ValueError):                    # the checklist names it
                    continue
                tables[p] = t, m.detect_unit(t)
    said = json.loads(key.read_text(encoding="utf-8")) if key.is_file() else {}
    for p, units in (*((p, s.units) for p, (_, s) in tables.items()), (key, said)):
        if p.is_symlink() or samples.is_symlink() and samples in p.parents:       # theirs, and no copy that has the IDs already
            _same_names(units, study.worded, f"{p.relative_to(study.inputs)} is")
    names = study_mod.cluster_ids({*said, *(u for _, s in tables.values() for u in s.units)}, study.cluster_names)
    for p, (_, s) in tables.items():
        _apart(s.units, names, p.name)
    ids, first = set(names.values()), tables.get(study.inputs / "markers_top.csv")       # the build names them by the marker table, or else by any result
    units = {names.get(u, u) for _, s in ([first] if first else tables.values()) for u in s.units}
    notes = [x for p, (_, s) in tables.items()
             for x in _without_markers(str(p.relative_to(study.inputs)), (names.get(u, u) for u in s.units), units, names)]
    old = {p: x for p, x in tables.items() if not ids.issuperset(x[1].units)}
    if not old and ids.issuperset(said):
        return notes
    copied = set(study.manifest.get("copied", ()))

    def rewrite(p: Path, text: str) -> None:
        date = p.stat().st_mtime_ns
        p.unlink()                                               # the link, never what it leads to
        p.write_text(text, encoding="utf-8")
        os.utime(p, ns=(date, date))
        copied.add(p.relative_to(study.inputs).parts[0])
    if samples.is_symlink():
        theirs = samples.resolve()
        samples.unlink()
        shutil.copytree(theirs, samples)
        copied.add(samples.name)
    for p, (t, s) in old.items():
        rewrite(p, t.assign(**{s.unit_column: [names.get(n.strip(), n) for n in t[s.unit_column]]}).to_csv(index=False))
    if not ids.issuperset(said):
        rewrite(key, json.dumps({names.get(n, n): v for n, v in said.items()}, indent=2, ensure_ascii=False) + "\n")
    _write_manifest(study, {**study.manifest, "cluster_names": names, "copied": sorted(copied),
                            "clusters": sorted(units, key=study_mod.natural_key)})
    _keep_calls(study, names)
    return notes


def _finish(study: Study, man: Mapping[str, Any], folders: list[Path]) -> list[str]:
    """The last step of :func:`load` and of :func:`add`: import the signed packages, give each cluster its ID, put each table
    where the build reads it, and record the panel and the clusters of the study. Returns what to tell a person."""
    cells = pd.read_parquet(study.viz / "cells.parquet")
    _write_manifest(study, {**man, "clusters": []})      # the cells say which clusters there are, not an earlier result
    came = [(folder, _import(study, folder)) for folder in folders]
    known, before = set(cells["cluster"].dropna()), man.get("cluster_names", {})
    names = study_mod.cluster_ids(known or {u for pkg in results.for_study(study) for u in _named(pkg)}, before)
    if not known <= set(names.values()):                         # as the files call them, and not renamed before
        _apart(sorted(known), names, "the table of cells")
        cells["cluster"] = cells["cluster"].map(names)
        write_cells(cells, study.viz)
        known = set(cells["cluster"])
    man = {**man, "cluster_names": names}
    _write_manifest(study, {**man, "clusters": []})
    for _, at in came if not before else ():                     # nobody has seen these IDs yet, so a package cannot mean them
        _same_names(_named(pkg := results.load(at)), study.worded, f"the {pkg.spec.name} results are")
    _keep_calls(study, names)
    notes = [*filter(None, [called({n: i for n, i in names.items() if n not in before})])]
    notes += [x for folder, at in came for x in _add_result(study, folder, results.in_study(results.load(at), study), cells.dropna(subset="cluster"))]
    held = results.for_study(study)
    for pkg in held if known else ():
        if strange := _named(pkg) - known:                       # clusters counted from 0 in one file and from 1 in the other
            theirs = {i: n for n, i in names.items() if not study_mod.numbered(n)}
            raise ConversionRefused(f"the {pkg.spec.name} results are about clusters that no cell belongs to: {', '.join(sorted(strange)[:5])}. "
                                    f"The cells have {', '.join(theirs.get(u, u) for u in sorted(known, key=study_mod.natural_key)[:5])}")
    if held and not known:
        notes.append("No file says which cluster each cell is in, so the clusters cannot be drawn on the tissue.")
    notes += _tested_panel(study, held) if folders else []
    # As the build will name them: by the marker table, or else by the cells, or else by any result.
    table = study.inputs / "markers_top.csv"
    named = {str(c).strip() for c in pd.read_csv(table)["top_cluster"] if not is_no_signal(c)} if table.is_file() else set()
    if named and (without := known - named):
        notes.append(f"No marker is assigned to {', '.join(sorted(without, key=study_mod.natural_key))}, so the pages do not list "
                     "what is known of it.")
    if named and not known:                                      # no cell says which clusters there are
        notes += [x for pkg in held for x in _without_markers(f"the {pkg.spec.name} package", _named(pkg), named, names)]
    if named := named or known or {u for pkg in held for u in _named(pkg)}:
        _write_manifest(study, {**man, "clusters": sorted(named, key=study_mod.natural_key)})
    return notes


def _add_result(study: Study, folder: Path, pkg: results.Package, cells: pd.DataFrame) -> list[str]:
    """Put the table of a package that came from ``folder`` where the build reads it. Returns what to tell a person."""
    from panoscope import methods

    notes: list[str] = []
    if said := results.by_our_ids(pkg):
        notes.append(f"In {folder}, {said}.")
    # The import compared who shares a donor with what was confirmed, for the samples that both name.
    samples = set(pd.read_csv(study.inputs / "samples.csv", dtype=str, keep_default_na=False)["sample"])
    if other := sorted(set(pkg.groups["sample"]) - samples):
        notes.append(f"{folder / 'groups.csv'} names samples that the files do not: {', '.join(other[:5])}. "
                     "Their donors could not be compared with the ones confirmed.")
    if {"cell_id", "cluster"} <= set(pkg.groups):
        said = pkg.groups[pkg.groups["cluster"] != ""].drop_duplicates("cell_id").set_index("cell_id")["cluster"]
        theirs = cells["cell_id"].map(look.as_text(said))
        if n := int((theirs.notna() & (theirs != cells["cluster"])).sum()):
            raise ConversionRefused(f"{folder / 'groups.csv'} puts {n:,} of {len(cells):,} cells in another cluster than {study.id} "
                                    "does. The study's clusters are not replaced, and these results are about others")
    method = methods.recognise(pd.read_csv(pkg.folder / "results.csv"))
    # The build reads one marker table, jazzPanda's. A second method's would be copied over it.
    if method is None or method != methods.for_workflow(method.workflow)[0]:
        return [*notes, f"The {pkg.spec.name} results are kept with the study and shown as they are. Only jazzPanda's markers get a confidence band."]
    to = study.inputs / _TABLE[method.workflow].format(method=method.name)
    table = pkg.results.to_csv(index=False)                      # with the study's IDs for its clusters
    if to.is_file() and to.read_text(encoding="utf-8") != table:
        raise ConversionRefused(f"{study.id} already has a table {to.name}, and it does not come from {folder}. It is not replaced")
    to.write_text(table, encoding="utf-8")
    if to.name == "markers_top.csv" and len(samples) > 1:
        notes.append("These markers are one result for all samples together, so whether the samples agree was not assessed.")
    return notes


def _tested_panel(study: Study, held: Iterable[results.Package]) -> list[str]:
    """The study's panel is what its results tested. A gene that was measured and not tested is listed
    with the reason, so that its absence is never read as a finding."""
    untested: dict[str, str] = {}            # gene, upper case -> why no result says anything about it; "" when one does
    for pkg in held:
        for gene, why in results.not_tested(pkg).items():
            untested[gene] = why and untested.get(gene, why)
    panel, left = pd.read_parquet(study.inputs / "panel.parquet"), study.inputs / "left_out.csv"
    if left.is_file():                       # left out by earlier results, and perhaps tested by these
        panel = pd.concat([panel, pd.read_csv(left, dtype=str, keep_default_na=False)], ignore_index=True).fillna("").drop_duplicates("gene")
    panel["why"] = panel["gene"].str.upper().map(untested).fillna("was measured, but is in no result of this study")
    out = panel["why"] != ""
    if not untested or not (out.any() or left.is_file()):
        return []
    panel[~out].drop(columns="why").to_parquet(study.inputs / "panel.parquet", index=False)
    panel.loc[out, ["gene", "why", "ensembl_id", "annotation"]].to_csv(left, index=False)
    return [f"{out.sum()} measured gene(s) were not tested by these results. They are listed in left_out.csv."] if out.any() else []
