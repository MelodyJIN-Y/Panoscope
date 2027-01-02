"""The ``panoscope`` console script. ``panoscope --help`` lists the verbs.

Thin: every verb delegates and this module only parses arguments and prints. Heavy
imports happen *inside* the verb that needs them, so ``panoscope doctor`` still
answers on an install missing the ``app`` or ``agent`` extras.
"""

from __future__ import annotations

import argparse
import contextvars
import importlib.util
import json
import os
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from panoscope.data import layout
from panoscope.data.study import NOT_YET_CALLED, Study

# Env vars that hold a secret. ``doctor`` reports presence only and never the value
# or any prefix of it; a diagnostic that leaks a key is worse than no diagnostic.
_CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "NCBI_API_KEY", "NCBI_ADMIN_EMAIL")

_DEP_GROUPS: dict[str, tuple[str, ...]] = {
    "core":   ("pandas", "numpy", "pyarrow", "pyyaml"),
    "app":    ("streamlit", "plotly"),
    "agent":  ("anthropic", "langchain", "langchain-anthropic", "langgraph", "deepagents", "mcp", "python-dotenv"),
    "spatial": ("spatialdata", "anndata", "scipy"),
    "export": ("python-docx", "fpdf2"),
}


def _settings() -> None:
    """Read the .env of the folder this is started from. What the shell sets wins."""
    try:
        from dotenv import load_dotenv
    except ImportError:             # an install without the agent extra
        return
    load_dotenv(Path.cwd() / ".env")


def _resolve_study_id(explicit: Optional[str]) -> str:
    """An id from the flag, the environment, or the one study there is. Else explain. The study is then
    opened where it was loaded to, which for somebody's own files is not where the demo lives."""
    known = layout.known_studies()
    sid = explicit or layout.default_study_id() or (known[0][1] if len(known) == 1 else None)
    if not sid:
        raise SystemExit(
            "No study specified. Pass --study, or set "
            f"{layout.ENV_STUDY}. Available: {', '.join(dict.fromkeys(i for _, i in known)) or '(none found)'}"
        )
    layout.set_session_root(layout.root_of(sid))
    return sid


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def _cmd_run(args: argparse.Namespace) -> int:
    """Launch the Streamlit app as a subprocess.

    Streamlit owns the process: it re-executes the script on every rerun, so the app
    cannot be called in-process. ``sys.executable -m streamlit`` keeps it in this
    interpreter rather than whichever ``streamlit`` is first on PATH, which is the
    bug that makes the UI silently render against an older Streamlit.
    """
    app = Path(__file__).resolve().parent / "app.py"
    if not app.is_file():  # pragma: no cover - only reachable on a broken install
        raise SystemExit(f"App entrypoint missing: {app}")
    env = os.environ.copy()
    if args.study:
        if layout.root_of(args.study) is None:
            raise SystemExit(f"No study called {args.study}. There are: "
                             f"{', '.join(dict.fromkeys(i for _, i in layout.known_studies())) or 'none yet'}")
        env[layout.ENV_STUDY] = args.study      # the app looks for it in the same places
    cmd = [sys.executable, "-m", "streamlit", "run", str(app)]
    # Streamlit's own STREAMLIT_* env vars configure port/headless/etc; no passthrough.
    if importlib.util.find_spec("streamlit") is None:
        raise ModuleNotFoundError(name="streamlit")
    print(f"[panoscope] {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, env=env)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _cmd_build(args: argparse.Namespace) -> int:
    """(Re)build a study tree. Deterministic unless --notes asks for the live stage."""
    from panoscope.pipeline.run import run as run_pipeline

    study_id = _resolve_study_id(args.study)
    # Before the pipeline, because ``run()`` creates the dataset directory as its
    # first act: an unknown id left an empty directory in the store and then died
    # with a raw traceback.
    study = Study.open(study_id).require()
    if args.official_sources_only is not None:              # kept with the study, so that its pages read the same sources
        path = study.dir / "manifest.json"
        man = json.loads(path.read_text(encoding="utf-8")) | {"official_sources_only": args.official_sources_only}
        path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    from panoscope.reference import view as ref_view
    if need := ref_view.not_downloaded(study):
        print(f"[panoscope] not downloaded yet: {', '.join(type(s).__name__ for s in need)}. Without them most cell types have no marker "
              "list, so a call gets no confidence. Run panoscope reference fetch, then build again.")
    try:
        out = run_pipeline(study_id, notes=args.notes)
    except (ValueError, LookupError, OSError, RuntimeError) as exc:     # a refusal is a sentence to act on, not a traceback
        raise SystemExit(f"[panoscope] {study_id} was not built: {exc if ' ' in str(exc) else repr(exc)}") from exc
    print(f"[panoscope] built {out}" + (" (+ live notes)" if args.notes else ""))
    return 0


def _cmd_annotate(args: argparse.Namespace) -> int:
    """LIVE: propose a cell type per open cluster with the model, then rebuild."""
    from panoscope.pipeline.stages import annotate

    study_id = _resolve_study_id(args.study)
    Study.open(study_id).require()
    got = annotate.propose(study_id, force=args.force)
    print(f"[panoscope] clusters with a proposal: {len(got)}. Each is yours to accept or replace")
    return 0


# --------------------------------------------------------------------------- #
# explain
# --------------------------------------------------------------------------- #
# The composition root ``explain`` renders lives in ``pipeline/records.py``, shared
# with ``panoscope build``.


def _cmd_explain(args: argparse.Namespace) -> int:
    """Render the interpretation record for one unit.

    The record is **built**, not read, through the same functions the pipeline uses.
    ``--json`` emits the committed v1 per-unit file (``core/compat.py``'s view);
    ``--record`` emits the record itself.

    A supplied call that nobody has asked to see is left out, and the record is then built without it.
    ``--reveal`` shows it and writes that down in the case, as a tap on the page does.
    """
    from panoscope.cases import view
    from panoscope.cases.store import CaseError

    # ``require`` names the typo and lists the real studies. ``Study.open``
    # deliberately never validates, so a mistyped --study was reported as an
    # existing study with no units -- blaming the unit for a study-id error.
    study = Study.open(_resolve_study_id(args.study)).require()
    # Stage 0, the same gate ``build`` runs: a store missing a capability frame
    # must refuse, not render a complete-looking record without that frame.
    from panoscope.pipeline.stages.validate import validate

    try:
        validate(study.id)
    except ValueError as exc:  # a blocked store is a user error, not a traceback
        raise SystemExit(str(exc)) from exc
    unit = study.cluster(args.unit)
    if unit not in study.units:
        raise SystemExit(
            f"No interpretation for unit {unit!r} in study {study.id!r}. "
            f"Units present: {', '.join(study.units) or '(none)'}"
        )

    try:
        hidden = unit in view.hidden_now(study) and study.label_for(unit) not in ("", NOT_YET_CALLED)
    except CaseError as exc:
        raise SystemExit(str(exc)) from exc
    if hidden and args.reveal:
        _ask_to_see(study, [unit], "asked for it with panoscope explain --reveal")
        hidden = False
    if hidden and (args.json or args.record):
        raise SystemExit(f"Nobody has asked to see the supplied call of {unit}, and this record names it. {_REVEAL}")

    if args.json:
        from panoscope.pipeline import paths

        path = paths.cluster_json(study.id, unit, study.data_root / "studies")
        if not path.is_file():
            raise SystemExit(f"No committed v1 record at {path}.")
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")),
                         indent=2, ensure_ascii=False))
        return 0

    from panoscope.core import record as core_record
    from panoscope.pipeline import records

    built = records.build(study, unit, uncalled=hidden)
    if args.record:
        print(json.dumps(core_record.to_dict(built.record).value, indent=2,
                         ensure_ascii=False))
        return 0
    for line in _render_record(study, built, hidden=hidden):
        print(line)
    return 0


def _band_from(record: Any) -> str:
    """The band, read back off the record's own spine.

    The last ``confidence``-step decision's outcome (``core/verdict.py``); read, never
    re-derived, so the renderer cannot disagree with the record.
    """
    steps = [d for d in record.decisions if d.step == "confidence"]
    return steps[-1].outcome if steps else "(no band decision)"


def _render_record(study: Study, built: Any, *, hidden: bool = False) -> list[str]:
    """Pure projection of one record. No statistic is derived here. ``hidden``: it was built without a supplied call
    that nobody has asked to see, and says so."""
    from panoscope.core import record as core_record
    from panoscope.types.measured import MeasuredState

    rec, ev, verdict = built.record, built.evidence, built.verdict
    out: list[str] = [f"{study.id} / {rec.unit} — {built.label.cell_type}"]
    out.append("=" * len(out[0]))
    if hidden:
        out += ["Nobody has asked to see the supplied call, so it is not given here.",
                "Its confidence and everything else that rests on it are left out too.", _REVEAL]
    else:
        out.append(f"band          {_band_from(rec):<16}[from the record's decisions]")
        out.append(f"verify        {str(bool(verdict.verify)).upper():<16}"
                   "[core/verdict rubric; the record has no field for it]")
        out.append(f"band basis    {verdict.basis}")
        out.append(f"lineage       {' / '.join(filter(None, (built.label.lineage, built.label.category))) or 'not stated'}")
    out.append(f"task          {rec.task_kind.value}  ·  {ev.module}  "
               f"·  spec {rec.spec_version}")
    generated = ", ".join(
        f"{f}={'present' if getattr(rec, f) is not None else 'not generated'}"
        for f in core_record.GENERATED_FIELDS
    )
    out.append(f"generated     {generated}  (every other field is deterministic)")
    if verdict.fragile:
        out.append("flag          small_n: few markers support this unit")

    r = rec.reading
    out.append("")
    out.append(f"reading       {r.path}")
    out.append(f"  sha256      {r.sha256}")
    out.append(f"  columns     unit={r.unit_column}  statistic={r.statistic_column}"
               f"  unit_kind={r.unit_kind}")
    out.append(f"  rows        {r.rows_in} read, {r.rows_dropped} dropped")
    out.extend(f"                - {why}: {n}" for why, n in r.drop_reasons)
    out.append(f"  clustering  {r.clustering_mode}")
    out.append("  frames      " + "  ".join(f"{f.name}={f.size}" for f in r.frames))
    # "at least one frame", not "no frame". ``read_tidy`` builds this set with
    # ``not all(f.contains(e) for f in kind_frames)``, and this study declares TWO
    # gene frames -- panel (280) and detect (231). The 49 genes given to no cluster land here
    # by failing detect alone, while the panel admits every one of them, so the old
    # wording asserted they were never probed. That is the collapse the four-state
    # lattice exists to stop, printed by the command a reviewer uses to audit it.
    out.append(f"  outside the capability frame: {len(r.entities_outside_frame)} "
               f"entity(s) the method named that at least one frame does not admit")

    out.append("")
    out.append(f"evidence (measured — {ev.module} {r.statistic_column})")
    observed = [i for i in ev.items if i.measured.carries_number]
    if not observed:
        out.append("  (none recorded)")
    for i in observed:
        canon = any(e.id.upper() in built.canonical for e in i.subject.entities())
        out.append(
            f"  {'*' if canon else ' '} {i.subject.display():<10} "
            f"{r.statistic_column}={_num(i.statistic)}"
            f"  {'  '.join(f'{k}={_num(v)}' for k, v in i.corroborating)}"
        )
        out.extend(f"      caveat: {f}" for f in i.flags)
    if built.canonical:                 # with no call, or a hidden one, there is no list to say this of
        out.append("  (* canonical for this label, from the study annotation)")

    # The productive half, between the two this already printed. A record that lists
    # what was observed and what was never measured, and says nothing about what was
    # measured and came up empty, reads as though nothing else was tested -- the
    # four-states-into-two collapse, in the renderer rather than in the lattice.
    # The canonical ones are NAMED because the study's marker list selects which
    # absences are worth reporting; it supplies no value, and there is none to supply.
    tested = [i for i in ev.items
              if i.measured.state is MeasuredState.TESTED_ABSENT]
    out.append("")
    out.append(f"tested, not reported here ({len(tested)}) — absence IS evidence")
    canon_absent = [i for i in tested
                    if any(e.id.upper() in built.canonical
                           for e in i.subject.entities())]
    for i in canon_absent:
        out.append(f"  * {i.subject.display()}: in {i.measured.frame}, tested, not a marker here")
    if not tested:
        out.append("  (none — every entity in frame was reported for this unit)")
    elif built.canonical and not canon_absent:
        out.append("  (none of this label's canonical markers is among them)")

    never = [i for i in ev.items
             if i.measured.state is MeasuredState.NEVER_MEASURED]
    no_cluster = [i for i in never if i.measured.frame.startswith("detect:")]     # on the panel, so they were measured
    left = [i for i in never if i.subject.display().upper() in study.left_out]            # and so were these
    off = [i for i in never if i not in no_cluster and i not in left]
    for said, got in [("measured, given to no cluster", no_cluster)] * bool(no_cluster) + [
            ("measured, but left out of this analysis", left)] * bool(left) + [("never measured", off)]:
        out.append("")
        out.append(f"{said} ({len(got)}) — absence is NOT evidence")
        for i in got:
            out.append(f"  - {i.subject.display()}: outside {i.measured.frame}")
    if built.canonical and not off:
        out.append("  (none among this label's canonical markers)")
    # The read-level fact, which is about the READ rather than this label's canon.
    # Only names the list above did not already print (``entities_outside_frame``
    # is a superset), so nothing is counted twice.
    shown = {i.subject.display() for i in never}
    extra = [e for e in r.entities_outside_frame if str(e) not in shown]
    if extra:
        out.append(f"  and {len(extra)} further entity(s) in this read lie outside "
                   "a capability frame — their absence argues nothing either")
    elif not never:
        out.append("  (and nothing in this read lies outside a capability frame)")

    if verdict.demotions:
        out.append("")
        out.append(f"band adjustments ({len(verdict.demotions)})")
        for d in rec.decisions:
            if d.step == "confidence" and d.rule in verdict.demotions:
                out.append(f"  - {d.rule} -> {d.outcome}: {'; '.join(d.because)}")

    if rec.claims_used:
        out.append("")
        out.append(f"claims used ({len(rec.claims_used)})")
        out.extend(f"  {cid} -> {v}" for cid, v in rec.claims_used)
    if rec.undecidable:
        out.append("")
        out.append(f"undecidable ({len(rec.undecidable)})")
        out.extend(f"  - {u}" for u in rec.undecidable)

    also = ["given to no cluster"] * bool(no_cluster) + ["left out of this analysis"] * bool(left)
    out.append("")
    out.append(f"source trace ({len(rec.decisions)}) — every line resolves to its subject"
               + (f"; never_measured is also the code of a gene {' or '.join(also)}" if also else ""))
    for d in rec.decisions:
        out.append(f"  {d.rule} -> {d.outcome}"
                   + (f"  [{'  '.join(d.refs)}]" if d.refs else ""))
    out.append("")
    out.append(f"record        {core_record.path_for(study.interp, rec).value}"
               "  (not written by explain)")
    return out


def _num(v: object) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "n/a"


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
def _cmd_diff(args: argparse.Namespace) -> int:
    """What differs between two builds, one line each, causes first. Like ``diff``, it ends with 1 when something does.

    A supplied call that nobody has asked to see stays out. The lines of another cluster can give it away, because its
    rivals are chosen from all calls: when the record of such a cluster differs, those that differ are only named."""
    from panoscope.cases import view
    from panoscope.cases.store import CaseError

    folders, here = [], {}
    for given in (args.first, args.second):
        folder = Path(given) if Path(given).is_dir() else layout.study_dir(given, layout.root_of(given))
        if not (folder / "manifest.json").is_file():
            raise SystemExit(f"{given} is neither a study nor the folder of one")
        manifest = _json(folder / "manifest.json")
        if "inputs" not in manifest:
            raise SystemExit(f"{given} has not been built yet, so there is nothing to compare. `panoscope build` does that")
        folders.append(folder)
        name = str(manifest.get("dataset_id") or folder.resolve().name)     # a copy is the study it is a copy of
        if root := layout.root_of(name):
            here[name] = Study(id=name, data_root=root)
    plain, moved = _differences(*folders)
    try:
        hidden = {name: view.hidden_now(s) for name, s in here.items()}
    except CaseError as exc:
        raise SystemExit(str(exc)) from exc
    # A cluster that no study here has is hidden too: nobody can have asked.
    shown = {u for s in here.values() for u in s.units} - set().union(*hidden.values())
    differ = dict.fromkeys(u for u, _line in moved if u)
    held = [u for u in differ if u not in shown]
    if held and args.reveal:
        for name, s in here.items():
            _ask_to_see(s, [u for u in held if u in hidden[name]], "asked for it with panoscope diff --reveal")
    elif held:
        moved = [("", f"{u}: differs") for u in differ] + [
            ("", f"What differs is left out, because nobody has asked to see the supplied call of {', '.join(held)}. {_REVEAL}")]
    print("\n".join([*plain, *(line for _u, line in moved)]) or "The same calls and the same records, from the same files.")
    return 1 if plain or moved else 0


_REVEAL = "Add --reveal to see it. The case then records that you asked, as it does for a tap on the page."


def _ask_to_see(study: Study, units: Sequence[str], how: str) -> None:
    """Record it in the case the app would open. A ``Session`` would do the same, but needs the agent extra."""
    from panoscope.agents.desk import Desk
    from panoscope.agents.evidence import Book
    from panoscope.cases.bench import now

    book = Book(study)
    for u in units:
        Desk("biologist", study, book).about(u, "marker-analysis").reveal(now(), how)


def _json(path: Path, clean: Callable[[str], str] = str) -> Any:
    try:
        return json.loads(clean(path.read_text("utf-8")))
    except ValueError as exc:
        raise SystemExit(f"{path} is damaged, so nothing can be compared: {exc}") from exc


def _differences(first: Path, second: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """What a build can come from (its files, what was said about the study, a reference release, the code) and the
    methods' own numbers; then (cluster, line) for each call and each line of the records, which can give a call away.
    Stored text a model wrote is not compared."""
    import csv

    from panoscope.core.record import RECORDS_DIR
    from panoscope.pipeline.manifest import sha256_file
    from panoscope.types.record import GENERATED_FIELDS

    def causes(d: Path) -> dict[tuple[str, str], str]:
        m = _json(d / "manifest.json")
        # The files themselves, not the manifest's list, which leaves out the cells, the samples' own tables and the supplied calls.
        # conversion.json only says who made the others and when.
        files = [*(d / "inputs").rglob("*"), d / "interp" / "annotation.json", *(d / "viz").glob("cells.*"), d / "viz" / "expr.parquet"]
        return {("", f"input {str(p.relative_to(d)).removeprefix('inputs/')}"): sha256_file(p)[:12] for p in sorted(files)
                if p.is_file() and not p.name.startswith(".") and p.name != "conversion.json"} | {
            ("", f"reference {k}"): str(v) for k, v in (m.get("reference") or {}).items()} | {
            ("", k): str(m[k]) for k in ("tissue", "tissue_id", "platform", "samples", "clustering_mode", "pipeline_version", "spec_version") if k in m}

    def calls(d: Path) -> dict[tuple[str, str], str]:
        table = d / "interp" / "verdicts.csv"
        with table.open(encoding="utf-8", newline="") if table.is_file() else open(os.devnull) as fh:
            return {(row["cluster"], k): v for row in csv.DictReader(fh) for k, v in row.items() if k != "cluster"}

    def numbers(d: Path) -> dict[tuple[str, str], str]:
        out = {}
        for p in sorted((d / "interp" / "clusters").glob("*.json")):
            c = _json(p)
            out |= {(c["cluster"], f"{x['gene']} {k}"): str(x.get(k)) for x in c["evidence"] for k in ("glm_coef", "pearson")}
        for p in sorted((d / "interp" / "enrichment").glob("*.json")):
            c = _json(p)
            out |= {(c["cluster"], x["gene_set"]): f"{x['tier']}, {x['score']}, through {', '.join(x.get('genes_selected') or x['leading_edge'])}"
                    for x in c["all_tested"]}
        return out

    def records(d: Path) -> dict[tuple[str, str], str]:
        out = {}
        root = d / "interp" / RECORDS_DIR
        # A frame carries the name of its study ("panel:my_study"): the same panel in two studies is no difference.
        names = {d.resolve().name, str(_json(d / "manifest.json").get("dataset_id") or "")} - {""}
        words = "|".join(re.escape(json.dumps(n)[1:-1]) for n in sorted(names, key=len, reverse=True))
        own = re.compile(rf"\b(panel|detect|annotation|clusters|dataset):(?:{words})(?![\w-])")
        for p in sorted(root.rglob("*.json")):
            r = _json(p, partial(own.sub, r"\1:this study"))
            unit, about = r.pop("unit"), p.parent.relative_to(root)
            out |= {(unit, f"{about} {x['rule']} [{', '.join(x['refs'])}]"): f"{x['outcome']}: {'; '.join(x['because'])}" for x in r.pop("decisions")}
            # How the table was read is the same for every cluster, and its fingerprints only repeat a cause.
            read = {("", f"{about} {k}"): v for k, v in r.pop("reading").items() if k not in ("sha256", "frames")}
            out |= {k: json.dumps(v, ensure_ascii=False) for k, v in (read | {(unit, f"{about} {k}"): v for k, v in r.items()
                                                                              if k not in GENERATED_FIELDS}).items()}
        return out

    def lines(read: Any) -> list[tuple[str, str]]:
        a, b = read(first), read(second)
        return [(k[0], f"{' '.join(filter(None, k))}: " + (f"only in the second: {b[k]}" if k not in a else f"only in the first: {a[k]}"
                                                           if k not in b else f"{a[k]} -> {b[k]}"))
                for k in dict.fromkeys([*a, *b]) if a.get(k) != b.get(k)]

    return [line for _u, line in (*lines(causes), *lines(numbers))], [*lines(calls), *lines(records)]


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Resolved paths, studies, versions and credential presence. Never a secret."""
    print("panoscope doctor")
    print("================")
    print()
    print("interpreter")
    print(f"  python        {sys.version.split()[0]}  ({sys.executable})")
    print(f"  panoscope     {_dist_version('panoscope')}")
    print(f"  package at    {Path(__file__).resolve().parent}")

    print()
    print("paths")
    data_root = layout.resolve_data_root()
    print(f"  cwd           {Path.cwd()}")
    print(f"  data root     {data_root}  [{'ok' if data_root.is_dir() else 'MISSING'}]")
    print(f"  {layout.ENV_DATA_ROOT:<13} {os.getenv(layout.ENV_DATA_ROOT) or '(unset)'}")
    how = "from env" if os.getenv(layout.ENV_DATA_ROOT) else f"default; set {layout.ENV_DATA_ROOT} to move"
    print(f"  user studies  {layout.user_data_root()}  (studies built from a results folder; {how})")
    print(f"  {layout.ENV_STUDY:<13} {os.getenv(layout.ENV_STUDY) or '(unset)'}")
    print(f"  skills        {_pkg_dir_state('skills')}")
    print(f"  assets        {_pkg_dir_state('assets')}")

    print()
    from panoscope.corpus import build as corpus_build

    studies = layout.known_studies()
    print(f"studies ({len(studies)})")
    if not studies:
        print("  (none found — no manifest.json under either folder above)")
    for root, sid in studies:
        s = Study(id=sid, data_root=root)
        units = len(s.units)
        print(f"  {sid:<28} {units} units  {s.tissue or '?'} / {s.platform or '?'}")
        print(f"  {'':<28} {corpus_build.header(s)}")

    print()
    from panoscope.reference import sources as ref

    print(f"reference sources (cache {ref.cache_root()})")
    for s in ref.fetchable():
        state = "cached" if s.path.is_file() else "not fetched"
        print(f"  {type(s).__name__:<13} {s.release:<12} [{state}]  licence: {s.licence}")

    print()
    print("packages")
    for group, names in _DEP_GROUPS.items():
        rendered = "  ".join(f"{n}={_dist_version(n)}" for n in names)
        print(f"  {group:<7} {rendered}")

    print()
    print("credentials (presence only — never printed)")
    _settings()                 # the same file every other verb reads first
    for name in _CREDENTIAL_ENV:
        print(f"  {name:<20} {'present' if os.getenv(name) else 'absent'}")
    dotenv = Path.cwd() / ".env"
    print(f"  {'.env in cwd':<20} {'present' if dotenv.is_file() else 'absent'}"
          f"  ({dotenv})")
    print("  (what the shell sets, then the .env above; every command and the app read both)")
    return 0


def _cmd_reference_fetch(args: argparse.Namespace) -> int:
    """Download every reference source into the user cache; one failure does not stop the rest."""
    from panoscope.reference import sources as ref

    failed = 0
    for s in ref.fetchable():
        try:
            print(f"{type(s).__name__} {s.release}: {s.fetch()}  (licence: {s.licence})")
        except ref.SourceUnavailable as exc:
            failed += 1
            print(f"{type(s).__name__} {s.release}: not fetched -- {exc}")
    return 1 if failed else 0


def _cmd_corpus_build(args: argparse.Namespace) -> int:
    """Build, resume or top up the study's literature corpus, printing progress and the receipt."""
    from datetime import date

    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.read import Receipt
    from panoscope.corpus.store import CorpusUnavailable

    study = Study.open(_resolve_study_id(args.study)).require()
    receipt, genes = Receipt(), tuple(args.top_up or ())
    try:
        to_read = corpus_build.left(study, args.depth, genes, again=not args.resume)
        print(f"[panoscope] {corpus_build.expected(*to_read)}", flush=True)
        corpus_build.build(study, today=date.today(), receipt=receipt, depth=args.depth, limit_usd=args.limit,
                           genes=genes, resume=args.resume,
                           progress=lambda i, n, line: print(f"[{i}/{n}] {line}", flush=True))
    except CorpusUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    corpus_build.refresh_notes(study)
    print(f"[panoscope] {corpus_build.header(study)}")
    print(f"[panoscope] receipt: {receipt.text}")
    return 0


def _cmd_corpus_brief(args: argparse.Namespace) -> int:
    """Write the brief folder a biologist runs in their own LLM client."""
    from panoscope.corpus.brief import write
    from panoscope.corpus.store import CorpusUnavailable

    study = Study.open(_resolve_study_id(args.study)).require()
    try:
        out = write(study, Path(args.out) if args.out else None, tuple(args.genes or ()))
    except CorpusUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    print(f"[panoscope] brief written to {out} (paste BRIEF.md into your LLM client)")
    return 0


def _cmd_corpus_import(args: argparse.Namespace) -> int:
    """Import a corpus file built in the biologist's own LLM client, verified by code."""
    from datetime import date

    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.exchange import import_file
    from panoscope.corpus.store import CorpusUnavailable

    study = Study.open(_resolve_study_id(args.study)).require()
    try:
        _, receipt = import_file(study, args.file, today=date.today(), replace_held=args.replace)
    except CorpusUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    print("\n".join(f"[panoscope] {line}" for line in receipt))
    corpus_build.refresh_notes(study)
    print(f"[panoscope] {corpus_build.header(study)}")
    return 0


# --------------------------------------------------------------------------- #
# load, results, audit, case: a person at the terminal
# --------------------------------------------------------------------------- #
def _reply(ask: str, found: Any = None) -> str:
    """One question. Enter keeps what was found."""
    return input(f"{ask}{'' if found is None else f' [{found}]'} ").strip()


def _cmd_load(args: argparse.Namespace) -> int:
    """A folder from an instrument becomes a study: how the files fit is proposed, and a person confirms each part."""
    from datetime import date

    from panoscope import platforms
    from panoscope.agent import config as cfg
    from panoscope.agent import intake
    from panoscope.agents.models import Models
    from panoscope.convert import ConversionRefused
    from panoscope.convert.load import answered, load, propose

    p = propose(args.folder, models=Models(), platform=args.platform or "")
    for line in (*(f"{c.status}: {c.name}. {c.detail}" for c in p.checks), *p.problems, *p.notes):
        print(f"  {line}")
    if not p.questions:
        raise SystemExit("[panoscope] these files do not fit yet, so nothing was loaded")
    if p.problems:
        print("[panoscope] these files do not fit yet. They can be loaded only if an answer below puts that right.")
    print(f"[panoscope] how the files fit comes from {p.came_from}. Enter keeps what is in brackets.")
    replies: dict[str, Any] = {}
    for q in p.questions:
        where = f"{q.file}{f', {q.column}' if q.column else ''}{f'; {q.why}' if q.why else ''}"
        print(f"\n  ({where})" + (f"\n  {', '.join(q.names[:12])}{' ...' if len(q.names) > 12 else ''}" if q.names else ""))
        if q.key == "donors":
            print(f"  {q.ask}")
            replies["donors"] = {s: _reply(f"  {s}:", (q.found or {}).get(s)) for s in q.names} if q.names else {
                _reply("  sample:"): _reply("  donor:")}
        else:
            replies[q.key] = _reply(f"  {q.ask}", ", ".join(q.found) if isinstance(q.found, tuple) else q.found)
    said = {"tissue": args.tissue or _reply("\n  Which tissue?"),
            "clustering_mode": _reply("  Were the samples clustered together? Type one word: "
                                      + "; ".join(f"{word} ({means})" for word, means in platforms.base.CLUSTERING_MODES.items()) + ".")
            if len(replies["donors"]) > 1 else ""}
    try:
        made = load(p, answered(p, replies), stated=said, by=cfg.actor(), at=date.today().isoformat(),
                    study_id=args.study or "", clusters=args.clusters, packages=args.package or ())
    except ConversionRefused as exc:
        raise SystemExit(f"[panoscope] nothing was loaded: {exc}") from exc
    for line in made.notes:
        print(f"  {line}")
    draft = intake.derive(platforms.for_study(made.study), made.study)
    for line in (*(f"still needed: {m}" for m in draft.missing), *draft.problems):
        print(f"  {line}")
    print(f"[panoscope] loaded as {made.study.id}." + (f" Next: panoscope build --study {made.study.id}" if made.study.units else ""))
    return 0


def _cmd_results(args: argparse.Namespace) -> int:
    """Check, sign or import a package of method results. Nothing is imported without a person's signature."""
    from datetime import date

    from panoscope.results import package

    if args.results_command == "check":
        return package.cmd_check(args.folder)
    if args.results_command == "draft":
        from panoscope.results import draft

        study = Study.open(_resolve_study_id(args.study)).require()
        bad = [s for s in args.setting if "=" not in s]
        if bad:
            raise SystemExit(f"[panoscope] write a setting as name=value, not {bad[0]!r}")
        try:
            folder = draft(study, args.table, version=args.version, seed=args.seed, script=args.script,
                           settings={k.strip(): v for k, v in (s.split("=", 1) for s in args.setting)}, replicate=args.replicate,
                           conditions={k.strip(): [x.strip() for x in v.split(",") if x.strip()]
                                       for k, _, v in (c.partition("=") for c in args.condition)})
        except package.PackageRefused as exc:
            raise SystemExit(f"[panoscope] no package was written: {exc}") from exc
        print(f"[panoscope] wrote {folder}")
        return package.cmd_check(str(folder))
    if args.results_command == "sign":
        return package.cmd_sign(args.folder, by=args.by, role=args.role or "", at=date.today().isoformat())
    study = Study.open(_resolve_study_id(args.study)).require()
    if args.folder and not (args.clusters or (study.inputs / "conversion.json").is_file()):
        return package.cmd_import(study.id, args.folder)      # a study that came with its own results keeps the package beside them
    from panoscope.convert.load import ConversionRefused, add

    try:
        notes = add(study, packages=[args.folder] if args.folder else [], clusters=args.clusters)
    except ConversionRefused as exc:
        raise SystemExit(f"[panoscope] nothing was added: {exc}") from exc
    print(f"[panoscope] added to {study.id}")
    for line in notes:
        print(f"  {line}")
    return 0


def _package_help(usage: str) -> str:
    """``results check --help``: the format from the one place that holds it, and the ids a package may use."""
    from panoscope.analyses import ANALYSES, SPECS
    from panoscope.results import package

    ids = [f"    {a:<26}{', '.join(m for m, s in SPECS.items() if s.analysis == a)}" for a in ANALYSES]
    return "\n".join([usage, package.__doc__, "Each analysis, and the methods it can have:", "", *ids, ""])


def _cmd_audit(args: argparse.Namespace) -> int:
    """What a panel can and cannot tell apart, before or after the experiment."""
    from panoscope import panel_audit

    if args.tissue and not args.panel:
        raise SystemExit("--tissue is for a panel that no study uses yet: give its gene list with --panel")
    study = "" if args.tissue else Study.open(_resolve_study_id(args.study)).require().id
    return panel_audit.cmd_audit(study, cell_types=args.cell_type, gene_sets=args.gene_sets, panel=args.panel,
                                 tissue=args.tissue, species=args.species, markers=args.markers)


def _cmd_case(args: argparse.Namespace) -> int:
    """The signed and open cases of a study: list them, read one, or repeat one from its data without a model."""
    from panoscope.agents.evidence import Book
    from panoscope.cases import view
    from panoscope.cases.bench import recheck
    from panoscope.cases.store import Case

    study = Study.open(_resolve_study_id(args.study)).require()
    try:
        if args.case_command == "list":
            said = [f"{c.id}  " + (f"signed by {c.decision['person']}: {c.decision['action']}" if c.signed else c.step)
                    + f"  {view.outcome(c)}" for c in Case.all(study.id)]
            print("\n".join([*said, *Case.damaged(study.id), *view.out_of_step(study).values()]) or "no case has been opened yet")
        elif args.case_command == "show":
            print(view.case_text(Case.load(study.id, args.case), Book(study, hidden=view.hidden_now(study))))
        else:
            case = Case.load(study.id, args.case)
            different = [*recheck(case, study), *(x for x in view.out_of_step(study).values() if case.id in x)]
            print("\n".join(different) or "Everything came out the same.")
            return 1 if different else 0
    except ValueError as exc:                             # a CaseError, or a file of the record that cannot be read
        raise SystemExit(str(exc)) from exc
    return 0


def _dist_version(name: str) -> str:
    import importlib.metadata as md

    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not installed"


def _pkg_dir_state(name: str) -> str:
    d = Path(__file__).resolve().parent / name
    return f"{d}  [{'ok' if d.is_dir() else 'MISSING'}]"


# --------------------------------------------------------------------------- #
# entrypoint
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="panoscope",
        description="Panoscope: a human-in-the-loop interpretation layer for bioinformatics results.",
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="<command>")

    p_run = sub.add_parser("run", help="launch the review app")
    p_run.add_argument("--study", help=f"study id (default: ${layout.ENV_STUDY})")
    p_run.set_defaults(func=_cmd_run)

    p_build = sub.add_parser("build", help="(re)build a study tree (deterministic)")
    p_build.add_argument("--study", help="study id")
    p_build.add_argument(
        "--notes", action="store_true",
        help="also run the LIVE notes stage (real PubMed; needs network + credentials)",
    )
    p_build.add_argument(
        "--official-sources-only", action=argparse.BooleanOptionalAction, default=None,
        help="read known markers only from sources with an open licence and from the lab's own list; "
             "kept for this study until it is turned off",
    )
    p_build.set_defaults(func=_cmd_build)

    p_ann = sub.add_parser("annotate", help="LIVE: propose cell types for open clusters "
                           "(your own model key); a build never does this")
    p_ann.add_argument("--study", help="study id")
    p_ann.add_argument("--force", action="store_true", help="re-propose every cluster")
    p_ann.set_defaults(func=_cmd_annotate)

    p_explain = sub.add_parser("explain", help="render the interpretation record for one unit")
    p_explain.add_argument("unit", help="unit id, e.g. c1")
    p_explain.add_argument("--study", help="study id")
    p_explain.add_argument("--json", action="store_true",
                           help="emit the committed v1 per-unit file verbatim")
    p_explain.add_argument("--record", action="store_true",
                           help="emit the InterpretationRecord as JSON")
    p_explain.add_argument("--reveal", action="store_true",
                           help="show the supplied call and its confidence, which are left out until somebody asks; "
                                "the case records that you asked")
    p_explain.set_defaults(func=_cmd_explain)

    p_diff = sub.add_parser("diff", help="what differs between two builds, and what it can come from")
    p_diff.add_argument("first", help="a study, or the folder of one")
    p_diff.add_argument("second", help="the other one, such as an earlier copy")
    p_diff.add_argument("--reveal", action="store_true", help="show also what differs when nobody has asked to see the supplied call "
                        "of a cluster that differs; its case records that you asked")
    p_diff.set_defaults(func=_cmd_diff)

    p_load = sub.add_parser("load", help="turn an instrument's folder into a study, with your confirmation "
                            "(an AI is asked only when no known layout fits; it never sees a cell)")
    p_load.add_argument("folder", help="the folder as the instrument wrote it, a folder with one .h5ad, or a SpatialData store")
    p_load.add_argument("--platform", help="what made it, e.g. CosMx; needed unless the files say so")
    p_load.add_argument("--tissue", help="e.g. 'human lung' (asked when left out)")
    p_load.add_argument("--study", help="an id for the new study (default: from the folder's name)")
    p_load.add_argument("--clusters", help="a table with a cell id and a cluster for each cell")
    p_load.add_argument("--package", action="append", metavar="FOLDER", help="a signed results package; may be repeated")
    p_load.set_defaults(func=_cmd_load)

    p_res = sub.add_parser("results", help="method results from outside: check, sign, import")
    p_res_sub = p_res.add_subparsers(dest="results_command", required=True, metavar="<action>")
    for name, what in (("check", "say what is wrong with a package; its --help prints the format"),
                       ("sign", "put your name to a package that passed"),
                       ("import", "add a signed package to a study")):
        p = p_res_sub.add_parser(name, help=what)
        p.add_argument("folder", help="the package", nargs="?" if name == "import" else None)
        if name == "sign":
            p.add_argument("--by", required=True, help="your name")
            p.add_argument("--role", help="your role, e.g. bioinformatician")
        if name == "import":
            p.add_argument("--study", help="study id")
            p.add_argument("--clusters", help="a table with a cell id and a cluster for each cell, for a study loaded from raw data "
                                              "without clusters; with a package or without one")
        if name == "check":
            p.format_help = lambda usage=p.format_help: _package_help(usage())      # read only when somebody asks
        p.set_defaults(func=_cmd_results)

    p = p_res_sub.add_parser("draft", help="write a package from a method's table alone; what you do not say is marked as not recorded")
    p.add_argument("table", help="the method's own table, e.g. jazzPanda_top_marker.csv")
    p.add_argument("--study", help="study id")
    p.add_argument("--version", default="", help="the version of the method's package")
    p.add_argument("--seed", default="", help="the random seed, or why there is none")
    p.add_argument("--script", help="the script that made the table")
    p.add_argument("--setting", action="append", default=[], metavar="NAME=VALUE", help="a setting of the run; may be repeated")
    p.add_argument("--condition", action="append", default=[], metavar="NAME=SAMPLE,SAMPLE",
                   help="for a comparison, given twice: first the condition that was tested, then the one it was compared with")
    p.add_argument("--replicate", default="", choices=("donor", "sample", "cell"), help="for a comparison: what counted as one observation")
    p.set_defaults(func=_cmd_results)

    p_audit = sub.add_parser("audit", help="what a panel can and cannot tell apart, before or after it is run")
    p_audit.add_argument("--study", help="study id; with --panel, a study of the same tissue")
    p_audit.add_argument("--panel", metavar="FILE", help="a panel not run yet: one gene a line, a table with a gene column, or the panel file from 10x")
    p_audit.add_argument("--tissue", default="", help="with --panel, when no study of this tissue is loaded")
    p_audit.add_argument("--species", default="", help="with --tissue (default: human)")
    p_audit.add_argument("--markers", metavar="CSV", help="with --tissue, your own list: cell_type, gene, tissue")
    p_audit.add_argument("--cell-type", nargs="+", metavar="TYPE",
                         help="the types you expect (default: the study's; with --tissue, all that have markers)")
    p_audit.add_argument("--gene-sets", metavar="GMT", help="gene sets to check, as a .gmt file")
    p_audit.set_defaults(func=_cmd_audit)

    p_case = sub.add_parser("case", help="the record of each decision: list, show, recheck")
    p_case_sub = p_case.add_subparsers(dest="case_command", required=True, metavar="<action>")
    for name, what in (("list", "every case of the study"), ("show", "one case as text"),
                       ("recheck", "repeat a case from its data, with no model, and say what differs")):
        p = p_case_sub.add_parser(name, help=what)
        if name != "list":
            p.add_argument("case", help="case id, e.g. marker-analysis--c8--001")
        p.add_argument("--study", help="study id")
        p.set_defaults(func=_cmd_case)

    p_doctor = sub.add_parser("doctor", help="resolved paths, studies, versions, credentials")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_ref = sub.add_parser("reference", help="reference sources (fetched, never bundled)")
    p_ref_sub = p_ref.add_subparsers(dest="ref_command", required=True, metavar="<action>")
    p_ref_sub.add_parser("fetch", help="download every source into the user cache"
                         ).set_defaults(func=_cmd_reference_fetch)

    p_corpus = sub.add_parser("corpus", help="the study's literature corpus (your own model key)")
    p_corpus_sub = p_corpus.add_subparsers(dest="corpus_command", required=True, metavar="<action>")
    p_cb = p_corpus_sub.add_parser("build", help="read the papers this study needs; safe to stop, and --resume goes on. "
                                   "Building again without it reads, and pays for, everything again")
    p_cb.add_argument("--study", help="study id")
    p_cb.add_argument("--depth", choices=("both", "full", "light"), default="both",
                      help="read only the results' genes (full) or only the rest of the panel (light); "
                           "add the other later with --resume")
    p_cb.add_argument("--limit", type=float, metavar="USD",
                      help="what this corpus may cost in US$ over all its builds; kept until changed "
                           "(default: spending_limit_usd in agents/models.yaml)")
    how = p_cb.add_mutually_exclusive_group()
    how.add_argument("--resume", action="store_true", help="continue an interrupted build")
    how.add_argument("--top-up", nargs="+", metavar="GENE",
                     help="add these genes to the built corpus as a new version")
    p_cb.set_defaults(func=_cmd_corpus_build)
    p_cbr = p_corpus_sub.add_parser("brief", help="export the brief for your own LLM client")
    p_cbr.add_argument("--study", help="study id")
    p_cbr.add_argument("--genes", nargs="+", metavar="GENE", help="only these genes (default: D2)")
    p_cbr.add_argument("--out", help="folder to write (default: the study's corpus cache)")
    p_cbr.set_defaults(func=_cmd_corpus_brief)
    p_ci = p_corpus_sub.add_parser("import", help="import a corpus file built in your own LLM "
                                   "client (format: panoscope/corpus/format.schema.json)")
    p_ci.add_argument("--study", help="study id")
    p_ci.add_argument("file", help="the JSONL file the client wrote")
    p_ci.add_argument("--replace", action="store_true",
                      help="take the place of papers Panoscope collected itself; a copy of those is kept")
    p_ci.set_defaults(func=_cmd_corpus_import)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None:            # from a terminal; a caller that passes its own arguments has its own settings
        _settings()
    args = build_parser().parse_args(argv)
    try:                        # in a context of its own, so that the study's folder is this command's only
        return int(contextvars.copy_context().run(args.func, args) or 0)
    except KeyboardInterrupt:                               # Ctrl-C, which is how the app is closed
        print("\n[panoscope] stopped", file=sys.stderr)
        return 130                                          # what a shell expects of a command that was stopped
    except EOFError:                                        # load and results sign keep nothing before their last answer
        raise SystemExit("\n[panoscope] nothing was done: this asks a person some questions. Run it in a terminal of your own, or use "
                         "the app")
    except FileNotFoundError as exc:                        # a study, or something it has to hold: a sentence, not a traceback
        raise SystemExit(str(exc))
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] == "panoscope":
            raise
        raise SystemExit(f"[panoscope] this needs {exc.name}, which is not installed. Install Panoscope with its extras: "
                         "app, agent, export and spatial")
    except RuntimeError as exc:
        if type(exc).__module__ != "panoscope.agents.models":
            raise
        raise SystemExit(f"[panoscope] stopped: {exc}")      # the spending limit, or no model that can be used


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
