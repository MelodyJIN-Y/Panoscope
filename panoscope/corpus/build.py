"""The corpus build: vocabulary, retrieval and reading for every panel gene, then a version.

Two depths (docs/harness-design.md §13). FULL: the genes the results point to and the
candidate cell types' canonical markers (``scope``). LIGHT: the rest of the panel, from
titles and abstracts, in batches. Built once per study after the reference view; resumable,
because every stage skips what the store already holds and retries only FAILED rows. A
top-up runs the full stages for named genes and writes a NEW version. Every version is kept.
Never part of the factual layer.

A corpus has one spending limit over all its builds. Reaching it stops the build cleanly:
what was read is a version, and the genes nobody got to read as not searched.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Final

from panoscope.corpus import light, vocab
from panoscope.corpus.channels import WIDER, WIDER_PAPERS, _Run, cell_terms, retrieve, retrieve_light, retrieve_wider
from panoscope.corpus.read import (
    MAX_TOKENS, LimitReached, Reader, Receipt, Stopped, model_client, model_reader, read,
)
from panoscope.corpus.cards import RUNG_LABELS
from panoscope.corpus.retrieve import coverage, key_state
from panoscope.corpus.store import (
    LIGHT, LIGHT_PAPERS, Corpus, CorpusDamaged, CorpusUnavailable, CorpusVersion, QueryStatus, archive,
    checked, corpus_path, evidence_hash, held, load, log_hash, only_writer, other_tissue, put, read_version, save,
    unfinished,
)
from panoscope.corpus.window import CellTypeEntry, Rung, StudyContext, gene_name, typed_genes
from panoscope.corpus.window import context_for as _context
from panoscope.reference.gene_names import symbol_for
from panoscope.reference.sources import SourceUnavailable

STALE_DAYS: Final = 180     # ponytail: one policy for every study; per-tissue when asked
TOP_N: Final = 10           # each cluster's top method markers (D2)
ENOUGH: Final = 2           # papers that say something about a gene in a cell type, before the search goes wider
NOT_BUILT: Final = "no papers collected yet, so they cannot settle anything"
DEPTHS: Final = ("both", "full", "light")
#: US$ for one gene, low and high. Our own arithmetic for 12 and for 25 papers a gene; no real build has checked it yet
#: (docs/harness-design.md §13). Replace it with what the first one cost.
ESTIMATE: Final = {"full": (0.69, 1.43), "light": (0.035, 0.05)}

Progress = Callable[[int, int, str], None]


def scope(study: Any, cell_types: tuple[str, ...]) -> tuple[str, ...]:
    """D2: the frame types' reference canonical markers, then each cluster's top method markers."""
    import pandas as pd

    from panoscope import methods
    from panoscope.reference import view as ref_view
    from panoscope.workflows.marker import WORKFLOW_ID

    view = ref_view.for_study(study)
    genes = [g for t in cell_types for g in view.canonical(t)]
    path = study.inputs / "markers_top.csv"   # ponytail: single-sample table only
    if path.is_file():
        method = methods.for_workflow(WORKFLOW_ID)[0]
        t = pd.read_csv(path)
        unit = method.detect_unit(t).unit_column
        t = t[t[unit].astype(str).isin(study.units)]
        top = t.sort_values(method.statistic_name, ascending=False).groupby(unit).head(TOP_N)
        genes += top["gene"].astype(str).tolist()
    return tuple(dict.fromkeys(genes))


def panel(study: Any) -> tuple[str, ...]:
    """Every gene the study measured, read off its files."""
    from panoscope import platforms

    frames = platforms.for_study(study).frames(study)
    return tuple(sorted(next((f.members for f in frames if f.name.startswith("panel:")), ())))


def as_written_here(study: Any, typed: tuple[str, ...], own: tuple[str, ...]) -> tuple[str, ...]:
    """Genes somebody typed, each under the name the rest of the app looks it up by: HER2 is ERBB2. A name nobody
    knows stays as typed, because it may be another species' gene."""
    here, out = {g.upper(): g for g in (panel(study) if typed else ())}, []
    for g in typed_genes(typed, own):
        official = symbol_for(g)
        out.append(here.get(g.upper()) or here.get(official.upper()) or official or g)
    return tuple(dict.fromkeys(out))


def context_for(study: Any) -> StudyContext:
    """The study's context plus the disease block's MeSH entry terms (§3), so a span saying
    "breast carcinoma" matches a "breast cancer" study; a failed lookup keeps the literal terms."""
    ctx = _context(study)
    mesh: list[str] = []
    for t in ctx.searched_disease:
        try:
            mesh += vocab.mesh_terms(t, heading=True)
        except SourceUnavailable:
            pass        # ponytail: fewer disease matches (wider rung), never more; not logged
    return replace(ctx, disease_mesh=tuple(dict.fromkeys(mesh)))


def tissue_terms(study: Any, ctx: StudyContext) -> tuple[str, ...]:
    """The words that place a statement in this tissue (§3): the UBERON label and the stated
    prose. Code matches with them; a search carries only ``ctx.searched_tissue``."""
    return tuple(dict.fromkeys(t for t in (study.manifest.get("tissue_label"), ctx.tissue) if t))


def brief_hash(study: Any) -> str:
    """What a brief for this study asks: conditions, frame and D2 genes. An import checks it."""
    ctx = context_for(study)
    labels = tuple(e.label for e in ctx.cell_types)
    asked = [study.id, ctx.tissue, ctx.disease_state, ctx.platform, labels, scope(study, labels)]
    return hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:16]


def version_for(study: Any, ctx: StudyContext, corpus: Corpus, generator: str, cost: str,
                day: date, file: Path | None = None) -> CorpusVersion:
    """The version a build or an import writes: conditions, releases, log and evidence hashes. ``file``: where these rows
    already stand, so that the digest is of what is written there."""
    from panoscope.reference import view as ref_view

    bg = study.manifest.get("background") or {}
    return CorpusVersion(
        study=study.id,
        conditions=(("tissue", ctx.tissue), ("tissue_id", ctx.tissue_id),
                    ("platform", ctx.platform), ("modality_class", ctx.modality_class),
                    ("disease_state", ctx.disease_state), *ctx.disease_qualifiers),
        reference=ref_view.for_study(study).releases,
        generator=generator,
        query_log_hash=log_hash(corpus.queries),
        background_hash=hashlib.sha256(json.dumps(bg, sort_keys=True).encode()).hexdigest()[:16],
        evidence_hash=evidence_hash(file or corpus),
        cost=cost, built_at=day.isoformat(),
        stale_after=(day + timedelta(days=STALE_DAYS)).isoformat())


def _account(receipt: Receipt, path: Path, limit_usd: float | None, stamp: str) -> None:
    """Open this corpus's spending record, which every build of it adds to."""
    from panoscope.agents.models import Ledger          # a slow import only a build needs

    if not receipt.price(1, 1):
        raise CorpusUnavailable(f"corpus build refused: agents/models.yaml has no price for "
                                f"{receipt.model}, so a spending limit cannot be kept")
    receipt.ledger = Ledger(path.parent / "spend.jsonl")
    try:
        if limit_usd is not None:
            receipt.ledger.set_limit(limit_usd, stamp)
        _ = receipt.ledger.spent            # a record that cannot be read ends it here, not at every paper
    except ValueError as exc:
        raise CorpusUnavailable(f"corpus build refused: {exc}") from exc


def _open(path: Path, stamp: str, cap: int = 0) -> _Run:
    """The store at ``path``, or an empty one, ready to be added to. A damaged one is neither."""
    if not path.is_file():
        return _Run(Corpus(), path, cap, stamp)
    now = load(path)
    return _Run(now, path, cap, stamp, now)


def _types(ctx: StudyContext) -> tuple[str, ...]:
    return tuple(e.label for e in ctx.searched_cells)


def _save_version(study: Any, ctx: StudyContext, path: Path, generator: str, cost: str, today: date,
                  asked: tuple[str, ...] = ()) -> Corpus:
    """Write the store's new version with how many of its genes got how far, and keep a copy."""
    now = load(path)
    every = dict.fromkeys((*asked, *(q.gene for q in now.queries if q.gene)))
    n = Counter(coverage(now, every, _types(ctx)).values())
    run = _Run(now, path, 0, today.isoformat(), now)
    run.commit(built=today.isoformat(), moved=False, version=replace(
        version_for(study, ctx, now, generator, cost, today, path),
        genes=(("full", n["full"]), ("light", n["light"]), ("not searched", n[""]))))
    archive(path)
    return run.corpus


def _spent(path: Path) -> str:
    from panoscope.agents.models import Ledger

    try:
        return f"US${Ledger(path.parent / 'spend.jsonl').spent:.2f}"
    except ValueError:                      # its record is damaged
        return "an amount that cannot be read"


def read_here(study: Any) -> str:
    """What the store holds that Panoscope read itself, with what the study's papers have cost, or "": for whoever is about to
    replace it."""
    path = corpus_path(study.id)
    if not path.is_file():
        return ""
    now = checked(path)
    if not any(q.channel in ("read", LIGHT + "read") for q in now.queries):
        return ""
    n, m = len(now.records), len(now.statements)
    return (f"{n:,} paper{'s' * (n != 1)} and {m:,} checked statement{'s' * (m != 1)} that Panoscope collected "
            f"({_spent(path)} spent on this study's papers)")


def keep(study: Any, path: Path, today: date) -> None:
    """Keep what the store holds before something replaces it. What a stopped build left gets a version of its own, and a
    damaged file is put aside."""
    try:
        if path.is_file() and unfinished(path):
            _save_version(study, _context(study), path, "a collection that was stopped", f"{_spent(path)} so far", today)
        elif path.is_file():
            checked(path)
    except CorpusDamaged:
        path.replace(path.with_name(f"damaged-{path.stat().st_mtime_ns}.sqlite"))
    archive(path)


def use_again(study: Any, name: str, today: date) -> None:
    """Make a kept version the one in use. What was in use is kept too, so this can be undone."""
    path = corpus_path(study.id)
    with only_writer(path):
        light.not_waiting(path, "going back")
        checked(kept := path.parent / "versions" / f"{name}.sqlite")     # a damaged copy is no use
        keep(study, path, today)
        put(kept, path)


def build(study: Any, *, today: date, receipt: Receipt, reader: Reader | None = None,
          genes: tuple[str, ...] = (), resume: bool = False,
          progress: Progress = lambda i, n, line: None, depth: str = "both",
          limit_usd: float | None = None, client: Any = None) -> Corpus:
    """Build the study's corpus (``resume`` continues one), or top up ``genes`` as a new version.

    ``depth`` is one of ``DEPTHS``; a top-up is always full. ``limit_usd`` sets what this corpus
    may cost over all its builds. Refuses with no model key before any network call, and while
    another build of this corpus runs; a fresh build starts from empty, and the version it
    replaces is kept. ``reader`` and ``client`` stand in for the model in tests.
    """
    if depth not in DEPTHS:
        raise ValueError(f"depth is one of {DEPTHS}, not {depth!r}")
    if reader is None:
        client = client or model_client()
        reader = model_reader(receipt, client)
    p, stamp = corpus_path(study.id), today.isoformat()
    with only_writer(p):
        if genes and not p.is_file():
            raise CorpusUnavailable(f"top-up refused: no corpus built for {study.id}; build it "
                                    "first")
        _account(receipt, p, limit_usd, stamp)
        _guarded(study, _context(study), genes)
        ctx = context_for(study)
        if not ctx.searched_tissue:
            raise CorpusUnavailable("corpus build refused: no tissue name to search with (pick "
                                    "the tissue's UBERON term at intake)")
        archive(p)
        moved_on = other_tissue(read_version(p), study) if p.is_file() else ""
        if moved_on and genes:
            raise CorpusUnavailable(f"top-up refused: {moved_on}. Collect them again first")
        if moved_on or not (genes or resume):
            _start_over(p, receipt, given_up=bool(moved_on))
        ask = {"client": client, "receipt": receipt, "tissue_terms": tissue_terms(study, ctx),
               "path": p, "retrieved": stamp}
        if light.state_path(p).is_file() and not genes:     # it may leave less to read
            progress(0, 0, "collecting the light batch sent earlier")
            light.collect(ctx, **ask)
        full, rest, every = _to_read(study, ctx, _open(p, stamp).corpus, genes, depth)
        n, stopped = len(full) + len(rest), ""
        try:
            for i, gene in enumerate(full):
                _read_full(study, ctx, gene, today, reader, ask,
                           lambda line, i=i: progress(i, n, line))
            if full and rest:       # usable while the light batches are out, for up to a day
                _save_version(study, ctx, p, receipt.generator, receipt.text, today, every)
            if rest:
                _read_light(ctx, rest, ask, lambda line: progress(len(full), n, line))
        except LimitReached as exc:
            stopped = f"; stopped at the spending limit: {exc}. Raise the limit and resume"
        except Stopped as exc:
            stopped = f"; stopped: {exc}. Put that right and resume"
        corpus = _save_version(study, ctx, p, receipt.generator, receipt.text, today, every)
        left = len(corpus.unclosed)
        failed = sum(q.channel in ("read", LIGHT + "read") and q.status is QueryStatus.FAILED for q in corpus.queries)
        progress(n, n, f"version {corpus.version.content_hash}"
                 + (f"; {left} id(s) hold no disposition" if left else "")
                 + (f"; {failed} reading(s) failed, and are tried again when you resume" if failed else "") + stopped)
        return corpus


def _guarded(study: Any, ctx: StudyContext, typed: tuple[str, ...]) -> None:
    """The agents' guard reads each word of the study's that a search or the reading model is given, before any of them
    goes. The papers are not searched: they are published, and hold coordinates and file paths of their own."""
    from panoscope.agents.guard import Guard

    guard, (full, rest, _) = Guard.for_study(study), _to_read(study, ctx, Corpus(), typed, "both")
    words = [("tissue", t, bool(ctx.tissue_label)) for t in ctx.searched_tissue]
    words += [("disease", t, False) for t in ctx.searched_disease]
    words += [("cell type", t, e.listed) for e in ctx.searched_cells for t in cell_terms(e)]
    words += [("gene", g, bool(symbol_for(g))) for g in (*full, *rest)]
    for what, word, public in words:         # a public name may go, though a sample is called "Fibroblasts", or a donor Sell
        if kind := guard.finds(word, names=not public):
            raise CorpusUnavailable(f"corpus build refused: the {what} name {word!r} holds {kind}, which never leaves this "
                                    "computer. Change that name first")


def _start_over(path: Path, receipt: Receipt, given_up: bool = False) -> None:
    """Empty the store for a fresh build, which reads everything again (§8.3); the last finished
    version stays in use until this one is. Refused while a paid batch waits, while the store holds
    what a stopped build paid for (unless ``given_up``), and when the limit has no room for one
    request: an empty corpus would replace one that is paid for."""
    light.not_waiting(path, "corpus build")
    if not path.is_file():
        return
    if unfinished(path) and not given_up:
        raise CorpusUnavailable(f"corpus build refused: an earlier collection stopped before its end, and {_spent(path)} has "
                                f"been spent on this study's papers. Add --resume to go on with it, or move {path} away to start over")
    try:
        receipt.afford(receipt.price(0, MAX_TOKENS))
    except LimitReached as exc:
        raise CorpusUnavailable(f"corpus build refused: {exc}. Raise the limit") from exc
    save(Corpus(version=read_version(path), moved=True), path)


def _to_read(study: Any, ctx: StudyContext, corpus: Corpus, typed: tuple[str, ...], depth: str
             ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(genes still to read in full, genes still to read light, every gene of the study). A
    top-up reads its ``typed`` genes in full, and nothing else."""
    in_full = scope(study, tuple(e.label for e in ctx.cell_types))
    every = tuple(dict.fromkeys((*in_full, *panel(study))))
    if typed:
        return as_written_here(study, typed, ctx.own_names), (), every
    done = coverage(corpus if not other_tissue(corpus.version, study) else Corpus(), every, _types(ctx))
    names = [g for g in every if gene_name(g, ctx.own_names)]
    return (tuple(g for g in names if depth != "light" and g in in_full and done[g] != "full"),
            tuple(g for g in names if depth != "full" and g not in in_full and not done[g]),
            every)


def left(study: Any, depth: str, typed: tuple[str, ...] = (), *, again: bool = False) -> tuple[int, int]:
    """How many genes a build at this depth still has to read: in full, and from titles and abstracts. ``typed`` are
    those of a top-up. ``again``: the build starts over, so what was read before counts too."""
    now = Corpus() if again else _open(corpus_path(study.id), "").corpus
    full, rest, _ = _to_read(study, _context(study), now, typed, depth)
    return len(full), len(rest)


def estimate(full: int, light: int) -> tuple[float, float]:
    """What reading that many genes may cost in US$, low and high."""
    return tuple(full * f + light * li for f, li in zip(ESTIMATE["full"], ESTIMATE["light"]))


def expected(full: int, light: int) -> str:
    """The same as a sentence, for whoever pays, before anything is spent."""
    if not (n := full + light):
        return "Every one of these genes has been read."
    low, high = estimate(full, light)
    return (f"We expect about US${low:,.2f} to {high:,.2f} for the {'genes' if n > 1 else 'gene'} left to read ({n:,}). This is "
            "our own arithmetic, not yet checked on a real build, and a gene with very many papers can cost far more.")


def _read_full(study: Any, ctx: StudyContext, gene: str, today: date, reader: Reader,
               ask: dict[str, Any], say: Callable[[str], None]) -> None:
    """One gene at full depth: vocabulary, every channel, then two questions a paper."""
    tissue, path = ctx.searched_tissue, ask["path"]
    bg = study.manifest.get("background") or {}
    papers = tuple(v[5:] for c in bg.get("papers_of_interest", ())   # ponytail: DOIs unread
                   if (v := str(c.get("value", ""))).startswith("pmid:") and v[5:].isdigit())
    say(f"{gene}: vocabulary")
    terms, runs = vocab.vocabulary(gene, tissue)
    _open(path, today.isoformat()).log_all(runs)    # replaces this gene's earlier vocab rows
    say(f"{gene}: retrieval")
    retrieve(ctx, gene, terms, today=today, tissue_terms=tissue, path=path,
             papers_of_interest=papers)
    say(f"{gene}: reading")
    ask = {k: v for k, v in ask.items() if k != "client"}
    read(ctx, gene, terms, reader=reader, **ask)
    for entry in known_in(study, ctx, gene):
        for step in WIDER:
            run = _open(path, today.isoformat(), WIDER_PAPERS)
            if not _go_wider(run.corpus, gene, entry.label, step):
                break
            if step == "W2" and not ctx.searched_disease:       # no disease was named, so the first search left none out
                continue
            say(f"{gene}: wider, {RUNG_LABELS[step][3:]}, for {entry.label}")
            retrieve_wider(run, ctx, gene, terms, entry, step, tissue)
            read(ctx, gene, terms, reader=reader, **ask)


def known_in(study: Any, ctx: StudyContext, gene: str) -> tuple[CellTypeEntry, ...]:
    """The cell types whose reference list names this gene: the only ones that are searched wider. What a paper on
    another tissue says of any other type would answer a question that nobody asked, and costs as much."""
    from panoscope.reference import view as ref_view

    view = ref_view.for_study(study)
    return tuple(e for e in ctx.searched_cells if gene in view.canonical(e.label))


def _go_wider(corpus: Corpus, gene: str, cell_type: str, step: str) -> bool:
    """Whether fewer than ``ENOUGH`` papers nearer than ``step`` say something about the gene in this type. Never while a
    nearer search failed or its reading was cut short: how many there are is not known then."""
    rows = [q for q in corpus.queries if q.gene == gene and q.cell_type in ("", cell_type)]
    if any(q.status is QueryStatus.FAILED or (q.channel == "read" and q.status is QueryStatus.TRUNCATED) for q in rows):
        return False
    return len({s.uri for s in key_state(corpus, gene, cell_type).statements
                if s.rung and Rung(s.rung).width < Rung(step).width and "SAME_DATASET" not in s.flags}) < ENOUGH


def _read_light(ctx: StudyContext, genes: tuple[str, ...], ask: dict[str, Any],
                say: Callable[[str], None]) -> None:
    """The rest of the panel: every search first (they are free), then the batches."""
    aliases = {}
    run = _open(ask["path"], ask["retrieved"], LIGHT_PAPERS)
    for j, gene in enumerate(genes, 1):
        say(f"light search {j} of {len(genes)}: {gene}")
        aliases[gene], runs = vocab.vocabulary(gene)
        run.log_all(runs)
        retrieve_light(run, ctx, gene, aliases[gene])
    light.read_light(ctx, genes, aliases, say=say, **ask)


def staleness(v: CorpusVersion, today: date) -> str:
    """The version's age against its policy date, as the header says it."""
    if not v.stale_after:
        return "staleness unknown"
    return (f"STALE since {v.stale_after}" if today.isoformat() >= v.stale_after
            else f"current until {v.stale_after}")


def header(study: Any, today: date | None = None) -> str:
    """The line on a study's papers, for its page and doctor: the version that is read, its age, and what is wrong with it."""
    try:
        path = corpus_path(study if isinstance(study, str) else study.id)
        v = held(study).version
    except CorpusDamaged as exc:
        return f"{exc}, and no other copy is kept, so papers cannot settle anything until it is put right or moved away"
    except CorpusUnavailable as exc:
        return f"{exc}. Collect them again: until then they cannot settle anything" if "now says" in str(exc) else NOT_BUILT
    except Exception:  # noqa: BLE001 - a cache inside the repo
        return NOT_BUILT
    try:
        beside = "a later collection has not finished, so it is not in use yet: continue it" if unfinished(path) else ""
    except CorpusDamaged:
        beside = "the file that was in use is damaged, so this is the newest copy that is not"
    if v is None:
        return "collecting the papers was interrupted; continue it, until then they cannot settle anything"
    n = dict(v.genes)
    genes = (f"genes read in full: {n['full']}, from titles and abstracts: {n['light']}, "
             f"not searched or not finished: {n['not searched']}, " if n else "")
    return (f"papers {v.content_hash} collected {v.built_at}, {genes}"
            f"{staleness(v, today or date.today())}" + (f"; {beside}" if beside else ""))


def refresh_notes(study: Any) -> None:
    """Rewrite the study's cell-type and gene notes from the corpus cards (no model call)."""
    from panoscope.agent import config as cfg
    from panoscope.pipeline.stages import notes

    import contextlib
    import io

    if not (study.inputs / "markers_top.csv").is_file():
        return                                    # no marker workflow, no marker notes
    # Quiet: one progress line per note (~230 on the demo) buried the import receipt.
    with cfg.use_study(study), contextlib.redirect_stdout(io.StringIO()):
        notes.run_celltype_notes(study.id, study.dir.parent)
        notes.run_gene_notes(study.id, study.dir.parent)
