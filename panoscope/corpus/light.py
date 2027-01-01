"""The light depth: the panel genes the full depth leaves out, read from titles and abstracts.

One request asks about several papers and several genes. That is safe because code checks each
answer against the one abstract and the one gene it names, exactly as at full depth. There is
no second pass: a paper or gene the answer leaves out is a failed read, never an empty one.

Requests go out as a Message Batch, at half price. What is sent is on disk before it is sent,
and its highest price counts as spent until the real one is known, so a restart collects the
batch and never pays for it twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import Counter
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any, Callable, Final, Iterable

from panoscope.corpus.channels import _Run, matcher
from panoscope.corpus.read import (
    CLAIM, QUOTE, RULES, SAID, TEXT, LimitReached, Receipt, Unusable, _find, each, frame, obj,
    request, same_dataset, unpack, verified, verified_setting,
)
from panoscope.corpus.retrieve import _by_gene, _unread
from panoscope.corpus.store import (
    LIGHT, LIGHT_PAPERS, Corpus, CorpusUnavailable, Disposition, QueryRun, QueryStatus, Setting,
    SourceRecord, Statement, load,
)
from panoscope.corpus.window import StudyContext, Term

log = logging.getLogger(__name__)

BATCH_PRICE: Final = 0.5    # a batch's share of the list price (Anthropic Message Batches API)
PAPERS: Final = 10          # papers in one request
PAIRS: Final = 40           # (paper, gene) questions in one request
WAIT: Final = 60            # seconds between looks; most batches end within an hour, all in 24
FIELDS: Final = ("species", "specimen", "tissue", "disease", "assay", "system", "data_source")

SYSTEM: Final = "You read several papers' titles and abstracts for Panoscope. " + RULES + (
    "\nAnswer for EVERY paper, by its number, from that paper's own text alone. "
    "setting: for each field a verbatim quote of at most 300 characters that states it, or "
    "null. specimen is tissue or biofluid; system is primary tissue, xenograft, organoid or "
    "cell line; data_source says whether the authors collected the samples or reanalysed "
    "public data. genes: one entry for EVERY gene listed under the paper, with each statement "
    "that text makes about where the gene is, and is not, expressed, and an empty list when it "
    "makes none. Each statement: span (one verbatim stretch of the title or of the abstract, "
    "at most 300 characters, naming the gene and the cell type), ") + CLAIM
SCHEMA: Final = obj(papers=each(obj(
    paper={"type": "integer"}, setting=obj(**dict.fromkeys(FIELDS, QUOTE)),
    genes=each(obj(gene=TEXT, statements=each(obj(**SAID)))))))

Aliases = dict[str, tuple[Term, ...]]
Group = list[list]           # [[paper uri, [gene, ...]], ...]: one request, as the state holds it
Say = Callable[[str], None]


# --------------------------------------------------------------------------- #
# What to ask
# --------------------------------------------------------------------------- #
def plan(corpus: Corpus, genes: Iterable[str], tried: set[tuple[str, str]]) -> list[Group]:
    """The papers still to read and the genes to read each for, grouped into requests. A paper
    whose read failed goes alone: it may be what got the whole request refused or cut off."""
    ledger = {d.id: d.disposition for d in corpus.ledger}
    failed = {i for q in corpus.queries if q.channel == LIGHT + "read"
              and q.status is QueryStatus.FAILED for i in q.ids}
    genes = tuple(genes)
    rows = _by_gene(corpus, genes)
    ask: dict[str, list[str]] = {}
    for g in genes:
        for uri in _unread(rows[g.casefold()], ledger, LIGHT, LIGHT_PAPERS):
            if (uri, g) not in tried:
                ask.setdefault(uri, []).append(g)
    groups: list[Group] = []
    size = 0
    for uri, gs in sorted(ask.items(), key=lambda kv: kv[0] in failed):     # those come last
        for i in range(0, len(gs), PAIRS):
            part = gs[i:i + PAIRS]
            if (not groups or uri in failed or len(groups[-1]) == PAPERS
                    or size + len(part) > PAIRS):
                groups.append([])
                size = 0
            groups[-1].append([uri, part])
            size += len(part)
    return groups


def question(ctx: StudyContext, recs: dict[str, SourceRecord], group: Group, aliases: Aliases
             ) -> str:
    """One request's text. Papers go by number, so no identifier is shown or can be copied."""
    genes = dict.fromkeys(g for _, gs in group for g in gs)
    return "\n\n".join([
        frame(ctx),
        "GENES\n" + "\n".join(f"{g}: {', '.join(t.text for t in aliases[g])}" for g in genes),
        *(f"PAPER {n} (genes: {', '.join(gs)})\n{recs[uri].title}\n{recs[uri].abstract}"
          for n, (uri, gs) in enumerate(group, 1))])


# --------------------------------------------------------------------------- #
# The batch that is out
# --------------------------------------------------------------------------- #
def state_path(corpus: Path) -> Path:
    """Where the batch that is out is remembered: beside the corpus. No file, no batch."""
    return corpus.parent / "light_batch.json"


def not_waiting(corpus: Path, what: str) -> None:
    """Refuse ``what`` while a batch is out: it would replace the papers the batch asks about,
    and the answers are already paid for."""
    if (held := state_path(corpus)).is_file():
        raise CorpusUnavailable(f"{what} refused: a light batch that is paid for is waiting to be "
                                f"collected; resume the build, or delete {held} to give it up")


def _keep(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, path)


def _affordable(receipt: Receipt, reqs: Iterable[dict]) -> tuple[list[dict], float]:
    """The first requests the limit leaves room for, and the most they can cost together."""
    # ponytail: the API's cap on one batch (100,000 requests, 256 MB) is not checked. Only a
    # limit near US$1,000 could reach it; cut the batch here if one ever does.
    out: list[dict] = []
    usd = 0.0
    for req in reqs:
        most = receipt.most(req, BATCH_PRICE)
        try:
            receipt.afford(usd + most)
        except LimitReached:
            if not out:
                raise
            break
        out.append(req)
        usd += most
    return out, usd


def send(ctx: StudyContext, groups: list[Group], aliases: Aliases, *, client: Any,
         receipt: Receipt, path: Path, say: Say) -> None:
    """Send as many of ``groups`` as the limit allows as one batch; ``LimitReached`` if none."""
    recs = {r.uri: r for r in load(path).records}
    reqs, usd = _affordable(receipt, (request(
        receipt.model, SYSTEM, question(ctx, recs, g, aliases), SCHEMA, "medium")
        for g in groups))
    groups = groups[:len(reqs)]
    key = hashlib.sha256(json.dumps(reqs).encode()).hexdigest()[:16]
    held = state_path(path)
    try:
        newest = next(iter(client.messages.batches.list(limit=1)), None)
        state = {"key": key, "id": "", "after": newest.id if newest else "", "usd": usd,
                 "model": receipt.model, "groups": groups,
                 "aliases": {g: [astuple(t) for t in aliases[g]]
                             for group in groups for _, gs in group for g in gs}}
        receipt.pay(usd)            # before the request, so a crash can only overstate it
        _keep(held, state)
        # One try only: a silent second one would make, and bill, a second batch.
        batch = client.with_options(max_retries=0).messages.batches.create(requests=[
            {"custom_id": f"{key}-{i}", "params": r} for i, r in enumerate(reqs)])
    except Exception as exc:  # noqa: BLE001 - any failure here has the same way out
        raise CorpusUnavailable(
            f"the light batch could not be sent, or its answer was lost ({exc}). Resume the "
            "build: it looks for the batch before it sends another") from exc
    _keep(held, {**state, "id": batch.id})
    say(f"light batch {batch.id}: {len(reqs)} request(s), at most US${usd:.2f}. It can take up "
        "to 24 hours; it is safe to stop and resume")


def _wait(client: Any, batch: str) -> None:
    while client.messages.batches.retrieve(batch).processing_status != "ended":
        time.sleep(WAIT)


def _lost(client: Any, state: dict[str, Any]) -> str:
    """The id of a batch that was made but whose answer never came back; "" if none was made.
    The API takes no key that would stop a double send, so look at every batch made since."""
    for b in client.messages.batches.list(limit=20):                    # newest first
        if b.id == state["after"]:
            break
        n = b.request_counts
        if n.processing + n.succeeded + n.errored + n.canceled + n.expired == len(state["groups"]):
            _wait(client, b.id)                 # only its answers say which requests it held
            if any(r.custom_id.startswith(state["key"])
                   for r in client.messages.batches.results(b.id)):
                return b.id
    return ""


def _results(client: Any, state: dict[str, Any], held: Path) -> dict[str, Any] | None:
    """The answers of the batch that is out, by request, once it ends; None if none was made."""
    try:
        if not state["id"]:
            state["id"] = _lost(client, state)
            if not state["id"]:
                return None
            _keep(held, state)
        _wait(client, state["id"])
        return {r.custom_id: r.result for r in client.messages.batches.results(state["id"])}
    except Exception as exc:  # noqa: BLE001 - it is paid for, so it must stay collectable
        raise CorpusUnavailable(
            f"light batch {state['id'] or '(no id yet)'} could not be read ({exc}). Resume the "
            f"build to collect it; deleting {held} gives it up") from exc


# --------------------------------------------------------------------------- #
# Its answers, checked by code
# --------------------------------------------------------------------------- #
def _answer(result: Any, receipt: Receipt) -> tuple[dict[int, dict], float]:
    """One request's papers by number, and its price; none for any but a finished answer."""
    if result is None or result.type != "succeeded":        # not billed
        log.warning("light request %s", result.type if result else "missing from its batch")
        return {}, 0.0
    try:
        text, i, o = unpack(result.message)
    except Unusable as exc:
        log.warning("light request: %s", exc)
        return {}, receipt.count(*exc.used, BATCH_PRICE)
    usd = receipt.count(i, o, BATCH_PRICE)
    try:
        return {p["paper"]: p for p in json.loads(text)["papers"]}, usd
    except (ValueError, KeyError, TypeError) as exc:
        log.warning("light answer unreadable: %s", exc)
        return {}, usd


def _setting(rec: SourceRecord, said: dict, receipt: Receipt) -> list[Setting]:
    """The setting quotes that are in the title or abstract word for word."""
    shown, out = replace(rec, full_text=""), []
    for f in FIELDS:
        quote = said.get(f)
        if not isinstance(quote, str) or not quote:
            continue
        if (got := verified_setting(shown, f, quote)) is None:
            receipt.rejected += 1
            log.warning("light %s quote for %s not verbatim, dropped: %r", f, rec.uri, quote)
        else:
            out.append(got)
    return out


def _statements(ctx: StudyContext, one: Corpus, rec: SourceRecord, gene: str,
                aliases: tuple[Term, ...], said: list[dict], receipt: Receipt,
                tissue_terms: tuple[str, ...]) -> list[Statement]:
    """The claims about one gene in one paper that pass the checks a full read's must pass."""
    kept, rx = [], matcher(aliases)
    for s in said:
        span = str(s.get("span") or "")
        got = verified(ctx, one, rec, gene, rx, span, str(s.get("cell_type") or ""),
                       str(s.get("relation") or ""), str(s.get("comparator") or ""),
                       "title" if _find(rec.title, span) >= 0 else "abstract", 0, None,
                       tissue_terms, receipt.generator)
        if isinstance(got, str):
            receipt.rejected += 1
            log.warning("light statement rejected for %s/%s: %s", rec.uri, gene, got)
        else:
            kept.append(replace(got, depth="light"))
    return kept


def _paper(ctx: StudyContext, rec: SourceRecord, genes: list[str], told: dict,
           known: list[Setting], release: tuple[SourceRecord, ...], aliases: Aliases,
           receipt: Receipt, tissue_terms: tuple[str, ...]
           ) -> tuple[list[Setting], list[Statement], list[QueryRun]]:
    """What one answer says of one paper: its new settings, its statements, a log row per gene.
    A gene the answer leaves out is a FAILED row; a rejected statement makes a DEGRADED one."""
    new = [] if known else _setting(rec, told.get("setting") or {}, receipt)
    one = Corpus(records=tuple({r.uri: r for r in (rec, *release)}.values()),
                 settings=(*known, *new))
    said = {str(g["gene"]).casefold(): g["statements"] for g in told.get("genes") or []}
    statements, rows = [], []
    for gene in genes:
        claims = said.get(gene.casefold())
        row = QueryRun(f"light read of {rec.uri} for {gene}", LIGHT + "read", gene, total=1,
                       status=QueryStatus.FAILED, ids=(rec.uri,))
        if claims is not None:
            kept = _statements(ctx, one, rec, gene, aliases[gene], claims, receipt, tissue_terms)
            statements += kept
            row = replace(row, total=len(claims), retrieved=len(kept),
                          status=QueryStatus.OK if len(kept) == len(claims) else
                          QueryStatus.DEGRADED)
        rows.append(row)
    return new, statements, rows


def _check(ctx: StudyContext, corpus: Corpus, state: dict[str, Any], results: dict[str, Any],
           receipt: Receipt, tissue_terms: tuple[str, ...]
           ) -> tuple[list[Setting], list[Statement], list[QueryRun], float]:
    """Every answer of a batch checked against the papers held: what to add, and its price."""
    recs, release = {r.uri: r for r in corpus.records}, corpus.find(f"pmid:{ctx.release_pmid}")
    aliases = {g: tuple(Term(*t) for t in ts) for g, ts in state["aliases"].items()}
    known: dict[str, list[Setting]] = {}
    for s in corpus.settings:
        known.setdefault(s.uri, []).append(s)
    full = {(i, q.gene) for q in corpus.queries if q.channel == "read"
            and q.status is not QueryStatus.FAILED for i in q.ids}
    settings, statements, rows, usd = [], [], [], 0.0
    for i, group in enumerate(state["groups"]):
        papers, cost = _answer(results.get(f"{state['key']}-{i}"), receipt)
        usd += cost
        for n, (uri, genes) in enumerate(group, 1):
            left = [g for g in genes if (uri, g) not in full]   # read in full in the meantime
            args = known.setdefault(uri, []), release, aliases, receipt, tissue_terms
            try:
                got = _paper(ctx, recs[uri], left, papers.get(n) or {}, *args)
            except (AttributeError, KeyError, TypeError) as exc:    # an answer of another shape
                log.warning("light answer for %s unreadable: %s", uri, exc)
                got = _paper(ctx, recs[uri], left, {}, *args)
            known[uri] += got[0]
            settings += got[0]
            statements += got[1]
            rows += got[2]
    return settings, statements, rows, usd


def _closed(ctx: StudyContext, corpus: Corpus, read: set[str], statements: Iterable[Statement]
            ) -> tuple[Disposition, ...]:
    """The ledger with every paper just read closed. READ:n:m keeps a full read's m, the
    sentences it could not account for."""
    old, told = {d.id: d.disposition for d in corpus.ledger}, Counter(s.uri for s in statements)
    for rec in (r for r in corpus.records if r.uri in read):
        was = old.get(rec.uri, "")
        left = was.rsplit(":", 1)[1] if was.startswith("READ:") else 0
        old[rec.uri] = ("SAME_DATASET_READ" if same_dataset(ctx, corpus, rec) else
                        f"READ:{told[rec.uri]}:{left}")
    return tuple(Disposition(i, d) for i, d in old.items())


def collect(ctx: StudyContext, *, client: Any, receipt: Receipt, tissue_terms: tuple[str, ...],
            path: Path, retrieved: str) -> set[tuple[str, str]]:
    """Wait for the batch that is out, check its answers and save them in one go. Returns the
    (paper, gene) pairs it asked about; the ones that failed stay open for the next run."""
    held = state_path(path)
    state = json.loads(held.read_text(encoding="utf-8"))
    if state["model"] != receipt.model:
        raise CorpusUnavailable(f"a light batch sent to {state['model']} is waiting: set "
                                "PANOSCOPE_READER_MODEL to that model to collect it")
    if (results := _results(client, state, held)) is None:      # never made, so never billed
        held.unlink()
        receipt.pay(-state["usd"])
        return set()
    run = _Run(load(path), path, 0, retrieved)
    run.disk = corpus = run.corpus
    settings, new, rows, usd = _check(ctx, corpus, state, results, receipt, tissue_terms)
    read = {(q.ids[0], q.gene) for q in rows if q.status is not QueryStatus.FAILED}
    statements = (*(s for s in corpus.statements        # a batch collected twice adds nothing
                    if s.depth != "light" or (s.uri, s.gene) not in read), *new)
    run.log_all(rows, statements=statements, settings=(*corpus.settings, *settings),
                ledger=_closed(ctx, corpus, {uri for uri, _ in read}, statements))
    held.unlink()
    receipt.pay(usd - state["usd"])                     # the real price replaces the highest one
    return {(uri, g) for group in state["groups"] for uri, genes in group for g in genes}


def read_light(ctx: StudyContext, genes: Iterable[str], aliases: Aliases, *, client: Any,
               receipt: Receipt, tissue_terms: tuple[str, ...], path: Path, retrieved: str,
               say: Say) -> None:
    """Read what the light searches of ``genes`` found, one batch after another, as far as the
    limit allows (``LimitReached`` then). A failed read is not asked again in the same run."""
    genes = tuple(genes)
    tried: set[tuple[str, str]] = set()
    while groups := plan(load(path), genes, tried):
        send(ctx, groups, aliases, client=client, receipt=receipt, path=path, say=say)
        tried |= collect(ctx, client=client, receipt=receipt, tissue_terms=tissue_terms,
                         path=path, retrieved=retrieved)
