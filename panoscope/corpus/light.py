"""The light depth: the panel genes the full depth leaves out, read from titles and abstracts.

One request asks about one paper and several genes. Code checks each answer against the abstract
and the one gene it names, exactly as at full depth. There is no second pass: a gene the answer
leaves out is a failed read, never an empty one. Ten papers a request were refused by the model's
own safety filter in 33 of 63 requests (2027-01-02), and the same papers one at a time were not.

Requests go out many at a time and each answer is saved as it comes. A Message Batch would be half
the price, and could take a day.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import replace
from functools import partial
from typing import Any, Callable, Final, Iterable

from panoscope.corpus.channels import Stopped, _Run, matcher, together
from panoscope.corpus.read import (
    CLAIM, QUOTE, READERS, RULES, SAID, TEXT, Receipt, _find, each, frame, obj, paid,
    request, same_dataset, unpack, verified, verified_setting,
)
from panoscope.corpus.retrieve import _by_gene, _unread, gene_key
from panoscope.corpus.store import (
    LIGHT, LIGHT_PAPERS, Corpus, Disposition, QueryRun, QueryStatus, Setting, SourceRecord, Statement,
)
from panoscope.corpus.window import StudyContext, Term

log = logging.getLogger(__name__)

PAIRS: Final = 40           # genes in one request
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
Group = list[list]           # [[paper uri, [gene, ...]], ...]: one request


# --------------------------------------------------------------------------- #
# What to ask
# --------------------------------------------------------------------------- #
def plan(corpus: Corpus, genes: Iterable[str]) -> list[Group]:
    """The papers still to read and the genes to read each for, one paper to a request."""
    ledger = {d.id: d.disposition for d in corpus.ledger}
    genes = tuple(genes)
    rows = _by_gene(corpus, genes)
    ask: dict[str, list[str]] = {}
    for g in genes:
        for uri in _unread(rows[gene_key(g)], ledger, LIGHT, LIGHT_PAPERS):
            ask.setdefault(uri, []).append(g)
    return [[[uri, gs[i:i + PAIRS]]] for uri, gs in ask.items() for i in range(0, len(gs), PAIRS)]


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
# The answers, checked by code
# --------------------------------------------------------------------------- #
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


def _read_group(run: _Run, ctx: StudyContext, group: Group, aliases: Aliases, *, client: Any, receipt: Receipt,
                tissue_terms: tuple[str, ...]) -> None:
    """One request, its answer checked against the papers held, and all of it saved in one go."""
    recs = {r.uri: r for r in run.corpus.records}
    req, papers = request(receipt.model, SYSTEM, question(ctx, recs, group, aliases), SCHEMA, "medium"), {}
    try:
        papers = {p["paper"]: p for p in json.loads(
            paid(run, receipt, req, lambda: unpack(client.messages.create(**req))))["papers"]}
    except Stopped:
        raise
    except Exception as exc:  # noqa: BLE001 - a failed read is a gap, never an empty read
        log.warning("light request failed: %s", exc)
    corpus = run.corpus
    release, known = corpus.find(f"pmid:{ctx.release_pmid}"), {}
    for s in corpus.settings:
        known.setdefault(s.uri, []).append(s)
    settings, new, rows = [], [], []
    for n, (uri, genes) in enumerate(group, 1):
        args = known.get(uri, []), release, aliases, receipt, tissue_terms
        try:
            got = _paper(ctx, recs[uri], genes, papers.get(n) or {}, *args)
        except (AttributeError, KeyError, TypeError) as exc:    # an answer of another shape
            log.warning("light answer for %s unreadable: %s", uri, exc)
            got = _paper(ctx, recs[uri], genes, {}, *args)
        settings += got[0]
        new += got[1]
        rows += got[2]
    read = {(q.ids[0], q.gene) for q in rows if q.status is not QueryStatus.FAILED}
    statements = (*(s for s in corpus.statements        # a paper read again replaces what it said before
                    if s.depth != "light" or (s.uri, s.gene) not in read), *new)
    run.log_all(rows, statements=statements, settings=(*corpus.settings, *settings),
                ledger=_closed(ctx, corpus, {uri for uri, _ in read}, statements))


def read_light(run: _Run, ctx: StudyContext, aliases: Aliases, *, client: Any, receipt: Receipt,
               tissue_terms: tuple[str, ...], tell: Callable[[int, int], None] = lambda i, n: None) -> None:
    """Read what the light searches of these genes found, many requests at a time, as far as the
    limit and the time allow (``Stopped`` then). A failed read is not asked again in the same run."""
    together(run, [partial(_read_group, run, ctx, g, aliases, client=client, receipt=receipt, tissue_terms=tissue_terms)
                   for g in plan(run.corpus, aliases)], READERS, tell)
