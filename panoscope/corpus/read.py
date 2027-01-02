"""Model reading (harness v2 §5 phases 3-4): P1 records a paper's setting, P2 its statements.

The model only reads. It never searches, never writes an identifier, never sees the
study's assignment or numbers, and never computes a rung, flag or grade. Code checks
every quote verbatim against the stored text (a mismatch is dropped and logged), then
computes rung, modality, species, stance and flags (``corpus.window``).

An answer that was declined or cut off is a failed read, retried by the next run; it is
never an empty one. Each request is priced before it is sent, against the corpus's limit.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Final

from panoscope.corpus.channels import Stopped, _Run, cell_terms, cooccurrence, matcher, sentences, together, whole
from panoscope.corpus.retrieve import BUDGET, _unread, held_as, left_out
from panoscope.corpus.store import (
    WIDE, Corpus, CorpusUnavailable, Disposition, QueryRun, QueryStatus, Setting,
    SourceRecord, Statement, corpus_path, load,
)
from panoscope.corpus.window import (
    Facets, Species, StudyContext, Term, modality, modality_match, rung, species_state,
)

log = logging.getLogger(__name__)

Reader = Callable[[str, str], tuple[str, int, int]]
"""(system, user) -> (text, input tokens, output tokens); raises on any failure."""

READER_MODEL: Final = os.getenv("PANOSCOPE_READER_MODEL", "claude-sonnet-5-6")
MAX_TOKENS: Final = 16000    # thinking counts toward it, so a small cap cuts answers off
# Spec §5: per gene, counted in P2 passages. ponytail: passages only (no query, fetch or
# time budget), and an interrupted gene restarts its count on resume.
BUDGET_PASSAGES: Final = 400
READERS: Final = 80          # papers read at once
PATIENCE: Final = 75         # seconds to wait for one answer; the slowest of 48 took 16
WAITS: Final = (2, 4, 8, 16, 0)      # seconds before asking a busy provider again; 0: no more
SETTING_FIELDS: Final = ("species", "specimen", "tissue", "disease", "subtype", "treatment",
                         "stage", "assay", "system", "data_source")
RELATIONS: Final = {
    "MARKS": "supports", "ENRICHED_VS": "supports", "SUBSET_MARKER": "qualifies",
    "EXPRESSED_IN": "qualifies", "NOT_EXPRESSED_IN": "argues_against",
    "COLOCALISED": "neutral", "STATE_ASSOCIATED": "neutral", "FUNCTIONAL": "neutral",
}

MAX_SPAN: Final = 300        # skill corpus-building rule 3: a span is at most 300 chars

RULES: Final = (
    "Use only the text given. Never write a PMID, "
    "DOI or any identifier. Never use what you remember. Every quote and span is copied "
    "character for character from the text given: no ellipses, no stitching, no corrections. "
    "Reply with one JSON object and nothing else.")
PREAMBLE: Final = "You read one paper's text for Panoscope. " + RULES
CLAIM: Final = (
    'cell_type (a FRAME label, '
    '"other:<as written>", or "none"), relation, comparator (as written, or null). The cell '
    "type is the cell that EXPRESSES the gene; a nearby cell, a cell in the same region or "
    "one carrying the gene's receptor is not it (use COLOCALISED or omit). Relations: MARKS, "
    "ENRICHED_VS, SUBSET_MARKER, EXPRESSED_IN, NOT_EXPRESSED_IN, COLOCALISED, "
    "STATE_ASSOCIATED, FUNCTIONAL. Extract claims about every frame cell type, not only one; "
    '"also in X" and "not in X" matter as much as "marks X". A sentence that denies anything ("we '
    'found no evidence that", "in A but not in B") gives none of the first four, only what is not there.')
P1: Final = PREAMBLE + (
    "\nRecord the paper's SETTING. For each field give a verbatim quote of at most 300 "
    "characters that states it, or null: " + ", ".join(SETTING_FIELDS) + ". specimen is "
    "tissue or biofluid; system is primary tissue, xenograft, organoid or cell line; "
    "data_source says whether the authors collected the samples or reanalysed public data. "
    'Also "paper_kind": primary_biology | methods_tool | review, and "exclude": '
    '{"reason", "quote"} ONLY when a quote states the work is non-human only or on a '
    "tissue other than the study's only; a missing species word is not a reason. Otherwise exclude is null.")
P2: Final = PREAMBLE + (
    "\nExtract statements about where the GENE is, and is not, expressed, from the PASSAGES. "
    "Each statement: passage id, span (one verbatim stretch of that passage, at most 300 "
    "characters, naming the gene and the cell type), " + CLAIM + " Then account for EVERY listed "
    'sentence id: "accounted": [{"sentence_id", "statements": [indexes] or "no_claim"}]. '
    'Reply {"statements": [...], "accounted": [...]}.')


# --------------------------------------------------------------------------- #
# One request: its shape, its price and its answer
# --------------------------------------------------------------------------- #
class Unusable(RuntimeError):
    """An answer that was declined, cut off or off its schema. Its tokens are billed."""

    def __init__(self, why: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(why)
        self.used = (input_tokens, output_tokens)


class LimitReached(Stopped):
    """The next request could pass the corpus's spending limit, so it is not sent."""


def obj(**fields: Any) -> dict:
    """A JSON object schema the way structured outputs want it: every key named and required."""
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def each(schema: dict) -> dict:
    return {"type": "array", "items": schema}


TEXT: Final = {"type": "string"}
QUOTE: Final = {"type": ["string", "null"]}
SAID: Final = {"span": TEXT, "cell_type": TEXT,
               "relation": {"type": "string", "enum": list(RELATIONS)}, "comparator": QUOTE}
SCHEMAS: Final = {
    P1: obj(**dict.fromkeys(SETTING_FIELDS, QUOTE),
            paper_kind={"type": "string", "enum": ["primary_biology", "methods_tool", "review"]},
            exclude={"anyOf": [obj(reason=TEXT, quote=TEXT), {"type": "null"}]}),
    P2: obj(statements=each(obj(passage=TEXT, **SAID)),
            accounted=each(obj(sentence_id=TEXT, statements={"anyOf": [
                each({"type": "integer"}), {"type": "string", "enum": ["no_claim"]}]}))),
}


def request(model: str, system: str, user: str, schema: dict, effort: str) -> dict:
    """The one request shape. Current Claude models refuse a
    temperature, a prefilled answer and a forced tool, so it has none of them: the schema
    holds the answer to JSON, and effort is stated because its default differs by model."""
    return {"model": model, "max_tokens": MAX_TOKENS, "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": effort,
                              "format": {"type": "json_schema", "schema": schema}}}


def unpack(message: Any) -> tuple[str, int, int]:
    """(text, input tokens, output tokens) of a finished answer; ``Unusable`` for any other:
    a refusal, a cut-off and a broken schema all arrive as ordinary responses."""
    used = message.usage.input_tokens, message.usage.output_tokens
    text = [b.text for b in message.content if b.type == "text"]
    if message.stop_reason != "end_turn" or not text:
        raise Unusable(f"no usable answer (stopped by {message.stop_reason})", *used)
    return text[-1], *used


@dataclass
class Receipt:
    """What a build used: model calls, tokens, US$ at list price, and spans code rejected."""

    model: str = READER_MODEL
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rejected: int = 0
    usd: float = 0.0
    ledger: Any = None          # agents.models.Ledger: this corpus's spending over every build

    @property
    def generator(self) -> str:
        """Who wrote the statements, as each one and the version record it."""
        return f"{self.model} via the Anthropic API (user key)"

    def price(self, input_tokens: int, output_tokens: int) -> float:
        """US$ at the list price in agents/models.yaml."""
        from panoscope.agents.models import cost       # a slow import only a build needs

        return cost(self.model, {"input_tokens": input_tokens, "output_tokens": output_tokens}) or 0.0

    def most(self, req: dict) -> float:
        """The most ``req`` can cost: two characters to a token, and an answer that runs to the
        end of its allowance."""
        return self.price(len(json.dumps(req)) // 2, req["max_tokens"])

    def afford(self, usd: float) -> None:
        """Stop before a request that could take the corpus past its limit."""
        if self.ledger is not None and self.ledger.spent + usd > self.ledger.limit:
            raise LimitReached(f"the next request could cost up to US${usd:.2f}, and "
                               f"US${self.ledger.spent:.2f} of this study's "
                               f"US${self.ledger.limit:.2f} limit for papers is spent")

    def pay(self, usd: float) -> None:
        if self.ledger is not None:
            self.ledger.add(usd, model=self.model)

    def count(self, input_tokens: int, output_tokens: int) -> float:
        """Add up one answer, usable or not, and say what it cost."""
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        usd = self.price(input_tokens, output_tokens)
        self.usd += usd
        return usd

    @property
    def text(self) -> str:
        cost = f", about ${self.usd:.2f} at list price" if self.price(1, 1) else ""
        limit = "" if self.ledger is None else (
            f"; US${self.ledger.spent:.2f} of this study's US${self.ledger.limit:.2f} limit for papers spent")
        return (f"{self.calls} call(s) to {self.model}, {self.input_tokens} input and "
                f"{self.output_tokens} output tokens{cost}; {self.rejected} span(s) rejected"
                f"{limit}")


def model_client() -> Any:
    """The agent's client on the user's own API key; refuses without one, and refuses a
    subscription login (docs/llm-access.md)."""
    from panoscope.agent import loop
    from panoscope.agents.models import NoModel, _key

    try:
        client = loop._default_agent()._get_client() if loop.has_model_key() and _key() else None
    except NoModel as exc:
        raise CorpusUnavailable(f"corpus build refused: {exc}") from exc
    if client is None:
        raise CorpusUnavailable("corpus build refused: no model key (set ANTHROPIC_API_KEY "
                                "to your own API key)")
    return client.with_options(timeout=PATIENCE, max_retries=0)     # paid() asks again, within the time and the limit


def _full(model: str, system: str, user: str) -> dict:
    # Eight papers, 2027-01-02: P1 found the same quotes at medium effort, in less time and for less.
    return request(model, system, user, SCHEMAS[system], "medium" if system == P1 else "high")


def model_reader(receipt: Receipt, client: Any = None) -> Reader:
    """One full-depth question at a time to ``receipt.model``."""
    client = client or model_client()
    return lambda system, user: unpack(
        client.messages.create(**_full(receipt.model, system, user)))


def paid(run: _Run, receipt: Receipt, req: dict, ask: Callable[[], tuple[str, int, int]]) -> str:
    """The text that answers one request. What every request now out may cost counts against the limit, so that many at once
    cannot pass it together: near the limit, one waits for the others."""
    from anthropic import APIConnectionError, APITimeoutError

    from panoscope.agents.models import for_good, refused, status

    most = receipt.most(req)
    while True:
        try:
            receipt.afford(sum(run.out) + most)
            break
        except LimitReached:
            if not run.out:
                raise
            run.turn.wait()
    run.out.append(most)
    try:
        for wait in WAITS:
            try:
                text, i, o = run.away(ask)
                break
            except Exception as exc:    # a small account is told to wait when many ask at once; none of these is charged
                busy = status(exc) == 429 or status(exc) >= 500 or isinstance(exc, APIConnectionError)
                if not busy or isinstance(exc, APITimeoutError) or not wait:
                    raise
                run.away(time.sleep, wait)
    except APITimeoutError:             # the answer may have been written, and charged, after nobody waited for it
        receipt.pay(receipt.count(len(json.dumps(req)) // 2, req["max_tokens"]))
        raise
    except Unusable as exc:
        receipt.pay(receipt.count(*exc.used))
        raise
    except Stopped:
        raise
    except Exception as exc:
        if for_good(exc):
            raise Stopped(f"{refused(exc)}. The provider says: {str(exc)[:300]}") from exc
        raise
    finally:
        run.out.remove(most)
        if run.turn is not None:
            run.turn.notify_all()
    receipt.pay(receipt.count(i, o))
    return text


def _ask(run: _Run, reader: Reader, receipt: Receipt, system: str, user: str) -> dict:
    """One priced question; raises on anything but an answer that holds what was asked."""
    text = paid(run, receipt, _full(receipt.model, system, user), lambda: reader(system, user))
    got = json.loads(text[text.index("{"):text.rindex("}") + 1])
    held = (set(got) & {*SETTING_FIELDS, "exclude"} if system == P1 else
            all(isinstance(got.get(k), list) for k in ("statements", "accounted")))
    if not held:        # otherwise it would pass for "the paper states nothing"
        raise Unusable(f"the answer holds only {sorted(got)}")
    return got


# --------------------------------------------------------------------------- #
# Text the model reads
# --------------------------------------------------------------------------- #
def paragraphs(text: str) -> list[tuple[int, int]]:
    """(start, end) of each non-empty line; the full text is one paragraph per line."""
    out, start = [], 0
    for line in text.split("\n"):
        if line.strip():
            out.append((start, start + len(line)))
        start += len(line) + 1
    return out


_METHODS = re.compile(r"^## .*(method|material|data availab|patients|samples)", re.I)
_AVAILABILITY = re.compile(r"^## .*(data availab|accession)", re.I)
_ACCESSION = re.compile(r"\b(?:GSE|E-MTAB-|PRJNA|EGAS|HTA)\d+\b")


def methods(rec: SourceRecord, heading: re.Pattern[str] = _METHODS) -> str:
    """The full text's Methods-like sections (heading match), "" without full text."""
    out, on = [], False
    for s, e in paragraphs(rec.full_text):
        line = rec.full_text[s:e]
        if line.startswith("## "):
            on = bool(heading.match(line))
        elif on:
            out.append(line)
    return "\n".join(out)


_FOLD: Final = str.maketrans({**dict.fromkeys("\xa0\u2002\u2003\u2004\u2005\u2006\u2007"
                                              "\u2008\u2009\u200a\u202f", " "),
                               "\u207a": "+", "\u207b": "-", "\u2212": "-"})


def _find(text: str, quote: str, start: int = 0, end: int | None = None) -> int:
    """``str.find``, but a no-break or thin space, a superscript sign or a minus matches its
    plain form; one character for one, so the offset still slices the source's own text."""
    return text.translate(_FOLD).find(quote.translate(_FOLD), start,
                                      len(text) if end is None else end)


def _locate(rec: SourceRecord, quote: str) -> tuple[str, int] | None:
    for sec in ("title", "abstract", "full_text"):
        if quote and (i := _find(rec.text(sec), quote)) >= 0:
            return sec, i
    return None


def verified_setting(rec: SourceRecord, field: str, quote: str) -> Setting | None:
    """A setting quote located verbatim in the record, sliced from its own text; else None."""
    if (at := _locate(rec, quote)) is None:
        return None
    return Setting(rec.uri, field, rec.text(at[0])[at[1]:at[1] + len(quote)], at[1],
                   at[1] + len(quote), at[0])


def same_dataset(ctx: StudyContext, corpus: Corpus, rec: SourceRecord) -> bool:
    """The release paper, or a paper whose Methods name this dataset: a declared key or an
    accession from the release paper's data-availability section (§9 check 12)."""
    release = f"pmid:{ctx.release_pmid}" if ctx.release_pmid else ""
    if rec.uri == release:
        return True
    keys = {*ctx.dataset_keys, *(a for r in corpus.find(release)
                                 for a in _ACCESSION.findall(methods(r, _AVAILABILITY)))}
    return _words(tuple(keys), methods(rec))


# A frame cell named only as a place near the expression ("areas of B-cell clusters",
# "adjacent to T cells", "B cell-rich zones") is not the expressing cell.
_NEAR = re.compile(r"\b(areas?|regions?|zones?|vicinity|proximity|near(?:by)?|adjacent|"
                   r"surround\w*|around|neighbou?r\w*|border\w*|periphery|close|next)"
                   r"(?:\s+(?:to|of|the|by))*\s+$", re.I)
_AGGREGATE = re.compile(r"^[\s-]*(clusters?|aggregates?|follicles?|zones?|areas?|regions?|"
                        r"niches?|rich|dense)\b", re.I)


def binds_cell(span: str, terms: tuple[str, ...]) -> bool | None:
    """None: the span never names the cell; False: only as a place near the expression."""
    hits = list(matcher((), terms).finditer(span)) if terms else []
    if not hits:
        return None
    return any(not _NEAR.search(span[:m.start()]) and not _AGGREGATE.match(span[m.end():])
               for m in hits)


# --------------------------------------------------------------------------- #
# P1: the setting
# --------------------------------------------------------------------------- #
_BIOFLUID = re.compile(r"\b(serum|plasma|urine|CSF|cerebrospinal|saliva|biofluid)\b", re.I)


def _biofluid_only(corpus: Corpus, uri: str) -> bool:
    """P1's specimen names a biofluid and P1 found no tissue: tumour plus plasma is tissue too."""
    return bool(_BIOFLUID.search(corpus.setting(uri, "specimen"))
                and not corpus.setting(uri, "tissue"))


def _p1(ctx: StudyContext, run: _Run, rec: SourceRecord, wider: bool, reader: Reader, receipt: Receipt) -> str:
    """Record the paper's setting once: "ok", "closed" (excluded or biofluid) or "failed". ``wider``: a search outside the
    study's own setting asked for this paper, so that it is on another species or tissue is no reason to leave it out."""
    q = f"P1 setting of {rec.uri}"
    while q in run.asking:                      # for another gene, now
        run.turn.wait()
    if run.done(q, "read:P1", "", "") is not None:
        return "closed" if any(d.id == rec.uri and d.disposition.startswith(
            ("NON_TISSUE",) if wider else ("P1_EXCLUDED:", "NON_TISSUE")) for d in run.corpus.ledger) else "ok"
    run.asking.add(q)
    try:
        got = _ask(run, reader, receipt, P1, f"THE STUDY'S TISSUE: {', '.join(ctx.searched_tissue)}\n\n"
                   f"ABSTRACT\n{rec.title}\n{rec.abstract}\n\nMETHODS\n{methods(rec)}")
    except Stopped:
        raise
    except Exception as exc:  # noqa: BLE001 - a failed read is a gap, never an empty read
        log.warning("P1 failed for %s: %s", rec.uri, exc)
        run.log(QueryRun(q, "read:P1", "", total=1, status=QueryStatus.FAILED))
        return "failed"
    finally:
        run.asking.remove(q)
        if run.turn is not None:
            run.turn.notify_all()
    settings = [s for s in run.corpus.settings if s.uri != rec.uri]     # a light read's quotes
    for f in SETTING_FIELDS:
        quote = got.get(f)
        if not isinstance(quote, str) or not quote:
            continue
        if (got_f := verified_setting(rec, f, quote)) is None:
            receipt.rejected += 1
            log.warning("P1 %s quote for %s not verbatim, dropped: %r", f, rec.uri, quote)
            continue
        settings.append(got_f)
    run.corpus = replace(run.corpus, settings=tuple(settings))          # saved with the row below
    ex = got.get("exclude")
    closed = ""
    if not wider and isinstance(ex, dict) and _locate(rec, str(ex.get("quote") or "")) is not None:
        closed = f"P1_EXCLUDED:{ex.get('reason') or 'excluded'}: {ex['quote']}"
    elif _biofluid_only(run.corpus, rec.uri):
        closed = "NON_TISSUE"
    run.log_all([QueryRun(q, "read:P1", "", total=1, retrieved=1)], **({"ledger": (
        *(d for d in run.corpus.ledger if d.id != rec.uri), Disposition(rec.uri, closed))} if closed else {}))
    return "closed" if closed else "ok"


# --------------------------------------------------------------------------- #
# P2: statements, then everything code computes about them
# --------------------------------------------------------------------------- #
_STATE = re.compile(r"^[\s-]*(status|signal(?:l)?ing|pathway|related|signature|score|"
                    r"program(?:me)?|axis|amplification|copy number|mutations?)\b", re.I)
_MARKER = re.compile(r"\bmark(s|ed|ers?)?\b|specific|identif|defin|restricted|exclusive|"
                     r"distinguish", re.I)
_NEG = re.compile(r"\b(not|no|absent|negative|lack\w*|undetect\w*|low)\b", re.I)
#: Words by which a sentence denies something. "Triple-negative" names a tumour, "not only" denies nothing, NO is a gas,
#: and a gene that is low is there.
DENIAL = re.compile(r"(?<![-\w])(?:not(?! only\b)|(?-i:[Nn]o)(?!\.)|none|nor|neither|never|cannot|hardly|unable to|absen(?:t|ce of)|"
                    r"devoid of|lack\w*|undetect\w*|negative for|(?:is|are|was|were|stained) (?:\w+ly )?negative|without evidence|"
                    r"fail\w* to|mistak\w*|misconception|erroneous\w*|incorrect\w*)\b|n['’]t\b", re.I)
_IN_VITRO = re.compile(r"\b(cell lines?|organoids?|xenografts?|in vitro|cultured)\b", re.I)
_QUANTITY = re.compile(r"\d\s*(%|-?fold|µm|um|mm)|\b\d+\s*/\s*\d+\b|\bn\s*=\s*\d+", re.I)
_REANALYSIS = re.compile(r"publicly available|downloaded from|obtained from (GEO|TCGA|the)",
                         re.I)


def relation(span: str, said: str, comparator: str, gene_rx: re.Pattern[str]) -> str | None:
    """The relation code lets the span carry; None rejects the statement."""
    if any(_STATE.match(span[m.end():]) for m in gene_rx.finditer(span)):
        return "STATE_ASSOCIATED"
    if said not in RELATIONS:
        return None
    if said == "MARKS" and not _MARKER.search(span):
        return "EXPRESSED_IN"
    if said == "ENRICHED_VS" and not (comparator and comparator in span):
        return "EXPRESSED_IN"
    if said == "NOT_EXPRESSED_IN" and not (_NEG.search(span) or DENIAL.search(span)):
        return None
    return said


def _words(terms: tuple[str, ...], text: str) -> bool:
    return bool(terms) and bool(text) and bool(matcher((), terms).search(text))


def _statement(ctx: StudyContext, corpus: Corpus, rec: SourceRecord, gene: str, cell: str,
               rel: str, span: str, sec: str, start: int, tissue_terms: tuple[str, ...],
               generator: str) -> Statement:
    """Facets, rung, modality, species and flags of one verified span, all by code."""
    def s(field: str) -> str:
        return corpus.setting(rec.uri, field)

    meth = "\n".join((s("assay"), s("species"), s("system"), methods(rec)))
    text = rec.text(sec)
    around = tuple(text[a:b] for f in (sentences, paragraphs) for a, b in f(text)
                   if a <= start < b)
    sp = species_state(span, meth, f"{rec.abstract}\n{rec.full_text}", around)
    disease = (None if not ctx.disease_state
               else True if _words(ctx.disease_terms, f"{span}\n{s('disease')}")
               else False if s("disease") else None)
    tissue = _words(tissue_terms, f"{span}\n{s('tissue')}") or None
    in_vivo = (False if _IN_VITRO.search(f"{span}\n{s('system')}") else
               True if (tissue or s("specimen") or sp in (Species.HUMAN_STATED,
                                                          Species.HUMAN_INFERRED)) else None)
    analyte, res = modality(f"{span}\n{meth}")
    r = rung(Facets(tissue=tissue, cell_type=bool(cell) or None, disease=disease,
                    in_vivo=in_vivo, species=sp,
                    biofluid=bool(_BIOFLUID.search(span)) or _biofluid_only(corpus, rec.uri),
                    resolution=res), disease_declared=bool(ctx.disease_state))
    flags = [f for f, on in (
        ("SAME_DATASET", same_dataset(ctx, corpus, rec)),
        ("PREPRINT", rec.uri.startswith("epmc:PPR")
         or any("preprint" in t.casefold() for t in rec.publication_type)),
        ("ABSTRACT_ONLY", not rec.full_text),
        ("SPECIES_UNSTATED", sp is Species.UNSTATED),
        ("CONTAINS_QUANTITY", bool(_QUANTITY.search(span))),
        ("REANALYSIS", bool(_REANALYSIS.search(s("data_source")))),
    ) if on]
    return Statement(uri=rec.uri, gene=gene, cell_type=cell, tissue=ctx.tissue,
                     predicate=rel, stance=RELATIONS[rel], span=span, start=start,
                     end=start + len(span), section=sec, rung=r.value if r else "",
                     analyte=analyte, resolution=res,
                     modality_match=modality_match(f"{span}\n{meth}", ctx.platform),
                     species=sp.value, flags=tuple(flags), written_by=generator)


def verified(ctx: StudyContext, corpus: Corpus, rec: SourceRecord, gene: str,
             gene_rx: re.Pattern[str], span: str, cell_type: str, said: str, comparator: str,
             sec: str, a: int, b: int | None, tissue_terms: tuple[str, ...], generator: str
             ) -> Statement | str:
    """A claimed statement checked by code (verbatim in ``sec[a:b]``, gene, relation, cell
    named) and its facets computed; a str is why it was rejected."""
    if len(span) > MAX_SPAN:                     # skill rule 3; the prompt alone is a hope
        return f"span longer than {MAX_SPAN} characters ({len(span)}): {span[:120]!r}"
    at = _find(rec.text(sec), span, a, b) if sec and span else -1
    if at < 0:
        return f"span not verbatim in {sec or 'its passage'}: {span[:120]!r}"
    span = rec.text(sec)[at:at + len(span)]
    entry = {e.label.casefold(): e for e in ctx.cell_types}.get(cell_type.casefold())
    rel = relation(span, said, comparator, gene_rx)
    if rel is None or not gene_rx.search(span):
        return f"span does not name {gene} with relation {said}: {span[:120]!r}"
    a, b = whole(rec.text(sec), at, at + len(span))       # "we found no evidence that" may stand before the span
    if RELATIONS[rel] in ("supports", "qualifies") and DENIAL.search(rec.text(sec)[a:b]):
        return f"its sentence denies something, so it cannot say that {gene} is there: {span[:120]!r}"
    bound = binds_cell(span, cell_terms(entry)) if entry is not None else None
    if entry is not None and bound is None:
        return f"span does not name {entry.label}: {span[:120]!r}"
    st = _statement(ctx, corpus, rec, gene, entry.label if bound else "", rel, span, sec,
                    at, tissue_terms, generator)
    return replace(st, flags=(*st.flags, "AMBIGUOUS_CELL")) if bound is False else st


Passage = tuple[str, str, int, int]          # (id, section, start, end)


def frame(ctx: StudyContext) -> str:
    """The cell types a reading model may name; a label that reads like a note is not sent."""
    return "FRAME: " + "; ".join(f"{e.label} ({', '.join(cell_terms(e))})"
                                 for e in ctx.searched_cells)


def _p2(ctx: StudyContext, run: _Run, rec: SourceRecord, gene: str,
        aliases: tuple[Term, ...], passages: list[Passage], sentence_ids: list[str],
        reader: Reader, receipt: Receipt, tissue_terms: tuple[str, ...]
        ) -> tuple[list[Statement], set[str]]:
    """One P2 call; the verified statements and the sentence ids it accounted for."""
    body = "\n\n".join(f"[{pid}] {rec.text(sec)[a:b]}" for pid, sec, a, b in passages)
    user = (f"GENE {gene}; aliases: {', '.join(a.text for a in aliases)}\n"
            f"{frame(ctx)}\n\nPASSAGES\n{body}\n\n"
            f"SENTENCES TO ACCOUNT FOR: {', '.join(sentence_ids)}")
    got = _ask(run, reader, receipt, P2, user)
    where = {pid: (sec, a, b) for pid, sec, a, b in passages}
    gene_rx = matcher(aliases)
    kept: dict[int, Statement] = {}
    for i, st in enumerate(got["statements"]):
        sec, a, b = where.get(str(st.get("passage")), ("", 0, 0))
        got_ = verified(ctx, run.corpus, rec, gene, gene_rx, str(st.get("span") or ""),
                        str(st.get("cell_type") or ""), str(st.get("relation") or ""),
                        str(st.get("comparator") or ""), sec, a, b, tissue_terms,
                        receipt.generator)
        if isinstance(got_, str):
            receipt.rejected += 1
            log.warning("P2 statement rejected for %s/%s: %s", rec.uri, gene, got_)
            continue
        kept[i] = got_
    done = {str(a.get("sentence_id")) for a in got["accounted"]
            if a.get("statements") == "no_claim"
            or any(isinstance(j, int) and j in kept for j in a.get("statements") or [])}
    return list(kept.values()), done


def passages(rec: SourceRecord, aliases: tuple[Term, ...], cells: tuple[str, ...]
             ) -> tuple[list[Passage], dict[str, tuple[str, int, int]]]:
    """Abstract, co-occurrence paragraphs +-1 and alias table rows; the sentence ids in them."""
    gene_rx = matcher(aliases)
    sents = cooccurrence(rec, aliases, cells)
    paras = paragraphs(rec.full_text)
    want = {k for j, (a, b) in enumerate(paras) for s in sents
            if s.section == "full_text" and a <= s.start < b for k in (j - 1, j, j + 1)}
    want |= {j for j, (a, b) in enumerate(paras)
             if " | " in rec.full_text[a:b] and gene_rx.search(rec.full_text[a:b])}
    out: list[Passage] = [("A", "abstract", 0, len(rec.abstract))] if rec.abstract else []
    out += [(f"P{j}", "full_text", *paras[j]) for j in sorted(want) if 0 <= j < len(paras)]
    ids: dict[str, tuple[str, int, int]] = {}
    for pid, sec, a, b in out:
        inside = [x for x in sents if x.section == sec and a <= x.start < b]
        ids.update({f"{pid}.s{k}": (sec, x.start, x.end) for k, x in enumerate(inside)})
    return out, ids


def read(ctx: StudyContext, gene: str, aliases: tuple[Term, ...], *, reader: Reader,
         receipt: Receipt, tissue_terms: tuple[str, ...] = (), path: Path | None = None,
         retrieved: str = "") -> Corpus:
    """:func:`read_all` for one gene on the corpus at ``path``, one paper after another."""
    p = path or corpus_path(ctx.study)
    held = load(p)
    run = _Run(held, p, 0, retrieved, held)
    read_all(run, ctx, {gene: aliases}, reader=reader, receipt=receipt, tissue_terms=tissue_terms, workers=1)
    return run.corpus


def read_all(run: _Run, ctx: StudyContext, genes: dict[str, tuple[Term, ...]], *, reader: Reader, receipt: Receipt,
             tissue_terms: tuple[str, ...] = (), first: int | None = None, workers: int = READERS,
             tell: Callable[[int, int], None] = lambda i, n: None) -> None:
    """P1 then P2 for the gated papers of every gene within its budget; resumable, saved after each paper. ``first``: only
    that many papers a gene. Past the budget the rest close NOT_READ_BUDGET (a gap).

    The best paper of every gene comes first, then the second of each, so a build that ends early has something on most genes.
    ``Stopped`` leaves every paper read so far saved and the rest open.
    """
    todo = [job for gene, aliases in genes.items() for job in _to_read(run, ctx, gene, aliases, first)]
    todo.sort(key=lambda job: job[0])
    together(run, [partial(_read_one, run, ctx, *job[1:], reader=reader, receipt=receipt, tissue=tissue_terms or (ctx.tissue,))
                   for job in todo], workers, tell)


def _to_read(run: _Run, ctx: StudyContext, gene: str, aliases: tuple[Term, ...], first: int | None) -> list[tuple]:
    """(place in the gene's own order, gene, its names, paper, whether a wider search asked for it) for each paper of one gene
    that the model has to read. A paper of which only the title is held has nothing to read, and says so."""
    cells = tuple(t for e in ctx.cell_types for t in cell_terms(e))
    budget, short = f"{BUDGET}{gene}", f"only the first papers read for {gene}"
    mine = [q for q in run.corpus.queries if q.gene == gene]
    ledger = {d.id: d.disposition for d in run.corpus.ledger}
    wider = {held_as(i, ledger) for q in mine if q.channel.startswith(WIDE) for i in q.ids}
    recs = {r.uri: r for r in run.corpus.records}
    every = list(dict.fromkeys(_unread(mine, ledger)))
    best = set(_unread(mine, ledger, first=first))
    was_over = left_out((q for q in mine if q.query == budget), ledger)     # BUDGET_EXHAUSTED on an earlier run
    todo = [u for u in every if u in best and u not in was_over]
    out, rows, spent, over = [], [], 0, None
    for n, uri in enumerate(todo):
        if (rec := recs.get(uri)) is None:
            continue
        ps, _ = passages(rec, aliases, cells)
        if not ps:      # nothing to ask: only the title is held, or no paragraph names the gene and a cell type
            was = ledger.get(uri, "")
            ledger[uri] = was if "READ:" in was else "READ:0:0" if rec.full_text else "TITLE_ONLY"
            rows.append(QueryRun(f"P2 {uri} for {gene}", "read", gene, total=1, retrieved=int(bool(rec.full_text)), ids=(uri,),
                                 status=QueryStatus.OK if rec.full_text else QueryStatus.DEGRADED))
            continue
        if spent + len(ps) > BUDGET_PASSAGES:   # BUDGET_EXHAUSTED: the key cannot read thin
            over = todo[n:]
            break
        spent += len(ps)
        out.append((n, gene, aliases, uri, uri in wider))
    left = [u for u in every if u not in best]
    for name, rest in ((budget, [*was_over, *over] if over else []), (short, left)):
        if rest:            # written before the reading, so it names what it leaves out: the others are still to be read
            rows.append(QueryRun(name, "read", gene, total=len(rest), status=QueryStatus.TRUNCATED, ids=tuple(rest)))
            for u in rest:
                ledger.setdefault(u, "NOT_READ_BUDGET")
    if not left and run.done(short, "read", gene, "") is not None:      # somebody asked for the rest of them
        rows.append(QueryRun(short, "read", gene))
    if rows:
        run.log_all(rows, ledger=tuple(Disposition(i, d) for i, d in ledger.items()))
    return out


def _read_one(run: _Run, ctx: StudyContext, gene: str, aliases: tuple[Term, ...], uri: str, wider: bool, *, reader: Reader,
              receipt: Receipt, tissue: tuple[str, ...]) -> None:
    """P1, unless it is known, then P2 for one gene in one paper.

    Every co-occurrence sentence is accounted for or re-asked once; still unaccounted
    is counted as unextracted (the read row is DEGRADED, so the key cannot read thin).
    """
    rec, q = run.corpus.find(uri)[0], f"P2 {uri} for {gene}"
    mine = [r for r in run.corpus.queries if r.gene == gene]
    ps, ids = passages(rec, aliases, tuple(t for e in ctx.cell_types for t in cell_terms(e)))
    if (setting := _p1(ctx, run, rec, wider, reader, receipt)) != "ok":
        if setting == "failed":     # this gene's key must not read thin past it
            run.log(QueryRun(q, "read", gene, total=1, status=QueryStatus.FAILED,
                             ids=(uri,)))
        elif any(r.query == q and r.status is QueryStatus.FAILED for r in mine):       # left out now, so it is not owed any more
            run.commit(queries=tuple(r for r in run.corpus.queries if (r.gene, r.query) != (gene, q)))
        return
    ended: Stopped | None = None
    if any(r.query == q and r.status is QueryStatus.FAILED and r.retrieved for r in mine):
        # Stopped between its two questions. The first is answered and paid for, so what it brought is not asked again.
        found = [s for s in run.corpus.statements if (s.uri, s.gene) == (uri, gene)]
        left = [i for i, (sec, a, b) in ids.items()
                if not any(s.section == sec and a <= s.start < b for s in found)]
    else:
        try:
            found, done = _p2(ctx, run, rec, gene, aliases, ps, list(ids), reader,
                              receipt, tissue)
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed read is a gap, never an empty read
            log.warning("P2 failed for %s/%s: %s", uri, gene, exc)
            run.log(QueryRun(q, "read", gene, total=len(ids), status=QueryStatus.FAILED,
                             ids=(uri,)))
            return
        left = [i for i in ids if i not in done]
    if left:                                            # one re-ask with only the unaccounted sentences
        try:
            again, done = _p2(ctx, run, rec, gene, aliases,
                              [(i, *ids[i]) for i in left], left, reader, receipt,
                              tissue)
            found += again
            left = [i for i in left if i not in done]
        except Stopped as exc:                          # what the first answer brought is kept
            ended = exc
        except Exception as exc:  # noqa: BLE001 - the same; the sentences left over stay a gap
            log.warning("P2 asked again failed for %s/%s: %s", uri, gene, exc)
    statements = (*(s for s in run.corpus.statements       # this read supersedes an earlier one
                    if (s.uri, s.gene) != (uri, gene)), *found)
    told = sum(1 for s in statements if s.uri == uri)
    same = same_dataset(ctx, run.corpus, rec)
    row = QueryRun(q, "read", gene, total=len(ids), retrieved=len(ids) - len(left), ids=(uri,), status=(
        QueryStatus.FAILED if ended else QueryStatus.DEGRADED if left else QueryStatus.OK))
    run.log_all([row], statements=statements, ledger=(
        *(d for d in run.corpus.ledger if d.id != uri),
        Disposition(uri, "SAME_DATASET_READ" if same else f"READ:{told}:{len(left)}")))
    if ended:
        raise ended
