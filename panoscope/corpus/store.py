"""The source corpus: what a ``pmid:`` URI actually resolves to.

The store ``types/claim.py`` points at (claims carry a URI, not an abstract), which is
what makes "citations must be real and looked up live" checkable.

**Three states, never two:**

* :attr:`Resolution.RESOLVED` -- a record is held, and it came off a live connector.
* :attr:`Resolution.NOT_FOUND` -- a lookup **ran to completion** and the source does
  not exist (a :class:`Miss`). Thin literature, and a finding.
* :attr:`Resolution.NOT_LOOKED_UP` -- never looked, or the lookup failed. Says nothing.

In :func:`fetch` a connector error, timeout or unparseable response writes **nothing**,
so the URI stays ``NOT_LOOKED_UP``; only a clean empty answer produces a ``Miss``.

**Nothing in here invents a record**: :class:`SourceRecord` refuses an empty title and
every record starts at a connector response.

**Licence:** abstracts are the publisher's, so :func:`corpus_path` goes through
``reference.sources.cache_dir`` with ``redistributable=False`` and cannot resolve
inside the repository (ARCHITECTURE §10.6, §12).

Clock-free: ``retrieved`` is an ISO string the caller minted.

**Storage** is one SQLite file per study (§8.3): source records, misses, statements
bound to verbatim spans, the query log, the disposition ledger and the corpus
version. Rows are JSON; a first save replaces the file atomically, a checkpoint
(``since``) rewrites only the changed tail of each table in one transaction.

**A build changes the store; everybody else reads the last finished version** (:func:`held`),
from the copy that carries its name, so a quote always stands in the version it is cited from.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, fields, replace
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from textwrap import shorten
from typing import Any, Final, Iterable, Iterator, Protocol

from panoscope.reference.sources import cache_dir
from panoscope.types.claim import SOURCE_SCHEMES
from panoscope.types.trace import Trace, Traced

CITATION_SCHEMES: Final[frozenset[str]] = frozenset({"pmid", "pmcid", "doi"})
"""The schemes that name a *paper*. A subset of ``claim.SOURCE_SCHEMES``, and the
same ones ``claims.store.thin_literature`` keys off -- ``test_corpus`` asserts they
have not drifted apart, because a scheme citable in one module and not the other is a
claim that renders as a citation and resolves to nothing."""



def cite_link(uri: str) -> tuple[str, str]:
    """(label, url) for a paper URI; url is "" for a scheme with no page to open."""
    scheme, _, v = uri.partition(":")
    if scheme == "pmid":
        return f"PMID:{v}", f"https://pubmed.ncbi.nlm.nih.gov/{v}/"
    if scheme == "pmcid":
        return v, f"https://europepmc.org/article/PMC/{v}"
    return uri, ""


STORE_FILENAME: Final = "corpus.sqlite"
SPEC_VERSION: Final = "0.3"

RESOLVABLE: Final[frozenset[str]] = frozenset({"pmid"})
"""Schemes a connector exists for today. ``doi:`` is citable but not resolvable: the
PubMed client takes PMIDs. That gap is reported as a FAILED lookup, never as a miss --
"we have no connector for this" must not render as "this paper does not exist"."""


class CorpusUnavailable(RuntimeError):
    """Raised when the corpus could not be read -- never built, or unreadable.

    The sibling of ``reference.sources.SourceUnavailable``, and for its reason: an
    empty corpus and an unread corpus are the same bytes and completely different
    claims. Returning an empty :class:`Corpus` here would turn "nobody has built this
    study's corpus" into "the literature says nothing about this study".
    """


class CorpusDamaged(CorpusUnavailable):
    """A papers file that is there and cannot be used: cut off, not a store, or changed after it was finished. Never the same
    as having none: a build that took it for none would pay for everything again."""


class HollowRecord(ValueError):
    """Raised for a record with no title, or with a URI that names no paper.

    A stub with a real-looking PMID and nothing else is the fabrication this project
    fears most, arriving by accident: it renders as a citation, it exports, and
    nothing downstream can tell it from a record somebody actually read.
    """


class Resolution(StrEnum):
    RESOLVED = "resolved"              # a record is held
    NOT_FOUND = "not_found"            # a lookup completed; no such source -> thin
    NOT_LOOKED_UP = "not_looked_up"    # never looked, or the lookup failed -> silent


# --------------------------------------------------------------------------- #
# The record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SourceRecord:
    """One source, as a connector returned it. Flat, because its origin is flat.

    Exactly ``agent/mcp_client.py``'s Citation shape, so no field is ever filled from
    memory. ``abstract`` is the one licence-bearing field (the publisher's);
    :attr:`redistributable` says so, and the path gate does not depend on it.
    """

    uri: str
    title: str
    authors: str = ""
    year: int = 0                 # 0 means the connector did not say; never guessed
    journal: str = ""
    abstract: str = ""
    via: str = ""                 # the connector that produced it (PubMed, Europe PMC)
    retrieved: str = ""           # fetched_at: ISO string the caller minted; no clock here
    pmcid: str = ""
    doi: str = ""
    publication_type: tuple[str, ...] = ()
    licence: str = ""             # as the connector stated it; "" = not stated
    full_text: str = ""           # licence-bearing like the abstract; store only
    open_access: bool = False     # the connector said the full text is OA
    epub: str = ""                # earliest publication date as the connector gave it
    preprint_of: str = ""         # the published version's uri, when the connector links one

    def __post_init__(self) -> None:
        scheme, sep, rest = self.uri.partition(":")
        if not sep or scheme not in CITATION_SCHEMES or not rest:
            raise HollowRecord(
                f"{self.uri!r} does not name a paper; a source record's URI must use "
                f"one of {sorted(CITATION_SCHEMES)}"
            )
        if not self.title.strip():
            raise HollowRecord(
                f"{self.uri}: a record with no title is a half-read response, not a "
                "source. Store nothing rather than a stub that renders as a citation."
            )

    @property
    def redistributable(self) -> bool:
        """False once an abstract or full text is attached. Metadata alone is the NLM's."""
        return not (self.abstract.strip() or self.full_text.strip())

    @property
    def is_real(self) -> bool:
        """A connector produced it; records are only ever built from a response."""
        return bool(self.via)

    @property
    def retracted(self) -> bool:
        return any("retract" in t.casefold() for t in self.publication_type)

    def text(self, section: str) -> str:
        """The stored text a span is checked against: title, abstract or full_text."""
        if section not in SECTIONS:
            raise UnboundSpan(f"{section!r} is not a section ({sorted(SECTIONS)})")
        return getattr(self, section)

    @property
    def label(self) -> str:
        """The paper in a few words, such as "Smith et al. 2020", or "" when its authors are not held."""
        first, *others = [a.strip(" .") for a in self.authors.split(",")]
        family = re.sub(r"\s+[A-Z][A-Z-]{0,3}$", "", first)          # Europe PMC writes "van der Berg JK"
        return f"{family}{' et al.' if others else ''}{f' {self.year}' if self.year else ''}" if family else ""

    @property
    def citation(self) -> str:
        """The one-line rendering. Built only from fields the connector supplied."""
        bits = [b for b in (self.authors, self.title, self.journal) if b]
        if self.year:
            bits.append(str(self.year))
        return ". ".join(bits) + f" [{self.uri}]"


@dataclass(frozen=True, slots=True)
class Miss:
    """A lookup that ran and found nothing. The ONLY way to record thin literature.

    ``looked_with`` names the connector that answered, so "thin" can be read as what
    it is -- one connector's complete answer -- rather than as a property of the
    world. A second connector may hold it.
    """

    uri: str
    looked_with: str
    retrieved: str = ""


@dataclass(frozen=True, slots=True)
class Resolved:
    """What the corpus says about one URI, and what that is worth.

    ``record is not None`` **iff** ``state is RESOLVED``, enforced below. Same trick
    as ``Measured``'s "statistic is None iff the state is not OBSERVED":
    quoting a title for a source nobody resolved is made structurally
    unrepresentable rather than forbidden in prose.
    """

    uri: str
    state: Resolution
    record: SourceRecord | None = None
    looked_with: str = ""

    def __post_init__(self) -> None:
        if (self.state is Resolution.RESOLVED) is not (self.record is not None):
            raise ValueError(
                f"{self.uri}: record is not None iff state is RESOLVED "
                f"(state={self.state!r}, record={'set' if self.record else 'None'})"
            )

    @property
    def is_thin(self) -> bool:
        """True for NOT_FOUND only. A failed lookup is not thin literature."""
        return self.state is Resolution.NOT_FOUND

    @property
    def reads_as(self) -> str:
        """The sentence a reviewer sees. Never "there is no such paper"."""
        if self.state is Resolution.RESOLVED and self.record is not None:
            return f"{self.uri} resolves to {self.record.citation}"
        if self.state is Resolution.NOT_FOUND:
            return (f"{self.uri} was looked up ({self.looked_with}) and no record "
                    "came back -- the literature is thin here")
        return (f"{self.uri} has not been looked up -- nothing was recorded either "
                "way, so this says nothing about whether the source exists")


SECTIONS: Final[frozenset[str]] = frozenset({"title", "abstract", "full_text"})


class UnboundSpan(ValueError):
    """A statement whose span is not verbatim at its offsets in its record's text."""


@dataclass(frozen=True, slots=True)
class Statement:
    """One model-read statement about a gene, bound to a verbatim span of one record.

    ``rung``, modality and ``species`` are computed by code (``corpus.window``), never
    by the model; ``written_by`` is the generator (model + route) that read the span.
    """

    uri: str
    gene: str
    cell_type: str              # the frame label; "" when the span names none
    tissue: str
    predicate: str
    stance: str                 # supports | argues_against | qualifies | neutral
    span: str
    start: int
    end: int
    section: str                # title | abstract | full_text
    rung: str = ""              # window.Rung value; "" = beyond the ladder
    analyte: str = "UNKNOWN"
    resolution: str = "UNKNOWN"
    modality_match: str = "UNKNOWN"
    species: str = "UNSTATED"
    flags: tuple[str, ...] = ()
    written_by: str = ""
    depth: str = "full"         # light: read from the title and abstract


@dataclass(frozen=True, slots=True)
class Setting:
    """One P1 setting field of a paper (species, tissue, assay ...) as a verbatim quote."""

    uri: str
    field: str
    quote: str
    start: int
    end: int
    section: str


class QueryStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    DEGRADED = "degraded"
    TRUNCATED = "truncated"     # k of N retrieved; degraded for absence
    NARROWED = "narrowed"       # over the cap, re-run narrowed; the narrowed row decides


@dataclass(frozen=True, slots=True)
class QueryRun:
    """One query-log row: the exact string sent, and what came back of how much.

    ``channel`` "census" is count-only (nothing retrieved, ``total`` is the hit count).
    Any other channel reports OK only when everything was retrieved.
    """

    query: str
    channel: str
    gene: str
    cell_type: str = ""         # "" for gene-level rows (vocabulary, census)
    total: int = 0
    retrieved: int = 0
    status: QueryStatus = QueryStatus.OK
    ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", QueryStatus(self.status))
        if "{" in self.query or not self.query.strip():
            raise ValueError(f"not an exact query string: {self.query!r}")
        if (self.status is QueryStatus.OK and self.channel != "census"
                and self.retrieved < self.total):
            raise ValueError(f"{self.retrieved} of {self.total} retrieved is "
                             "TRUNCATED, not OK")

    @property
    def request_hash(self) -> str:
        return hashlib.sha256(f"{self.channel}\0{self.query}".encode()).hexdigest()[:16]


DISPOSITIONS: Final[tuple[str, ...]] = (
    "DEDUP_OF:", "PREFILTER_NO_ALIAS", "RETRACTED", "REVIEW_CHASE_ONLY", "P1_EXCLUDED:",
    "NON_TISSUE", "OUT_OF_LADDER", "NOT_SCREENED_TRUNCATED", "NOT_READ_BUDGET", "TITLE_ONLY",
    "READ:", "SAME_DATASET_READ",
)
CLOSED: Final = ("DEDUP_OF:", "RETRACTED", "REVIEW_CHASE_ONLY", "P1_EXCLUDED:", "NON_TISSUE",
                 "PREFILTER_NO_ALIAS")
"""Dispositions that settle a paper without reading it for a gene. Any other is unread."""

LIGHT: Final = "light:"
"""Every log row that only the light depth writes has a channel starting with this, so a
full search never inherits a light row's gaps and a light one never passes for full."""
LIGHT_PAPERS: Final = 5
"""Light depth: the newest hits taken per gene and cell type, and the papers read per gene."""
ASKED: Final = "every paper"
"""Somebody asked for every paper on this gene: FAILED until its searches ended. Later builds then read all of them too."""
OWED: Final = "wider searches"
"""A build ended before this gene, on which little was found, was searched wider. FAILED, so the next build does it."""
WIDE: Final = "wide:"
"""A search outside the study's own setting has this and its rung as channel. It takes the newest few papers, so that it
stopped early says nothing about the search of the study's own setting."""


@dataclass(frozen=True, slots=True)
class Disposition:
    """The one terminal disposition of an identifier any query returned (§6 ledger)."""

    id: str
    disposition: str

    def __post_init__(self) -> None:
        d = self.disposition
        if not any(d == p or (p.endswith(":") and d.startswith(p) and d != p)
                   for p in DISPOSITIONS):
            raise ValueError(f"{self.id}: {d!r} is not a ledger disposition")


@dataclass(frozen=True, slots=True)
class CorpusVersion:
    """What one build was made from (§8.3). ``built_at``, ``stale_after`` and ``genes`` (a count
    of what the hashed log and evidence hold) are outside the content hash, so a version keeps
    the hash it was reported under."""

    study: str
    conditions: tuple[tuple[str, str], ...]     # Conditions snapshot, (field, value)
    reference: tuple[tuple[str, str], ...]      # (source, release)
    generator: str                              # model + route
    query_log_hash: str
    background_hash: str = ""
    evidence_hash: str = ""                     # every row the file holds (``evidence_hash``): the file is checked against it
    cost: str = ""                              # the build's receipt, as written
    retrieval: str = "lexical+aliases"         # what retrieve.search runs; no BM25 exists
    embedding: str = "none"
    spec_version: str = SPEC_VERSION
    built_at: str = ""
    stale_after: str = ""                       # ISO date the header starts flagging it
    genes: tuple[tuple[str, int], ...] = ()     # (full | light | not searched, how many)

    @property
    def content_hash(self) -> str:
        d = {f.name: getattr(self, f.name) for f in fields(self)
             if f.name not in ("built_at", "stale_after", "genes")}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    @property
    def known_as(self) -> str:
        """How a record names these papers: the version, and the day they were collected."""
        return f"{self.content_hash}, collected {self.built_at}"


def log_hash(queries: Iterable[QueryRun]) -> str:
    """The query log's digest, in run order, for :attr:`CorpusVersion.query_log_hash`."""
    h = hashlib.sha256()
    for q in queries:
        h.update(f"{q.request_hash}:{q.status.value}:{q.total}:{q.retrieved}\n".encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# The corpus
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Corpus:
    """The built corpus for one study. Records and misses, both first class.

    ``misses`` is what keeps "asked, found nothing" apart from "never asked" across a
    save and reload. Never merged: two records for one PMID stay two.
    """

    records: tuple[SourceRecord, ...] = ()
    misses: tuple[Miss, ...] = ()
    built: str = ""                   # the corpus version's build stamp (§8.3)
    spec_version: str = SPEC_VERSION
    statements: tuple[Statement, ...] = ()
    queries: tuple[QueryRun, ...] = ()
    ledger: tuple[Disposition, ...] = ()
    version: CorpusVersion | None = None
    settings: tuple[Setting, ...] = ()
    moved: bool = False               # a build has changed the store since ``version`` was finished

    def __post_init__(self) -> None:
        by_uri: dict[str, list[SourceRecord]] = {}      # every checkpoint runs this check
        for r in self.records:
            by_uri.setdefault(r.uri, []).append(r)
        for st in (*self.statements, *self.settings):
            held = by_uri.get(st.uri, ())
            if not any(r.text(st.section)[st.start:st.end] == _span(st) for r in held):
                raise UnboundSpan(
                    f"{st.uri} {st.section}[{st.start}:{st.end}] is not {_span(st)!r}"
                    + ("" if held else " (no record held)"))
        ids = [d.id for d in self.ledger]
        if len(ids) != len(set(ids)):
            raise ValueError("an identifier holds two dispositions in the ledger")

    @property
    def unclosed(self) -> tuple[str, ...]:
        """Ids a query returned that hold no disposition; a build check fails on any."""
        done = {d.id for d in self.ledger}
        return tuple(dict.fromkeys(i for q in self.queries for i in q.ids if i not in done))

    def find(self, uri: str) -> tuple[SourceRecord, ...]:
        # ponytail: linear scan. A per-study corpus is hundreds of records, not
        # millions; index by uri if a study ever makes that false.
        return tuple(r for r in self.records if r.uri == uri)

    def setting(self, uri: str, field: str) -> str:
        """What the paper itself says of its tissue, species or assay: its own words, "" when none were found."""
        return "; ".join(dict.fromkeys(s.quote for s in self.settings if (s.uri, s.field) == (uri, field)))

    def about(self, uri: str) -> str:
        """Whose paper it is and where its work was done, for beside a quote."""
        rec = next(iter(self.find(uri)), None)
        where = ", ".join(shorten(w, 60, placeholder="…") for f in ("tissue", "assay") if (w := self.setting(uri, f)))
        return "; ".join(x for x in (rec.label if rec else "", where) if x)

    @property
    def licensed_records(self) -> tuple[SourceRecord, ...]:
        """The records carrying an abstract -- i.e. the ones that may not ship."""
        return tuple(r for r in self.records if not r.redistributable)


def _span(row: Statement | Setting) -> str:
    return row.span if isinstance(row, Statement) else row.quote


def resolve(corpus: Corpus, uri: str) -> Traced[Resolved]:
    """What the corpus says about ``uri``, with the decision that settled it.

    Pure, never the network. A record wins over a miss; no record and no miss is
    ``NOT_LOOKED_UP`` (fail-closed).
    """
    t = Trace()
    held = corpus.find(uri)
    if held:
        rec = held[0]
        t.note("corpus:resolved", Resolution.RESOLVED.value,
               because=(f"{len(held)} record(s) held; via {rec.via or 'unstated'}",),
               refs=(uri,))
        return t.done(Resolved(uri=uri, state=Resolution.RESOLVED, record=rec,
                               looked_with=rec.via))

    for m in corpus.misses:
        if m.uri == uri:
            t.note("corpus:not_found", Resolution.NOT_FOUND.value,
                   because=(f"{m.looked_with} answered and held no record",),
                   refs=(uri,))
            return t.done(Resolved(uri=uri, state=Resolution.NOT_FOUND,
                                   looked_with=m.looked_with))

    t.note("corpus:not_looked_up", Resolution.NOT_LOOKED_UP.value,
           because=(f"no record and no completed lookup in a corpus of "
                    f"{len(corpus.records)} record(s), {len(corpus.misses)} miss(es)",),
           refs=(uri,))
    return t.done(Resolved(uri=uri, state=Resolution.NOT_LOOKED_UP))


# --------------------------------------------------------------------------- #
# The live path. Every record in the corpus comes through here.
# --------------------------------------------------------------------------- #
class Connector(Protocol):
    """What :func:`fetch` needs of a literature client.

    Structural, so ``agent.mcp_client.PubMedMCP`` satisfies it unedited.
    ``last_error`` is the contract: ``[]`` with it ``None`` is a completed empty
    answer, ``[]`` with it set is a lookup that did not happen.
    """

    last_error: str | None

    def fetch_articles(self, pmids: list[str]) -> list[dict[str, Any]]: ...


def _pubmed_connector() -> Connector:
    """The process-wide warm PubMed client. Imported lazily so this package is
    importable without the ``[agent]`` extra and touches no network at import."""
    from panoscope.agent.mcp_client import get_mcp_client

    return get_mcp_client()


def fetch(uris: Iterable[str], *, connector: Connector | None = None,
          retrieved: str = "", built: str = "") -> Traced[Corpus]:
    """Resolve ``uris`` against a live connector and build the corpus they produce.

    One outcome per URI:

    * the connector returned a record -> a :class:`SourceRecord`;
    * the connector answered cleanly and returned nothing -> a :class:`Miss`;
    * the connector errored, timed out, returned a shape it could not parse, or
      there is no connector for the scheme -> **nothing is written**, and the trace
      carries ``corpus:lookup_failed`` (a ``Miss`` here would fake a finding).
    """
    t = Trace()
    wanted = tuple(dict.fromkeys(u.strip() for u in uris if u and u.strip()))

    pmids: list[str] = []
    for uri in wanted:
        scheme, _, rest = uri.partition(":")
        if scheme in RESOLVABLE and rest.isdigit():
            pmids.append(rest)
            continue
        t.note("corpus:lookup_failed", uri,
               because=(f"no connector resolves {scheme or 'an empty'}: URIs "
                        f"(resolvable today: {sorted(RESOLVABLE)})",
                        "recorded as unlooked-up, NOT as absent"),
               refs=(uri,))

    if not pmids:
        return t.done(Corpus(built=built))

    client = connector if connector is not None else _pubmed_connector()
    articles = client.fetch_articles(pmids)
    error = getattr(client, "last_error", None)
    via = type(client).__name__

    if error:
        # The whole batch is unsettled. Not one Miss: nothing was learned about any
        # of these ids, and the honest corpus is the empty one plus this decision.
        t.note("corpus:lookup_failed", f"{len(pmids)} pmid(s)",
               because=(f"{via}: {error}",
                        "no record and no miss written; these URIs stay unlooked-up"),
               refs=tuple(f"pmid:{p}" for p in pmids))
        return t.done(Corpus(built=built))

    returned = {str(a.get("pmid") or "").strip(): a for a in articles
                if str(a.get("pmid") or "").strip()}
    records: list[SourceRecord] = []
    misses: list[Miss] = []
    for pmid in pmids:
        art = returned.get(pmid)
        uri = f"pmid:{pmid}"
        if art is None:
            misses.append(Miss(uri=uri, looked_with=via, retrieved=retrieved))
            t.note("corpus:not_found", uri,
                   because=(f"{via} answered with no error and resolved no record",),
                   refs=(uri,))
            continue
        try:
            rec = SourceRecord(
                uri=uri,
                title=str(art.get("title") or "").strip(),
                authors=str(art.get("authors") or "").strip(),
                year=int(art.get("year") or 0),
                journal=str(art.get("journal") or "").strip(),
                abstract=str(art.get("abstract") or "").strip(),
                via=via,
                retrieved=retrieved,
                pmcid=str(art.get("pmcid") or "").strip(),
                doi=str(art.get("doi") or "").strip(),
                publication_type=tuple(str(x) for x in art.get("publication_types") or ()),
                licence=str(art.get("license") or "").strip(),
            )
        except (HollowRecord, TypeError, ValueError) as exc:
            # A response keyed to a real PMID but carrying no title. Storing it would
            # mint a citation out of a parse failure, so it is a failed lookup -- and
            # it is NOT a miss, because the paper plainly exists.
            t.note("corpus:lookup_failed", uri, because=(str(exc),), refs=(uri,))
            continue
        records.append(rec)
        t.note("corpus:resolved", uri,
               because=(f"{via} returned a record; "
                        f"abstract {'held' if rec.abstract else 'absent'}",),
               refs=(uri,))

    t.note("corpus:fetched", f"{len(records)} record(s), {len(misses)} miss(es)",
           because=(f"{len(wanted)} URI(s) requested via {via}",
                    f"{sum(1 for r in records if r.abstract)} carry an abstract"),
           refs=tuple(wanted))
    return t.done(Corpus(records=tuple(records), misses=tuple(misses), built=built))


# --------------------------------------------------------------------------- #
# Storage. Outside the repo, and the path is what enforces it.
# --------------------------------------------------------------------------- #
def corpus_path(study: str) -> Path:
    """Where one study's corpus lives -- and the licence gate, reused not rebuilt.

    ``redistributable=False`` is unconditional. Not "False when a record holds an
    abstract": a corpus is fetched incrementally and the flag would have to be
    re-evaluated on every write, which is a gate that holds until the one time it
    does not. One rule, decided at the path, before a byte is written.
    """
    return cache_dir("corpus", study, redistributable=False) / STORE_FILENAME


_TABLES: Final = ("records", "misses", "statements", "queries", "ledger", "settings")


def _tup(v: Any) -> Any:
    return tuple(_tup(x) for x in v) if isinstance(v, list) else v


def _rows(db: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    return [{k: _tup(v) for k, v in json.loads(d).items()}
            for (d,) in db.execute(f"SELECT data FROM {table} ORDER BY n")]


def _row(r: Any) -> tuple[str]:
    return (json.dumps(asdict(r), sort_keys=True),)


def _meta(corpus: Corpus) -> list[tuple[str, str]]:
    version = json.dumps(asdict(corpus.version), sort_keys=True) if corpus.version else ""
    return [("spec_version", corpus.spec_version), ("built", corpus.built), ("version", version),
            ("moved", "1" if corpus.moved else "")]


@contextmanager
def _reading(p: Path) -> Iterator[sqlite3.Connection]:
    """The file at ``p`` opened to read. No file is one error, and a file that cannot be used is another."""
    if not p.is_file():
        raise CorpusUnavailable(
            f"{p} has no corpus. It is fetched, never bundled -- build it with "
            "`panoscope corpus build`, or point PANOSCOPE_REFERENCE_DIR at a cache "
            "that has one. Until then the corpus is unread, not empty."
        )
    try:
        with closing(sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            yield db
    except (sqlite3.Error, KeyError, TypeError, ValueError) as exc:     # a cut file, a row of another shape, a quote not in its text
        raise CorpusDamaged(f"the papers file {p} is not a corpus store that can be read ({exc})") from exc


def evidence_hash(of: Corpus | Path) -> str:
    """The digest of every row, as the file holds it. A version carries it, so a file can be checked against its name."""
    h = hashlib.sha256()

    def add(table: str, rows: Iterable[tuple[str]]) -> None:
        for (row,) in rows:
            h.update(f"{table}\n{row}\n".encode())
    if isinstance(of, Corpus):
        for t in _TABLES:
            add(t, map(_row, getattr(of, t)))
    else:
        with _reading(of) as db:
            for t in _TABLES:
                add(t, db.execute(f"SELECT data FROM {t} ORDER BY n"))
    return h.hexdigest()[:16]


def _diff(old: tuple, new: tuple) -> tuple[list[tuple[int, Any]], list[int], tuple]:
    """(rows that changed in their place, places of rows that are gone, rows added at the end): what turns ``old`` into
    ``new``, in that order. Either some rows changed where they are, or some left and others came after the rest."""
    if len(new) >= len(old):
        changed = [(i, b) for i, (a, b) in enumerate(zip(old, new)) if a is not b and a != b]
        if len(changed) <= len(old) // 10:
            return changed, [], new[len(old):]
    gone, j = [], 0
    for i, a in enumerate(old):
        if j < len(new) and (a is new[j] or a == new[j]):
            j += 1
        else:
            gone.append(i)
    return [], gone, new[j:]


def save(corpus: Corpus, path: Path | str, since: Corpus | None = None) -> Path:
    """Write the corpus as one SQLite file, replaced atomically. Misses are rows too.

    With ``since`` (what the file holds now) only the rows that changed are written, in one
    transaction: a checkpoint costs its change, not the corpus.
    """
    p = Path(path)
    if since is not None and p.is_file():
        with closing(sqlite3.connect(p)) as db, db:
            db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", _meta(corpus))
            for t in _TABLES:
                changed, gone, added = _diff(getattr(since, t), getattr(corpus, t))
                if changed or gone:
                    n = [i for (i,) in db.execute(f"SELECT n FROM {t} ORDER BY n")]
                    db.executemany(f"UPDATE {t} SET data = ? WHERE n = ?", ((*_row(r), n[i]) for i, r in changed))
                    db.executemany(f"DELETE FROM {t} WHERE n = ?", ((n[i],) for i in gone))
                db.executemany(f"INSERT INTO {t} (data) VALUES (?)", map(_row, added))
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        db.executemany("INSERT INTO meta VALUES (?, ?)", _meta(corpus))
        for t in _TABLES:
            # ponytail: rows are JSON; add typed columns and indexes when a query needs them.
            db.execute(f"CREATE TABLE {t} (n INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            db.executemany(f"INSERT INTO {t} (data) VALUES (?)", map(_row, getattr(corpus, t)))
        db.commit()
    os.replace(tmp, p)
    return p


def _version(meta: dict[str, str]) -> CorpusVersion | None:
    v = json.loads(meta["version"]) if meta.get("version") else None
    return CorpusVersion(**{k: _tup(x) for k, x in v.items()}) if v else None


def load(path: Path | str) -> Corpus:
    """Read a store back, as a build does. Raises :class:`CorpusUnavailable` when there is none
    and :class:`CorpusDamaged` when it cannot be used.

    Not "return an empty corpus": a caller that catches this records the corpus as
    unbuilt; a caller handed ``Corpus()`` would report the literature as silent.
    """
    with _reading(Path(path)) as db:
        meta = dict(db.execute("SELECT k, v FROM meta"))
        rows = {t: _rows(db, t) for t in _TABLES}
        return Corpus(
            records=tuple(SourceRecord(**d) for d in rows["records"]),
            misses=tuple(Miss(**d) for d in rows["misses"]),
            built=meta.get("built", ""),
            spec_version=meta.get("spec_version", SPEC_VERSION),
            statements=tuple(Statement(**d) for d in rows["statements"]),
            queries=tuple(QueryRun(**d) for d in rows["queries"]),
            ledger=tuple(Disposition(**d) for d in rows["ledger"]),
            version=_version(meta),
            settings=tuple(Setting(**d) for d in rows["settings"]),
            moved=bool(meta.get("moved")),
        )


def checked(path: Path) -> Corpus:
    """One file, read once for as long as it does not change, and compared with the version it says it is. What a build has
    changed since carries no version."""
    if not path.is_file():
        return load(path)                                # which says so
    return _checked(path, path.stat().st_mtime_ns, path.stat().st_size)


@lru_cache(maxsize=4)
def _checked(path: Path, _mtime: int, _size: int) -> Corpus:
    got = load(path)
    if got.moved:
        return replace(got, version=None)                # what it holds is not what that name stands for
    if got.version and got.version.evidence_hash and got.version.evidence_hash != evidence_hash(path):
        raise CorpusDamaged(f"the papers file {path} was changed after version {got.version.content_hash} was finished")
    return got


def versions(path: Path) -> list[Path]:
    """The finished versions kept beside this store, newest first."""
    return sorted((path.parent / "versions").glob("*.sqlite"), key=lambda p: p.stat().st_mtime_ns, reverse=True)


def held(study: Any) -> Corpus:
    """The papers that everything outside a build reads: the study's last finished version, from the copy that carries its
    name. While a first build has finished none, what it has read so far, without a name. When a file is damaged, the
    newest copy that is not. Papers that were collected for another tissue are not this study's papers."""
    from panoscope.data.study import Study

    study = Study.open(study) if isinstance(study, str) else study
    store = corpus_path(study.id)
    first: CorpusUnavailable | None = None
    try:
        v = read_version(store)
        tries = [*([_copy(store, v)] if v else []), store, *versions(store)]
    except CorpusDamaged as exc:
        first, tries = exc, versions(store)
    for p in dict.fromkeys(tries):
        if p.is_file():
            try:
                got = checked(p)
            except CorpusDamaged as exc:
                first = first or exc
                continue
            if why := other_tissue(got.version, study):
                raise CorpusUnavailable(why)
            return got
    raise first


def other_tissue(v: CorpusVersion | None, study: Any) -> str:
    """Why these papers are not this study's any more, or "": its tissue was corrected after they were collected."""
    # ponytail: a first build that was cut off before it finished one version does not say which tissue it was for
    from panoscope.reference import sources

    was, now = dict(v.conditions if v else ()), study.manifest
    if not was.get("tissue_id") or was["tissue_id"] == str(now.get("tissue_id") or sources.tissue_id(str(now.get("tissue") or ""))):
        return ""
    return (f"the papers held were collected for {was.get('tissue') or was['tissue_id']}, and this study now says "
            f"{now.get('tissue_label') or now.get('tissue') or 'another tissue'}")


NONE_COLLECTED: Final = "No papers have been collected for this study"


def none_held(study: Any) -> str:
    """Why there are no papers to read, in words for a person, or "" when there are."""
    try:
        held(study)
    except CorpusDamaged:
        return "The file with this study's papers is damaged"
    except CorpusUnavailable as exc:
        why = str(exc)
        return why[0].upper() + why[1:] if "now says" in why else NONE_COLLECTED
    return ""


@contextmanager
def only_writer(path: Path) -> Iterator[None]:
    """Hold this corpus for one build or import: two at once would delete each other's rows and
    pay twice. The lock is SQLite's own, so it ends with the process, however that ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(path.parent / "writing.lock", timeout=0, isolation_level=None)
    with closing(lock):
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise CorpusUnavailable(
                f"another build or import of this study's papers is running ({exc}). Wait for it, or stop "
                "it and resume: what it has read is kept") from exc
        yield


def _copy(path: Path, v: CorpusVersion) -> Path:
    return path.parent / "versions" / f"{v.content_hash}.sqlite"


def archive(path: Path | str) -> None:
    """Keep the store's finished version as versions/<hash>.sqlite. One already kept is never
    rewritten, and a store that a build has moved on is not that version any more."""
    p = Path(path)
    try:
        v = read_version(p)
    except CorpusUnavailable:
        return
    if v is not None and not unfinished(p) and not (kept := _copy(p, v)).exists():
        put(p, kept)


def put(source: Path, target: Path) -> None:
    """Copy one store over another place in one step, so nobody ever reads half of it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, tmp := target.with_suffix(".tmp"))
    os.replace(tmp, target)


def read_version(path: Path | str) -> CorpusVersion | None:
    """Only the version row, for headers (no records read); CorpusUnavailable when unbuilt."""
    with _reading(Path(path)) as db:
        return _version(dict(db.execute("SELECT k, v FROM meta")))


def unfinished(path: Path | str) -> bool:
    """Whether a build changed this store and did not finish: it runs, or it was stopped."""
    with _reading(Path(path)) as db:
        meta = dict(db.execute("SELECT k, v FROM meta"))
        return bool(meta.get("moved")) or not meta.get("version") and any(
            db.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in _TABLES)


# A scheme citable by a Claim but unknown here would render as a citation and resolve
# to nothing. Asserted at import as well as in a test, because the drift is silent and
# the cost of catching it late is a citation that looks fabricated.
assert CITATION_SCHEMES <= SOURCE_SCHEMES, (
    "corpus.CITATION_SCHEMES has drifted from claim.SOURCE_SCHEMES"
)
