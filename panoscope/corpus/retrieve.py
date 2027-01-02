"""Retrieval over the corpus: a stated ranking, a floor, and three outcomes.

ARCHITECTURE §10.4 sketches *"hybrid score (BM25 + dense, weighted RRF) -> relevance
floor"*. This is the floor and a lexical score only: a linear scan suits a per-study
corpus of hundreds of records, and **gene symbols break embedding search**, so
lexical matching is the anchor. BM25 + RRF is the upgrade path once corpus size or
measured ranking quality justifies it.

**The ranking is stated, not inferred.** Papers with a checked statement on a gene that was
asked about come first. Then a title term is worth :data:`TITLE_WEIGHT`, any other term 1,
each query term counts once, ties break on URI -- all visible on the :class:`Hit`.

**Three outcomes, never two:**

* :attr:`Support.FOUND` -- records cleared the floor, or statements were read.
* :attr:`Support.NONE_FOUND` -- the search ran to its end, what it found was read, and
  nothing turned up. Only this one is thin literature, and only after a full search.
* :attr:`Support.NOT_BUILT` -- not searched, or the search or the reading failed or stopped
  part-way (:attr:`KeyState.gaps` says which). Not a finding at all.

**A hit is topical, never corroboration** (§8.2): :attr:`Retrieval.reads_as` says so.
A score here orders evidence and supplies no value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Iterable

from panoscope.corpus.store import (
    ASKED, CLOSED, LIGHT, LIGHT_PAPERS, OWED, WIDE, Corpus, QueryRun, QueryStatus, SourceRecord, Statement,
)
from panoscope.reference.gene_names import symbol_for
from panoscope.reference.view import _norm
from panoscope.types.trace import Trace, Traced

CLIENT_NEEDS: Final = ("vocab:hgnc", "client:C1", "client:C3", "client:C4")
"""What an imported (gene, cell type) key needs logged to read complete; C0 is required
only for a confirmed release paper, which the import checks (``exchange.import_file``)."""

BUDGET: Final = "P2 passage budget for "
"""The log row of the papers left out because a gene's reading reached its length starts with this."""
YET: Final = {ASKED: "not every paper that was asked for has been read yet", OWED: "not searched wider yet"}
"""How the log rows of work that is still to come are said to a person."""
NEEDS: Final = {"client": CLIENT_NEEDS,         # an imported key logs a line per brief channel
                "full": ("vocab:hgnc", "census", "gate"),
                "light": ("vocab:hgnc", LIGHT + "gate")}
"""The log rows a key needs before "nothing found" can be said, by how it was searched. The
gate row is written last, so a search that stopped part-way has none."""

LIGHT_ONLY: Final = "light search only: titles and abstracts, not full texts"
CLIENT_ONLY: Final = "searched in an AI client outside Panoscope, so what it left out is not known"
"""What an imported key always says: its log is the client's own word, so nothing found in it is never thin literature."""

CLIENT: Final = "client:"

TITLE_WEIGHT: Final = 2
"""A term in the title counts double. The one weight in the ranking, named rather
than inlined so the record can quote it and a tuning change is one edit."""

DEFAULT_FLOOR: Final = 1
"""§10.4's relevance floor: below it the answer is *no support found*. One matched
term is a deliberately low bar -- the floor exists to keep a zero-match record out of
a citation list, not to decide what is interesting."""

DEFAULT_LIMIT: Final = 5

_TOKEN = re.compile(r"[a-z0-9]+")
# ponytail: case-folded alphanumeric tokens, no stemming, so "fibroblasts" misses "fibroblast".
# A gene is also found by its other names, through what its own search let in (``_naming``).


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(text.casefold()))


def type_key(name: str) -> str:
    """One key for the ways one cell type is written: T_Cells, "T cells" and "T cell". The reference lists join by it too."""
    return _norm(name)


def gene_key(name: str) -> str:
    """One key for the names of one gene: what the panel calls it, what a person types and what the log holds."""
    return (symbol_for(name) or name).casefold()


def held_as(uri: str, ledger: dict[str, str]) -> str:
    """The id a paper is held under. A second record of the same paper points to the first."""
    return ledger[uri][9:] if ledger.get(uri, "").startswith("DEDUP_OF:") else uri


class Support(StrEnum):
    FOUND = "found"              # records cleared the floor
    NONE_FOUND = "none_found"    # searched to the end, nothing there -> a finding
    NOT_BUILT = "not_built"      # not searched, or not to the end -> says nothing at all


@dataclass(frozen=True, slots=True)
class Hit:
    """One record and why it ranked where it did. The score is reconstructable.

    ``in_title`` and ``elsewhere`` are kept apart rather than summed into ``score``
    alone, so a reviewer can see that a hit scored 4 on one title term plus two body
    terms rather than on four body terms -- different kinds of relevance that would
    otherwise be the same integer.
    """

    record: SourceRecord
    score: int
    in_title: tuple[str, ...] = ()
    elsewhere: tuple[str, ...] = ()

    @property
    def matched(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.in_title) | set(self.elsewhere)))


@dataclass(frozen=True, slots=True)
class Retrieval:
    """What the corpus had to say about a query, and whether it was asked at all."""

    terms: tuple[str, ...]
    state: Support
    hits: tuple[Hit, ...] = ()
    searched: int = 0            # records actually scanned
    floor: int = DEFAULT_FLOOR
    notes: tuple[str, ...] = ()  # words no hit mentions whose own search never ran to its end

    def __post_init__(self) -> None:
        if (self.state is Support.FOUND) is not bool(self.hits):
            raise ValueError(
                f"hits is non-empty iff state is FOUND (state={self.state!r}, "
                f"{len(self.hits)} hit(s))"
            )
        if self.state is Support.NOT_BUILT and self.searched and not self.notes:
            raise ValueError(
                f"NOT_BUILT means nothing was searched, but searched={self.searched}"
            )
        if self.state is Support.NONE_FOUND and not _only_light(self.notes):
            raise ValueError("a word whose own search never ended is not a word nothing was "
                             f"found for: {self.notes}")

    @property
    def reads_as(self) -> str:
        """The sentence a reviewer sees. Three different sentences, on purpose."""
        q = " ".join(self.terms) or "(no terms)"
        notes = "; ".join(self.notes)
        if self.state is Support.FOUND:
            return (f"{len(self.hits)} of {self.searched} paper(s) collected for this study "
                    f"mention {q} -- topically relevant, not confirmation that it "
                    "holds in this assay" + (f" ({notes})" if notes else ""))
        if self.state is Support.NONE_FOUND or self.notes:
            return (f"{self.searched} paper(s) collected for this study were searched and none "
                    f"mentions {q} (floor {self.floor}) -- "
                    + ("the literature held here is thin on this" if not notes else
                       f"{notes}, so this does not say what the literature holds"
                       if self.state is Support.NONE_FOUND else
                       f"{notes}, so this says nothing either way"))
        return (f"no papers have been collected, so nothing was searched for {q} -- this "
                "says nothing about what the literature holds")


def search(corpus: Corpus, terms: Iterable[str], *,
           floor: int = DEFAULT_FLOOR,
           limit: int = DEFAULT_LIMIT) -> Traced[Retrieval]:
    """Rank the corpus against ``terms``. Deterministic, offline, no LLM call.

    Nothing matched is ``NONE_FOUND`` only when the log shows a finished search for every
    word; a corpus whose every search came back empty *was* built, and only that one is thin
    literature (a finished light search says so in ``notes``, and is not). Otherwise it is
    ``NOT_BUILT``, with ``notes`` saying which word and why.
    """
    t = Trace()
    # ponytail: linear scan, one pass, no index; BM25 + RRF is the upgrade path
    terms = tuple(map(str, terms))
    wanted = tuple(dict.fromkeys(
        w for term in terms for w in _TOKEN.findall(term.casefold())
    ))

    if not (corpus.records or corpus.misses or corpus.queries):
        t.note("corpus:not_built", Support.NOT_BUILT.value,
               because=("the corpus holds no records and no completed lookups",
                        "nothing was searched, so nothing may be concluded"),
               refs=tuple(wanted))
        return t.done(Retrieval(terms=wanted, state=Support.NOT_BUILT, floor=floor))

    scored: list[Hit] = []
    said, let_in = _naming(corpus, terms)
    for rec in corpus.records:
        title = _tokens(rec.title)
        body = _tokens(" ".join((rec.abstract, rec.journal, rec.authors))) | let_in.get(rec.uri, frozenset())
        in_title = tuple(w for w in wanted if w in title)
        elsewhere = tuple(w for w in wanted if w not in title and w in body)
        score = TITLE_WEIGHT * len(in_title) + len(elsewhere)
        if score >= floor and score > 0:
            scored.append(Hit(record=rec, score=score,
                              in_title=in_title, elsewhere=elsewhere))

    scored.sort(key=lambda h: (h.record.uri not in said, -h.score, h.record.uri))
    hits = tuple(scored[:limit])
    notes = _unsearched(corpus, terms, {w for h in scored for w in h.matched})

    if not hits:
        state = Support.NONE_FOUND if _only_light(notes) else Support.NOT_BUILT
        t.note("corpus:no_support" if state is Support.NONE_FOUND else "corpus:not_built",
               state.value,
               because=(f"{len(corpus.records)} record(s) searched, "
                        f"{len(corpus.misses)} completed lookup(s) found nothing",
                        f"no record reached the floor of {floor}", *notes),
               refs=tuple(wanted))
        return t.done(Retrieval(terms=wanted, state=state, notes=notes,
                                searched=len(corpus.records), floor=floor))

    t.note("corpus:support_found", Support.FOUND.value,
           because=(f"{len(scored)} of {len(corpus.records)} record(s) cleared the "
                    f"floor of {floor}; top {len(hits)} returned",
                    "ranking: a checked statement on a gene asked about first, then "
                    f"{TITLE_WEIGHT} per distinct term in the title, 1 elsewhere, ties on uri",
                    "topical relevance only -- never corroboration of a measurement"),
           refs=tuple(h.record.uri for h in hits))
    return t.done(Retrieval(terms=wanted, state=Support.FOUND, hits=hits, notes=notes,
                            searched=len(corpus.records), floor=floor))


def _naming(corpus: Corpus, terms: Iterable[str]) -> tuple[set[str], dict[str, frozenset[str]]]:
    """(papers with a checked statement on a gene in ``terms``, a paper -> the words of the genes it is known to name).

    A paper names a gene when it holds a checked statement on it, or when the gene's own search let it in: that search
    knows every name of the gene and looks in the body of the paper, not only in its title and abstract."""
    words = {gene_key(t): _tokens(t) for t in terms}
    said = {(s.uri, k) for s in corpus.statements if (k := gene_key(s.gene)) in words}
    let_in = {(i, k) for q in corpus.queries if q.channel in ("gate", LIGHT + "gate")
              and (k := gene_key(q.gene)) in words for i in q.ids}
    names: dict[str, frozenset[str]] = {}
    for uri, gene in said | let_in:
        names[uri] = names.get(uri, frozenset()) | words[gene]
    return {uri for uri, _ in said}, names


# --------------------------------------------------------------------------- #
# One (gene, cell type) key
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class KeyState:
    """FOUND / NONE_FOUND / NOT_BUILT for one (gene, cell type) key of the study's tissue.

    ``gaps`` names every search of the key (or of its gene's vocabulary and census) that did
    not run to its end, and the papers found but not read. ``depth`` says how it was searched,
    so a light search that found little never reads like a full one.
    """

    gene: str
    cell_type: str
    state: Support
    statements: tuple[Statement, ...] = ()
    gaps: tuple[str, ...] = ()
    depth: str = ""              # full | light | client; "" when nobody searched for the key

    @property
    def reads_as(self) -> str:
        what = " in ".join(filter(None, (self.gene, self.cell_type or "this tissue")))      # a card on a cell type has no gene
        light = self.depth == "light"
        if self.state is Support.FOUND:
            n = len({s.uri for s in self.statements})
            return (f"{len(self.statements)} statement(s) about {what} from {n} "
                    f"paper(s){', titles and abstracts only' if light else ''}; topically "
                    "relevant, never confirmation in this assay")
        if self.state is Support.NONE_FOUND and light:
            return (f"a light search for {what} found nothing: it read titles and abstracts, "
                    "not full texts, so it does not say what the literature holds")
        if self.state is Support.NONE_FOUND:
            return (f"a full search for {what} ran to its end and found nothing: the "
                    "literature is thin on this")
        if self.gaps:
            return (f"incomplete search for {what} ({'; '.join(self.gaps)}): nothing "
                    "found so far, which says nothing either way")
        return f"no papers were collected for {what}, so they cannot settle this"


def _unread(rows: list[QueryRun], ledger: dict[str, str], prefix: str = "",
            first: int | None = None) -> list[str]:
    """The papers a gene's search put forward (``first`` of them) that no finished read covers.

    A read covers what was known when it was made. A cell type that was first searched for later was not asked about, and
    a full text that came later was not read. A paper that was left out for its species or its tissue is open again once
    a wider search asked for just that."""
    first_asked: dict[str, int] = {}                        # a cell type -> the first search for it
    read: dict[str, int] = {}
    later: dict[str, int] = {}
    wide: set[str] = set()
    for n, q in enumerate(rows):
        if q.channel == prefix + "read":
            read |= dict.fromkeys(q.ids if q.status not in (QueryStatus.FAILED, QueryStatus.TRUNCATED) else (), n)
            continue
        since = (first_asked.setdefault(type_key(q.cell_type), n) if q.cell_type else
                 n if q.channel == "fulltext" and q.status is QueryStatus.OK and not prefix else -1)
        for i in (held_as(u, ledger) for u in q.ids):
            later[i] = max(later.get(i, -1), since)
            wide |= {i} if q.channel.startswith(WIDE) else set()

    def settled(i: str) -> bool:
        d = ledger.get(i, "")
        return d.startswith(CLOSED) and not (i in wide and d.startswith("P1_EXCLUDED:"))
    return [i for q in rows if q.channel == prefix + "gate" for i in q.ids[:first]
            if (i not in read or read[i] < later.get(i, -1)) and not settled(i)]


def left_out(rows: Iterable[QueryRun], ledger: dict[str, str]) -> set[str]:
    """The papers that a gene's reading left out on purpose, for its number or its length. They are a gap, but no work that is
    left: any other unread paper is one that the reading did not get to."""
    return {held_as(i, ledger) for q in rows if q.channel == "read" and q.status is QueryStatus.TRUNCATED for i in q.ids}


def _gaps(rows: list[QueryRun], ledger: dict[str, str], cell: str = "") -> tuple[str, tuple]:
    """(depth, gaps) of one gene's log rows, for one cell type or for all of them."""
    if any(q.channel == "gate" for q in rows):              # Panoscope searched too, and to the end: its own log counts
        rows = [q for q in rows if not q.channel.startswith(CLIENT)]
    own = [q for q in rows if q.cell_type and cell in ("", type_key(q.cell_type))]
    if not own:
        return "", ()
    light = all(q.channel.startswith(LIGHT) for q in own)
    depth = ("light" if light else
             "client" if any(q.channel.startswith(CLIENT) for q in own) else "full")
    rows = [q for q in rows if q.channel.startswith(LIGHT) is light
            or q.channel.startswith("vocab:")]
    gaps = [YET.get(q.channel) or f"{q.channel} {q.status.value}" for q in rows
            if q.status not in (QueryStatus.OK, QueryStatus.NARROWED)
            and not (q.channel.startswith(WIDE) and q.status is QueryStatus.TRUNCATED)]
    gaps += [f"{ch} not run" for ch in NEEDS[depth]        # an unrun census is not thin (§3)
             if not any(q.channel == ch or q.channel.startswith(ch + ":") for q in rows)]
    unread = _unread(rows, ledger, LIGHT if light else "")
    if light and cell:      # an abstract search is one per cell type, and so are its papers
        hits = {held_as(i, ledger) for q in own for i in q.ids}
        unread = [i for i in unread if i in hits]
    gaps += [f"{len(unread)} paper(s) found but not read"] if unread else []
    return depth, (*dict.fromkeys(gaps), *((LIGHT_ONLY,) if light else (CLIENT_ONLY,) if depth == "client" else ()))


def _by_gene(corpus: Corpus, genes: Iterable[str], cell: str = "") -> dict[str, list[QueryRun]]:
    """Each gene's log rows (for ``cell``, or all) under its :func:`gene_key`, reading the log once: it has one row per
    search, so thousands on a large panel."""
    rows: dict[str, list[QueryRun]] = {gene_key(g): [] for g in genes}
    for q in corpus.queries:
        if (got := rows.get(gene_key(q.gene))) is not None and (
                not cell or type_key(q.cell_type) in (cell, "")):
            got.append(q)
    return rows


def key_states(corpus: Corpus, genes: Iterable[str], cell_type: str) -> tuple[KeyState, ...]:
    """One outcome per gene for ``cell_type``. "Nothing found" needs a finished search whose
    papers were all read; anything short of that says nothing."""
    genes, c = tuple(genes), type_key(cell_type)
    rows, ledger = _by_gene(corpus, genes, c), {d.id: d.disposition for d in corpus.ledger}
    said: dict[str, list[Statement]] = {}
    for s in corpus.statements:
        if type_key(s.cell_type) == c:
            said.setdefault(gene_key(s.gene), []).append(s)
    out = []
    for gene in genes:
        depth, gaps = _gaps(rows[gene_key(gene)], ledger, c)
        found = tuple(said.get(gene_key(gene), ())) if depth else ()
        state = (Support.FOUND if found else
                 Support.NONE_FOUND if depth and set(gaps) <= {LIGHT_ONLY} else
                 Support.NOT_BUILT)
        out.append(KeyState(gene, cell_type, state, found, gaps, depth))
    return tuple(out)


def key_state(corpus: Corpus, gene: str, cell_type: str) -> KeyState:
    return key_states(corpus, (gene,), cell_type)[0]


def coverage(corpus: Corpus, genes: Iterable[str], cells: Iterable[str] = ()) -> dict[str, str]:
    """How far each gene got: "full" or "light" once its searches ended and what they put forward was read, "" when it was
    not searched, stopped part-way, or was never searched in one of ``cells``."""
    ledger, out = {d.id: d.disposition for d in corpus.ledger}, {}
    genes, wanted = tuple(genes), set(map(type_key, cells))
    by_gene = _by_gene(corpus, genes)
    for gene in genes:
        rows = by_gene[gene_key(gene)]
        full = any(q.channel == "gate" for q in rows)
        client = not full and any(q.channel.startswith(CLIENT) for q in rows)
        light = not full and not client
        mine = [q for q in rows if q.channel.startswith("vocab:") or q.channel.startswith(LIGHT) is light
                and not (full and q.channel.startswith(CLIENT))]
        asked = {type_key(q.cell_type) for q in mine if q.cell_type}
        if client:              # its log is all there is to go by, so it counts only when every line of it is there and ended
            done = bool(asked) and all(set(_gaps(rows, ledger, c)[1]) <= {CLIENT_ONLY} for c in asked)
        else:
            by_name = any(q.channel == ASKED for q in mine)       # then only its length is a reason to leave a paper out
            out_of_it = left_out((q for q in mine if not by_name or q.query.startswith(BUDGET)), ledger)
            left = (_unread(mine, ledger, LIGHT, LIGHT_PAPERS) if light else
                    [i for i in _unread(mine, ledger) if i not in out_of_it])
            done = (any(q.channel.endswith("gate") for q in mine) and not left
                    and not any(q.status is QueryStatus.FAILED for q in mine))
        out[gene] = "" if not done or wanted - asked else "light" if light else "full"
    return out


def _only_light(notes: Iterable[str]) -> bool:
    """Whether every search the notes are about ended, and the notes only say it was light."""
    return all(n.endswith(f": {LIGHT_ONLY}") for n in notes)


def _unsearched(corpus: Corpus, terms: Iterable[str], matched: set[str]) -> tuple[str, ...]:
    """What the log says about each word no record mentions: nothing when its search ran to its
    end, otherwise why its absence means nothing."""
    missing = [t for t in dict.fromkeys(map(str, terms)) if not _tokens(t) & matched]
    by_gene, ledger = _by_gene(corpus, missing), {d.id: d.disposition for d in corpus.ledger}
    out = []
    for t in missing:
        if rows := by_gene[gene_key(t)]:
            depth, gaps = _gaps(rows, ledger)
            out += [f"{t}: {'; '.join(gaps) or 'not searched to the end'}"] \
                if gaps or not depth else []
        else:                                        # a word without a log of its own, such as a cell type
            word = re.compile(rf"(?<![a-z0-9]){re.escape(t.casefold())}s?(?![a-z0-9])")
            ended = {q.status for q in corpus.queries if word.search(q.query.casefold())}
            if not ended & {QueryStatus.OK, QueryStatus.NARROWED}:
                out.append(f"the search for {t} did not finish" if ended else f"{t} was never searched for")
    return tuple(out)
