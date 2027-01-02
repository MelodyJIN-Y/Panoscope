"""Vocabulary lookups from real sources: HGNC REST (CC0), MeSH and PubMed counts (E-utilities).

harness v2 §3. Identifies as ``tool=panoscope``; ``NCBI_API_KEY`` / ``NCBI_EMAIL`` are
read from the environment only. Rate-limited (3 req/s, 10 with a key) with backoff.
A failed lookup is logged as a FAILED query-log row, never as an empty answer.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Iterator

from panoscope.corpus.store import QueryRun, QueryStatus
from panoscope.corpus.window import _NON_HUMAN, Term, gene_name, gene_terms
from panoscope.reference.sources import SourceUnavailable, cache_dir

EUTILS: Final = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
HGNC: Final = "https://rest.genenames.org/fetch/"
_HEADERS: Final = {"User-Agent": "panoscope (corpus vocabulary)", "Accept": "application/json"}
_lock = threading.Lock()
_last: dict[str, float] = {}         # when each source was last asked
_until = threading.local()


@contextmanager
def until(end: float) -> Iterator[None]:
    """No request of this thread goes on past ``end`` (time.monotonic): a silent source cannot hold a build up."""
    was, _until.end = getattr(_until, "end", float("inf")), end
    try:
        yield
    finally:
        _until.end = was


class Refused(SourceUnavailable):
    """The source answered, and will not run this query: it is too long, or more than it can handle."""


class NotThere(SourceUnavailable):
    """The source answered that it holds no such thing, so asking again later changes nothing."""


def _get(url: str, params: dict[str, str], *, retries: int = 4, raw: bool = False) -> Any:
    """GET a JSON endpoint (or text when ``raw``) under the shared rate limit;
    SourceUnavailable after retries."""
    if url.startswith(EUTILS):
        params = {"tool": "panoscope", "retmode": "json", **params}
        for env, key in (("NCBI_API_KEY", "api_key"), ("NCBI_EMAIL", "email")):
            if os.getenv(env):
                params[key] = os.environ[env]
    host = urllib.parse.urlsplit(url).netloc
    # A little under the allowed rate: answers to 10 a second came back as "too many" when they bunched up on the way.
    gap = 0.4 if url.startswith(EUTILS) and not os.getenv("NCBI_API_KEY") else 0.125
    post = url.endswith(("searchPOST", "esearch.fcgi"))     # both refuse a long search in the address (414)
    full = url if post else url + ("?" + urllib.parse.urlencode(params) if params else "")
    data = urllib.parse.urlencode(params).encode() if post else None
    err: Exception | None = None
    end = getattr(_until, "end", float("inf"))
    for attempt in range(retries):
        if time.monotonic() >= end:
            raise SourceUnavailable(f"{url}: the time is up ({err})")
        with _lock:
            now = time.monotonic()
            _last[host] = turn = max(now, _last.get(host, 0.0) + gap)
        time.sleep(turn - now)
        try:
            # Europe PMC answers 406 to an XML endpoint asked for JSON.
            req = urllib.request.Request(full, data=data, headers={**_HEADERS, "Accept": "*/*"}
                                         if raw else _HEADERS)
            with urllib.request.urlopen(req, timeout=max(1, min(60 if raw else 30, end - time.monotonic()))) as resp:  # noqa: S310
                body = resp.read().decode("utf-8")
                return body if raw else json.loads(body)
        except urllib.error.HTTPError as exc:
            err = exc
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            err = exc
        time.sleep(max(0, min(2 ** attempt, end - time.monotonic())))
    code = err.code if isinstance(err, urllib.error.HTTPError) else 0
    raise (Refused if code in (400, 413, 414, 500) else NotThere if code in (404, 410) else
           SourceUnavailable)(f"{url}: {err}")


def hgnc(symbol: str) -> dict[str, Any] | None:
    """The HGNC record for a symbol (approved, else previous), cached; None if HGNC has none."""
    if not gene_name(symbol):       # it names a cache file and goes to HGNC
        raise SourceUnavailable(f"hgnc: {symbol!r} is not a gene symbol")
    path: Path = cache_dir("hgnc", "rest", redistributable=True) / f"{symbol}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")) or None
    doc = None
    for field in ("symbol", "prev_symbol"):
        docs = _get(f"{HGNC}{field}/{urllib.parse.quote(symbol)}", {}) \
            .get("response", {}).get("docs", [])
        if len(docs) == 1:
            doc = docs[0]
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc or {}, sort_keys=True), encoding="utf-8")
    return doc


def mesh_terms(term: str, *, heading: bool = False) -> tuple[str, ...]:
    """Entry terms of the MeSH records naming ``term`` as a word; non-human SCRs skipped.
    ``heading``: only the heading ``term`` maps to ("breast cancer" -> Breast Neoplasms), not
    every record whose notes say it (live 2026-11-08: NCOA3, BRCA1, megestrol)."""
    q = f'"{term}"[mh]' if heading else f'"{term}"'
    ids = _get(EUTILS + "esearch.fcgi", {"db": "mesh", "term": q}) \
        .get("esearchresult", {}).get("idlist", [])
    if not ids:
        return ()
    res = _get(EUTILS + "esummary.fcgi", {"db": "mesh", "id": ",".join(ids[:5])}) \
        .get("result", {})
    # Live shape (2026-11-08): "CXCL13" is no record's exact entry term; it appears as
    # "CXCL13 Chemokine", "CXCL13 protein, human" and "Cxcl13 protein, mouse".
    word = re.compile(rf"\b{re.escape(term)}\b", re.I)
    out: list[str] = []
    for uid in res.get("uids", []):
        entry = [str(t) for t in res.get(uid, {}).get("ds_meshterms", [])]
        if any(word.search(t) for t in entry) and not any(_NON_HUMAN.search(t) for t in entry):
            out += entry
    return tuple(dict.fromkeys(out))


def count(query: str) -> int:
    """PubMed hit count for an exact query string."""
    return int(_get(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": query,
                                             "rettype": "count"})["esearchresult"]["count"])


def vocabulary(symbol: str, tissue_terms: tuple[str, ...] = ()
               ) -> tuple[tuple[Term, ...], tuple[QueryRun, ...]]:
    """A gene's aliases plus its census, how many papers of this tissue name any of them; without
    tissue terms no census, which only a full search needs.

    A failed HGNC or MeSH lookup and a failed count are FAILED rows, which keep the
    gene's search incomplete (never thin) downstream.
    """
    runs: list[QueryRun] = []

    def failed(query: str, channel: str) -> None:
        runs.append(QueryRun(query=query, channel=channel, gene=symbol,
                             status=QueryStatus.FAILED))

    try:
        h = hgnc(symbol)
        runs.append(QueryRun(query=f"{HGNC}symbol/{symbol}", channel="vocab:hgnc",
                             gene=symbol, total=int(h is not None),
                             retrieved=int(h is not None)))
    except SourceUnavailable:
        h = None
        failed(f"{HGNC}symbol/{symbol}", "vocab:hgnc")
    mesh: tuple[str, ...] = ()
    try:
        mesh = mesh_terms(symbol)
        runs.append(QueryRun(query=f'"{symbol}"', channel="vocab:mesh", gene=symbol,
                             total=len(mesh), retrieved=len(mesh)))
    except SourceUnavailable:
        failed(f'"{symbol}"', "vocab:mesh")
    terms = gene_terms(symbol, h, mesh)
    block = " OR ".join(f'"{t}"[tiab]' for t in tissue_terms)
    if block:
        q = '(' + " OR ".join(f'"{t.text}"[tiab]' for t in terms) + f") AND ({block})"
        try:
            runs.append(QueryRun(query=q, channel="census", gene=symbol, total=count(q)))
        except SourceUnavailable:
            failed(q, "census")
    return terms, tuple(runs)
