"""The light depth: one abstract search for all cell types, one paper a request, and many
requests at a time on one corpus.

The Anthropic API is an in-memory server behind the real SDK, so every call has the SDK's own
request and response shapes. HGNC, MeSH, PubMed and Europe PMC are in memory too. Papers and
identifiers are synthetic. Nothing is fetched and nothing is paid for.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date

import anthropic
import pytest

from panoscope.corpus import build as B
from panoscope.corpus import cards
from panoscope.corpus import channels as C
from panoscope.corpus import light as L
from panoscope.corpus import read as R
from panoscope.corpus.exchange import import_file
from panoscope.corpus.retrieve import LIGHT_ONLY, Support, coverage, key_state, search
from panoscope.corpus.store import (
    LIGHT, LIGHT_PAPERS, CorpusUnavailable, QueryStatus, corpus_path, load,
)
from panoscope.data.study import Study
from tests.conftest import DEMO_ID
from tests.test_corpus_read import _ctx

# The HTTP library the installed SDK was built on (httpx, or httpx2 from 1.x).
httpx = sys.modules[anthropic.DefaultHttpxClient.__mro__[2].__module__.partition(".")[0]]
TODAY = date(2026, 12, 24)
GENES = ("KRT14", "POSTN", "SFRP4")
PAPERS = {
    "9000001": ("Stromal genes", "POSTN marks fibroblasts in human breast tissue samples. "
                "SFRP4 was detected in fibroblasts of human breast tissue samples."),
    "9000002": ("Basal genes", "KRT14 marks basal cells in human breast tissue samples. "
                "Basal cells of human breast tissue samples lacked POSTN."),
}
CLAIMS = {          # what an honest reader finds: (gene, span) -> (cell type, relation)
    ("POSTN", "POSTN marks fibroblasts in human breast tissue samples."): ("Fibroblasts", "MARKS"),
    ("SFRP4", "SFRP4 was detected in fibroblasts of human breast tissue samples."):
        ("Fibroblasts", "EXPRESSED_IN"),
    ("KRT14", "KRT14 marks basal cells in human breast tissue samples."):
        ("Myoepithelial", "MARKS"),
    ("POSTN", "Basal cells of human breast tissue samples lacked POSTN."):
        ("Myoepithelial", "NOT_EXPRESSED_IN"),
}


class Net:
    """HGNC, MeSH, PubMed and Europe PMC in memory; every request is kept in ``asked``."""

    def __init__(self, papers=PAPERS):
        self.papers, self.asked = dict(papers), []

    def body(self, pmid):
        """The paper's open full text as JATS; "" for a paper that has none."""
        return ""

    def texts(self, ids):
        """PubMed Central's answer: each paper under its own number."""
        return "<pmc-articleset>" + "".join(
            self.body(i).replace("<article>", f'<article><front><article-meta><article-id pub-id-type="pmcid">PMC{i}</article-id>'
                                 "</article-meta></front>") for i in ids.split(",")) + "</pmc-articleset>"

    def __call__(self, url, params, *, retries=3, raw=False):
        self.asked.append(f"{url} {json.dumps(params)}")
        if raw:
            return self.texts(params["id"])
        if "genenames" in url:
            return {"response": {"docs": [{"symbol": url.rsplit("/", 1)[1]}]}}
        if params.get("db") == "mesh":
            return {"esearchresult": {"idlist": []}, "result": {"uids": []}}
        q = params.get("term") or params["query"]
        ids = re.findall(r"EXT_ID:(\d+)", q) or [
            i for i, (t, a) in self.papers.items() if self._names(f"{t} {a}", q)]
        if "eutils" in url:
            return {"esearchresult": {"count": str(len(ids)),
                                      "idlist": ids[:int(params.get("retmax", 0))]}}
        return {"hitCount": len(ids), "nextCursorMark": "*", "resultList": {"result": [
            {"id": i, "source": "MED", "pmid": i, "title": self.papers[i][0],
             "abstractText": self.papers[i][1], "pubTypeList": {"pubType": ["Journal Article"]},
             "firstPublicationDate": f"2026-01-{int(i) % 28 + 1:02}",
             **({"isOpenAccess": "Y", "pmcid": f"PMC{i}"} if self.body(i) else {})}
            for i in ids if i in self.papers]}}

    @staticmethod
    def _names(text, q):
        """A paper answers a query when it names one of its genes and one of its cell types."""
        return (any(f'"{g}"' in q and g in text for g in GENES)
                and any(c in q.casefold() and c in text.casefold()
                        for c in ("fibroblast", "basal cell")))


def reading(params, claims=CLAIMS):
    """An honest reader's answer to any of the three questions: the claims the text holds."""
    system, user = params["system"], params["messages"][0]["content"]
    tissue = "human breast tissue" if "human breast tissue" in user else None

    def said(gene, text):
        return [{"span": span, "cell_type": c, "relation": rel, "comparator": None}
                for (g, span), (c, rel) in claims.items() if g == gene and span in text]

    if system == R.P1:
        return json.dumps({**dict.fromkeys(R.SETTING_FIELDS), "tissue": tissue,
                           "paper_kind": "primary_biology", "exclude": None})
    if system == R.P2:
        gene = re.match(r"GENE ([^;]+);", user).group(1)
        ids = re.search(r"SENTENCES TO ACCOUNT FOR: (.*)$", user).group(1).split(", ")
        return json.dumps({
            "statements": [{**s, "passage": "A"} for s in said(gene, user)],
            "accounted": [{"sentence_id": i, "statements": "no_claim"} for i in ids if i]})
    papers = []
    for block in user.split("\n\nPAPER ")[1:]:
        n, genes = re.match(r"(\d+) \(genes: (.*?)\)", block).groups()
        papers.append({"paper": int(n), "setting": {**dict.fromkeys(L.FIELDS), "tissue": tissue},
                       "genes": [{"gene": g, "statements": said(g, block)}
                                 for g in genes.split(", ")]})
    return json.dumps({"papers": papers})


class API:
    """Anthropic's Messages endpoint in memory, reached through the real SDK.

    ``answer(params)`` gives the answer's text, or (text, stop reason), or "errored". ``usage`` is the (input,
    output) tokens of every answer, or a function of its request.
    """

    def __init__(self, answer=reading, usage=(1000, 200)):
        self.answer, self.usage = answer, usage
        self.direct: list[dict] = []
        self.client = anthropic.Anthropic(
            api_key="sk-test-not-a-key", http_client=anthropic.DefaultHttpxClient(
                transport=httpx.MockTransport(self)))

    @property
    def requests(self):
        """Those that ask about titles and abstracts."""
        return [r for r in self.direct if r["system"] == L.SYSTEM]

    def _message(self, params):
        got = self.answer(params)
        text, stop = got if isinstance(got, tuple) else (got, "end_turn")
        used = self.usage(params) if callable(self.usage) else self.usage
        return {"id": "msg_1", "type": "message", "role": "assistant", "model": params["model"],
                "content": [{"type": "thinking", "thinking": "", "signature": "x"},
                            {"type": "text", "text": text}],
                "stop_reason": stop, "stop_sequence": None,
                "usage": {"input_tokens": used[0], "output_tokens": used[1]}}

    def __call__(self, req):
        self.direct.append(json.loads(req.content))
        if self.answer(self.direct[-1]) == "errored":
            return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "x"}})
        return httpx.Response(200, json=self._message(self.direct[-1]))


@pytest.fixture
def net(monkeypatch):
    """The demo study with three synthetic genes on its panel, all of them light."""
    net = Net()
    monkeypatch.setattr(C, "_get", net)
    monkeypatch.setattr(B.vocab, "_get", net)
    monkeypatch.setattr(B, "context_for", lambda study: _ctx(study=study.id))
    monkeypatch.setattr(B, "_context", B.context_for)
    monkeypatch.setattr(B, "scope", lambda study, types: ())
    monkeypatch.setattr(B, "panel", lambda study: GENES)
    return net


def _build(api, **kw):
    receipt, lines = R.Receipt(), []
    corpus = B.build(Study.open(DEMO_ID), today=TODAY, receipt=receipt, client=api.client,
                     progress=lambda i, n, line: lines.append(line), **kw)
    return corpus, receipt, lines


def _said(corpus):
    return sorted((s.gene, s.cell_type, s.predicate) for s in corpus.statements)


ALL_SAID = sorted((g, c, rel) for (g, _), (c, rel) in CLAIMS.items())
PRICE = (1000 * 2 + 200 * 10) / 1e6             # one request at the fake's token count


# --------------------------------------------------------------------------- #
# What is searched and asked
# --------------------------------------------------------------------------- #
def test_a_light_gene_costs_one_abstract_search_for_all_cell_types_and_no_full_text(net):
    net.papers.update({str(9000100 + i): (f"Paper {i}", "SFRP4 in fibroblasts." if i % 2 else
                                          "SFRP4 was measured. Many fibroblasts were seen.")
                       for i in range(14)})
    corpus, _, _ = _build(API())
    rows = [q for q in corpus.queries if q.gene == "SFRP4"]
    assert {q.channel for q in rows} == {"vocab:hgnc", "vocab:mesh", "light:C1", "light:meta",
                                         "light:gate", "light:read"}
    fib, myo = (next(q for q in rows if q.channel == "light:C1" and q.cell_type == c)
                for c in ("Fibroblasts", "Myoepithelial"))
    assert (fib.total, fib.retrieved, fib.status) == (15, LIGHT_PAPERS, QueryStatus.TRUNCATED)
    assert myo.total == 0
    assert not any("efetch" in a or "census" in a for a in net.asked)
    asked = [a for a in net.asked if "esearch" in a and '"db": "pubmed"' in a]
    assert len(asked) == len(GENES) and "fibroblast" in asked[0] and "basal cell" in asked[0]


def test_when_papers_are_left_out_of_the_one_search_no_cell_type_reads_as_nothing_found(net, monkeypatch):
    monkeypatch.setattr(C, "CAP", 1)                        # POSTN has two papers
    corpus, _, _ = _build(API())
    assert {q.status for q in corpus.queries if (q.gene, q.channel) == ("POSTN", "light:C1")} == {QueryStatus.TRUNCATED}
    assert Support.NONE_FOUND not in {key_state(corpus, "POSTN", c).state for c in ("Fibroblasts", "Myoepithelial")}


def test_when_one_search_is_too_long_for_all_cell_types_each_has_its_own(net, monkeypatch):
    def ask(url, params, **kw):
        q = params.get("term", "")
        if "fibroblast" in q and "basal cell" in q:
            raise C.Refused(q)
        return net(url, params, **kw)
    monkeypatch.setattr(C, "_get", ask)
    corpus, _, _ = _build(API())
    assert _said(corpus) == ALL_SAID and coverage(corpus, GENES) == dict.fromkeys(GENES, "light")


def test_a_paper_whose_abstract_names_no_cell_type_counts_for_every_one(net, monkeypatch):
    """PubMed also looks in a paper's keywords, which are not held: it found the paper, so it may be about any of them."""
    net.papers = {"9000400": ("Stroma", "SFRP4 in human breast tissue.")}
    monkeypatch.setattr(Net, "_names", staticmethod(lambda text, q: "SFRP4" in q))
    corpus, _, _ = _build(API())
    assert {q.cell_type: q.ids for q in corpus.queries if (q.gene, q.channel) == ("SFRP4", "light:C1")} == {
        "Fibroblasts": ("pmid:9000400",), "Myoepithelial": ("pmid:9000400",)}


def test_a_gene_whose_panel_name_is_an_old_one_is_read_too(net, monkeypatch):
    """C15orf48 is called COXFA4L3 today. The log is kept under today's name, so it has to be looked up under it."""
    monkeypatch.setattr(B, "panel", lambda study: (*GENES, "C15orf48"))
    corpus, _, _ = _build(API())
    assert "C15orf48" in {q.gene for q in corpus.queries} and _said(corpus) == ALL_SAID


def test_a_paper_past_one_genes_five_is_a_gap_for_it_and_still_read_for_another(net):
    net.papers = {**{str(9000200 + i): ("Stroma", "POSTN in fibroblasts.") for i in range(8)},
                  **{str(9000300 + i): ("Basal", "POSTN and SFRP4 in basal cells.")
                     for i in range(4)}}
    corpus, _, _ = _build(API())
    read = [q.gene for q in corpus.queries if q.channel == "light:read"]
    assert (read.count("POSTN"), read.count("SFRP4")) == (LIGHT_PAPERS, 4)
    gaps = {g for c in ("Fibroblasts", "Myoepithelial")
            for g in key_state(corpus, "POSTN", c).gaps if "not read" in g}
    assert gaps and key_state(corpus, "SFRP4", "Myoepithelial").gaps == (LIGHT_ONLY,)


def test_a_papers_genes_share_a_request_and_every_statement_records_the_light_depth(net):
    api = API()
    corpus, receipt, _ = _build(api)
    assert len(api.requests) == len(api.direct) == 2                     # one a paper
    text = next(t for r in api.requests if "Stromal genes" in (t := r["messages"][0]["content"]))
    assert "genes: POSTN, SFRP4" in text and "9000001" not in text       # no identifier is shown
    assert _said(corpus) == ALL_SAID and {s.depth for s in corpus.statements} == {"light"}
    assert {s.rung for s in corpus.statements} == {"W0*"}               # graded as a full read's
    assert coverage(corpus, GENES) == dict.fromkeys(GENES, "light")
    assert corpus.version.genes == (("full", 0), ("light", 3), ("not searched", 0))
    assert "[LIGHT_SEARCH]" in cards.cite(corpus.statements[0])
    assert corpus.unclosed == () and receipt.calls == 2
    assert load(corpus_path(DEMO_ID)) == corpus


def test_a_light_quote_is_checked_against_the_one_paper_and_gene_it_was_given_for(net, caplog):
    real = ("POSTN", "POSTN marks fibroblasts in human breast tissue samples.")
    elsewhere = "KRT14 marks basal cells in human breast tissue samples."

    def answer(params):
        got = json.loads(reading(params, {real: ("Fibroblasts", "MARKS")}))
        stromal = next(p for p in got["papers"] if len(p["genes"]) == 2
                       and {g["gene"] for g in p["genes"]} == {"SFRP4", "POSTN"})
        other = next(g for g in stromal["genes"] if g["gene"] == "SFRP4")["statements"]
        other += [{"span": span, "cell_type": c, "relation": "MARKS", "comparator": None}
                for span, c in ((real[1], "Fibroblasts"),                  # another gene's
                                (elsewhere, "Myoepithelial"),              # another paper's
                                ("SFRP4 marks fibroblasts in human breast tissue samples.",
                                 "Fibroblasts"))]                          # nobody's words
        stromal["setting"]["disease"] = "invasive carcinoma"               # not in the abstract
        return json.dumps(got)

    corpus, receipt, _ = _build(API(answer))
    assert _said(corpus) == [("POSTN", "Fibroblasts", "MARKS")] and receipt.rejected == 4
    assert {s.field for s in corpus.settings} == {"tissue"}
    assert caplog.text.count("light statement rejected") == 3
    # something was claimed and could not be kept: that is not "nothing found"
    other = key_state(corpus, "SFRP4", "Fibroblasts")
    assert other.state is Support.NOT_BUILT and "light:read degraded" in other.gaps


def test_a_paper_or_gene_the_answer_leaves_out_is_a_failed_read(net):
    def answer(params):
        got = json.loads(reading(params))
        if "Basal genes" in params["messages"][0]["content"]:
            got["papers"] = []
        else:
            got["papers"][0]["genes"] = got["papers"][0]["genes"][:1]
        return json.dumps(got)

    corpus, _, _ = _build(API(answer))
    rows = [q for q in corpus.queries if q.channel == LIGHT + "read"]
    assert len(rows) == 4 and sum(q.status is QueryStatus.FAILED for q in rows) == 3
    again, _, _ = _build(API(), resume=True)
    assert _said(again) == ALL_SAID


def test_an_answer_of_the_wrong_shape_is_a_failed_read(net):
    corpus, _, _ = _build(API(lambda p: json.dumps({"papers": [
        {"paper": 1, "setting": None, "genes": [{"gene": "POSTN", "statements": "none"}]},
        {"paper": 2, "genes": ["KRT14"]}]})))
    assert corpus.statements == ()
    assert set(coverage(corpus, GENES).values()) == {""}


# --------------------------------------------------------------------------- #
# The three outcomes, and the two depths' words
# --------------------------------------------------------------------------- #
@pytest.mark.req("SKC-R6-01", "ARCH-8.2-03")
def test_a_light_search_that_found_nothing_never_speaks_for_the_literature(net):
    corpus, _, _ = _build(API())
    empty = key_state(corpus, "SFRP4", "Myoepithelial")
    assert (empty.state, empty.depth, empty.gaps) == (Support.NONE_FOUND, "light", (LIGHT_ONLY,))
    assert "found nothing" in empty.reads_as and "titles and abstracts" in empty.reads_as
    assert not re.search(r"\bthin\b", empty.reads_as)

    full, _, _ = _build(API(), genes=("SFRP4",))              # the same question, asked in full
    empty = key_state(full, "SFRP4", "Myoepithelial")
    assert (empty.state, empty.depth, empty.gaps) == (Support.NONE_FOUND, "full", ())
    assert "the literature is thin on this" in empty.reads_as

    net.papers.clear()                                      # and the corpus's other reader
    silent = search(_build(API())[0], ["SFRP4"]).value
    assert silent.state is Support.NONE_FOUND and "titles and abstracts" in silent.reads_as
    assert not re.search(r"\bthin\b", silent.reads_as)


def test_light_papers_that_were_found_but_not_read_are_not_nothing_found(net):
    """The pair most easily confused: neither key holds a statement and nothing failed."""
    corpus, _, _ = _build(API(), limit_usd=0.001)           # too little for even one request
    unread, empty = (key_state(corpus, "SFRP4", c) for c in ("Fibroblasts", "Myoepithelial"))
    assert unread.state is Support.NOT_BUILT and "1 paper(s) found but not read" in unread.gaps
    assert empty.state is Support.NONE_FOUND
    never = key_state(corpus, "ACTA2", "Fibroblasts")
    assert never.state is Support.NOT_BUILT and "cannot settle" in never.reads_as
    assert "SFRP9 was never searched for" in search(corpus, ["SFRP9", "KRT14"]).value.reads_as


def test_a_cell_types_card_is_only_as_complete_and_as_deep_as_its_genes(net):
    corpus, _, _ = _build(API(lambda p: reading(p, {})))        # read, and nothing stated
    card = cards.cell_type_card(corpus, "Fibroblasts")
    assert card.state.state is Support.NONE_FOUND and card.state.depth == "light"
    assert not re.search(r"\bthin\b", card.headline)
    corpus, _, _ = _build(API(lambda p: "errored"))
    card = cards.cell_type_card(corpus, "Fibroblasts")
    assert card.state.state is Support.NOT_BUILT and "incomplete search" in card.headline


def test_a_top_up_reads_a_light_gene_in_full_and_replaces_what_the_light_read_said(net):
    light, _, _ = _build(API())
    api = API()
    corpus, _, _ = _build(api, genes=("POSTN",))
    assert api.direct and api.requests == []
    assert {(s.gene, s.depth) for s in corpus.statements} == {
        ("POSTN", "full"), ("SFRP4", "light"), ("KRT14", "light")}
    assert _said(corpus) == _said(light)
    assert corpus.version.genes == (("full", 1), ("light", 2), ("not searched", 0))
    kept = corpus_path(DEMO_ID).parent / "versions"
    assert load(kept / f"{light.version.content_hash}.sqlite") == light      # still readable


# --------------------------------------------------------------------------- #
# What was paid for
# --------------------------------------------------------------------------- #
def _spent():
    rows = (corpus_path(DEMO_ID).parent / "spend.jsonl").read_text().splitlines()
    return sum(json.loads(r).get("usd") or 0 for r in rows)


def test_two_builds_of_one_corpus_never_run_at_once(net):
    """Each would delete the rows it did not write itself, and ask the same questions."""
    api, lines = API(), []

    def meanwhile(i, n, line):
        lines.append(line)
        with pytest.raises(CorpusUnavailable, match="is running"):
            _build(api, resume=True)
        with pytest.raises(CorpusUnavailable, match="is running"):
            import_file(Study.open(DEMO_ID), "corpus.jsonl", today=TODAY)

    corpus = B.build(Study.open(DEMO_ID), today=TODAY, receipt=R.Receipt(), client=api.client,
                     progress=meanwhile)
    assert lines and len(api.requests) == 2 and _said(corpus) == ALL_SAID
    _build(api, resume=True)                                # free again once the first has ended


@pytest.mark.parametrize("bad, billed", [
    ("errored", 1), (("", "refusal"), 2), (('{"papers": [', "max_tokens"), 2),
    ((json.dumps({"papers": []}), "schema_enforcement_failed"), 2), ("not json", 2)])
def test_one_failed_request_loses_only_its_own_papers_and_is_not_an_empty_answer(
        net, bad, billed):
    api = API(lambda p: bad if "Basal genes" in p["messages"][0]["content"] else reading(p))
    corpus, receipt, _ = _build(api)
    assert len(api.requests) == 2                           # and not asked twice in one run
    assert _said(corpus) == [s for s in ALL_SAID if s[1] == "Fibroblasts"]
    assert receipt.calls == billed and _spent() == pytest.approx(PRICE * billed)
    key = key_state(corpus, "KRT14", "Myoepithelial")
    assert key.state is Support.NOT_BUILT and "light:read failed" in key.gaps
    api.answer = reading
    corpus, _, _ = _build(api, resume=True)
    assert len(api.requests) == 3 and _said(corpus) == ALL_SAID
