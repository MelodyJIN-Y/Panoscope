"""What a corpus build sends and what it costs: the words that may leave the machine, the shape
current Claude models accept, the spending limit, and the price of each depth.

The same in-memory world as ``test_corpus_light``: nothing is fetched and nothing is paid for.
"""

from __future__ import annotations

import json
import re

import pytest

from panoscope.agents.guard import Guard
from panoscope.corpus import build as B
from panoscope.corpus import channels as C
from panoscope.corpus import light as L
from panoscope.corpus import read as R
from panoscope.corpus.retrieve import Support, coverage, key_state
from panoscope.corpus.store import CorpusUnavailable, QueryStatus, corpus_path, load
from panoscope.corpus.window import CellTypeEntry
from panoscope.data import study as S
from panoscope.data.study import Study
from tests.conftest import DEMO_ID
from tests.test_corpus_light import (  # noqa: F401 - ``net`` is a fixture
    httpx,
    ALL_SAID, API, GENES, PRICE, TODAY, Net, _build, _said, _spent, net, reading,
)
from tests.test_corpus_read import _ctx

CONTEXT_FOR, CONTEXT = B.context_for, B._context      # the real ones, which the ``net`` fixture replaces
NOTE = "ZZPRIVATE"                      # typed into every field of the study below


def _in_full(monkeypatch, *genes):
    monkeypatch.setattr(B, "scope", lambda study, types: genes)


# --------------------------------------------------------------------------- #
# What may leave the machine
# --------------------------------------------------------------------------- #
@pytest.fixture
def typed(net, monkeypatch):  # noqa: F811
    """The demo study as a biologist could have filled it in, with private words everywhere."""
    real = dict(Study.open(DEMO_ID).manifest)
    monkeypatch.setattr(S, "_manifest", lambda study: {
        **real, "tissue": f"left breast, {NOTE} biopsy", "tissue_label": "breast",
        "samples": [f"{NOTE}-1", "Smith_2024"], "disease_state": "ductal carcinoma",
        "disease_subtype": f"{NOTE} subtype", "disease_stage": f"{NOTE} stage",
        "disease_treatment": f"{NOTE} drug",
        "background": {"hypotheses": [{"value": f"{NOTE} thinks POSTN drives it"}],
                       "papers_of_interest": [{"value": f"pmid:{NOTE}"}]}})
    monkeypatch.setattr(S, "_unit_labels", lambda study: {
        "c1": {"cell_type": f"{NOTE}? ask Anna, 2nd biopsy"},
        "c2": {"cell_type": "Smith_2024 cells"}, "c3": {"cell_type": "Fibroblasts"}})
    monkeypatch.setattr(B, "context_for", CONTEXT_FOR)
    monkeypatch.setattr(B, "_context", CONTEXT)
    monkeypatch.setattr(B, "panel", lambda study: (*GENES, f"{NOTE} probe"))
    _in_full(monkeypatch, "POSTN")
    return net


def test_no_study_name_sample_name_or_typed_words_leave_the_machine(typed):
    api = API()
    corpus, _, _ = _build(api)
    asked = " ".join(typed.asked)
    assert all(word in asked for word in ("breast", "ductal carcinoma", "Fibroblasts", "POSTN"))
    assert api.direct and api.requests                  # both depths asked the model too
    for sent in (*typed.asked, *map(json.dumps, (*api.direct, *api.requests))):
        for private in (NOTE, DEMO_ID, "Smith", "Anna", "left breast"):
            assert private.casefold() not in sent.casefold(), private
    # what was held back was not searched, and says so
    label = f"{NOTE}? ask Anna, 2nd biopsy"
    assert "cannot settle" in key_state(corpus, "POSTN", label).reads_as
    assert key_state(corpus, f"{NOTE} probe", "Fibroblasts").state is Support.NOT_BUILT
    assert dict(corpus.version.genes)["not searched"] == 1


def test_a_tissue_only_described_in_prose_stops_the_build_before_it_searches(typed, monkeypatch):
    said = Study.open(DEMO_ID).manifest
    monkeypatch.setattr(S, "_manifest", lambda study: {
        **said, "tissue_label": "", "tissue": "left breast, from Anna's 2nd biopsy",
        "disease_state": f"{NOTE}? see the letter"})
    with pytest.raises(CorpusUnavailable, match="UBERON"):
        _build(API())
    assert typed.asked == []            # the disease was not looked up either


@pytest.mark.req("CLAUDE-AG-01")
@pytest.mark.parametrize("depth", ["light", "full"])
def test_the_guard_reads_the_studys_own_words_before_any_are_sent_and_not_the_papers(net, monkeypatch, depth):  # noqa: F811
    """At both depths. The reader of papers was the one that sent its requests without the guard."""
    _in_full(monkeypatch, *(GENES if depth == "full" else ()))
    monkeypatch.setattr(B, "_context", lambda study: _ctx(study=study.id))
    title, abstract = net.papers["9000001"]
    net.papers["9000001"] = (title, f"{abstract} Code is in /home/lab/run/x.csv, and the spot at x=847.26 is shown.")
    corpus, _, _ = _build(api := API(), depth=depth)
    assert corpus.statements and "/home/lab/run/x.csv" in json.dumps(api.direct)

    before, cell = len(net.asked), "AAACCTGAGAAACCAT-1"         # a count table read the wrong way round has cells for genes
    typed = CellTypeEntry("Fibroblasts", None, (("cells of jane@lab.org", "lab"),))
    for said, words, genes in (("the cell type name 'cells of jane@lab.org' holds an email address", dict(cell_types=(typed,)), GENES),
                               (f"the tissue name 'breast {cell}' holds a cell ID", dict(tissue=f"breast {cell}"), GENES),
                               (f"the disease name '{cell}' holds a cell ID", dict(disease_state=cell), GENES),
                               (f"the gene name '{cell}' holds a cell ID", {}, (*GENES, cell))):
        monkeypatch.setattr(B, "_context", lambda study, words=words: _ctx(study=study.id, **words))
        monkeypatch.setattr(B, "panel", lambda study, genes=genes: genes)
        with pytest.raises(CorpusUnavailable, match=re.escape(said)):
            _build(api := API(), depth=depth)
        assert (len(net.asked), api.direct) == (before, []), said
    assert load(corpus_path(DEMO_ID)) == corpus                 # and the papers held are kept


def test_a_cell_type_from_a_public_list_goes_out_though_a_sample_is_called_the_same(net, monkeypatch):  # noqa: F811
    """Sorted cells: the sample is "Fibroblasts". Nobody could change the name in the public list."""
    said = {**Study.open(DEMO_ID).manifest, "samples": ["Fibroblasts"]}
    monkeypatch.setattr(S, "_manifest", lambda study: said)
    for public in (True, False):
        e = CellTypeEntry("Fibroblasts", None, (("fibroblast", "lab"),), listed=public)
        monkeypatch.setattr(B, "_context", lambda study, e=e: _ctx(study=study.id, cell_types=(e,)))
        if public:
            assert _build(API())[0].statements
        else:
            with pytest.raises(CorpusUnavailable, match="'Fibroblasts' holds a study, sample or patient name"):
                _build(API())


def test_a_gene_goes_out_though_a_donor_is_called_the_same(net, monkeypatch):  # noqa: F811
    """Tina Sell, and the gene SELL. A name in the gene list that is no gene stays here."""
    monkeypatch.setattr(Guard, "for_study", classmethod(lambda cls, study, tables=None: cls(frozenset({GENES[0], "Okafor"}))))
    assert _build(API())[0].statements
    monkeypatch.setattr(B, "panel", lambda study: (*GENES, "Okafor"))
    with pytest.raises(CorpusUnavailable, match="the gene name 'Okafor' holds a study, sample or patient name"):
        _build(API())


@pytest.mark.parametrize("gene", [f"{NOTE} says look here", DEMO_ID, 'POSTN" OR "x'])
def test_a_top_up_takes_gene_symbols_only_and_refuses_before_asking_anyone(net, gene):  # noqa: F811
    _build(API())
    api, before = API(), len(net.asked)
    with pytest.raises(CorpusUnavailable, match="not a gene symbol"):
        _build(api, genes=("POSTN", gene))
    assert len(net.asked) == before and api.direct == []


# --------------------------------------------------------------------------- #
# The shape current Claude models accept
# --------------------------------------------------------------------------- #
def _schemas(node):
    """A schema and every schema inside it (property names are not keywords)."""
    yield node
    for sub in (*node.get("properties", {}).values(), *node.get("anyOf", ()),
                *([node["items"]] if "items" in node else ())):
        yield from _schemas(sub)


def test_every_request_holds_only_what_current_claude_models_accept(net, monkeypatch):  # noqa: F811
    """A temperature, a prefilled answer, a forced tool, a thinking budget and an unsupported
    schema keyword are each a 400 on them (claude-api skill, read 2026-12-24)."""
    _in_full(monkeypatch, "POSTN")
    api = API()
    _build(api)
    sent = api.direct
    assert {r["system"] for r in sent} == {R.P1, R.P2, L.SYSTEM}
    for req in sent:
        assert set(req) == {"model", "max_tokens", "system", "messages", "output_config"}
        assert [m["role"] for m in req["messages"]] == ["user"]         # no prefilled answer
        assert set(req["output_config"]) == {"effort", "format"}
        assert req["output_config"]["format"]["type"] == "json_schema"
        for s in _schemas(req["output_config"]["format"]["schema"]):
            assert set(s) <= {"type", "properties", "required", "additionalProperties",
                              "items", "enum", "anyOf"}
            if s.get("type") == "object":
                assert s["additionalProperties"] is False
                assert set(s["required"]) == set(s["properties"])


NOTHING = '{"statements": [], "accounted": []}'


@pytest.mark.parametrize("asked, bad", [
    ("P2", (NOTHING, "max_tokens")), ("P2", (NOTHING, "refusal")),
    ("P2", (NOTHING, "schema_enforcement_failed")), ("P2", '{"note": "I cannot help"}'),
    ("P1", ("{}", "refusal")), ("P1", "{}")])
def test_an_unfinished_answer_is_a_failed_read_even_if_it_parses_as_nothing_found(
        net, monkeypatch, asked, bad):  # noqa: F811
    _in_full(monkeypatch, "KRT14")
    api = API(lambda p: bad if p["system"] == getattr(R, asked) else reading(p))
    corpus, receipt, _ = _build(api, depth="full")
    key = key_state(corpus, "KRT14", "Myoepithelial")
    assert key.state is Support.NOT_BUILT and "read failed" in key.gaps
    assert receipt.usd == pytest.approx(len(api.direct) * PRICE)        # billed all the same
    assert _spent() == pytest.approx(receipt.usd)
    api.answer = reading
    corpus, _, _ = _build(api, resume=True, depth="full")
    assert key_state(corpus, "KRT14", "Myoepithelial").state is Support.FOUND


# --------------------------------------------------------------------------- #
# The spending limit
# --------------------------------------------------------------------------- #
COSTLY = (1000, 8000)       # an answer at US$0.082; at most about 0.17


def test_the_limit_stops_a_build_cleanly_and_raising_it_carries_on(net, monkeypatch):  # noqa: F811
    _in_full(monkeypatch, "POSTN", "SFRP4")
    api = API(usage=COSTLY)
    corpus, receipt, lines = _build(api, limit_usd=0.30)
    assert len(api.direct) == 2       # one paper's two questions
    assert _spent() == pytest.approx(0.164)
    assert "stopped at the spending limit" in lines[-1]
    assert "US$0.16 of this study's US$0.30 limit for papers spent" in receipt.text
    assert corpus.version.cost == receipt.text and load(corpus_path(DEMO_ID)) == corpus
    assert "genes read in full: 0, from titles and abstracts: 0, not searched or not finished: 3" in \
        B.header(DEMO_ID, TODAY)

    # one paper of POSTN's two was read, so one cell type has its statement; the other says why
    # it has none, and the gene nobody got to says that its paper was found and not read
    half = {k.state: k for k in (key_state(corpus, "POSTN", c)
                                 for c in ("Fibroblasts", "Myoepithelial"))}
    assert set(half) == {Support.FOUND, Support.NOT_BUILT}
    assert "1 paper(s) found but not read" in half[Support.NOT_BUILT].gaps
    never = key_state(corpus, "SFRP4", "Fibroblasts")
    assert never.state is Support.NOT_BUILT and "1 paper(s) found but not read" in never.gaps

    _build(api, resume=True)                                # the limit is the corpus's, not
    assert len(api.direct) == 2                             # one build's
    with pytest.raises(CorpusUnavailable, match="Raise the limit"):
        _build(api)                                         # nor does starting over reset it,
    assert load(corpus_path(DEMO_ID)).statements == corpus.statements   # or lose what is held

    corpus, _, lines = _build(api, resume=True, limit_usd=5)
    assert _said(corpus) == ALL_SAID and "limit" not in lines[-1]
    assert len({json.dumps(r) for r in api.direct}) == len(api.direct)  # nothing asked twice


def test_requests_sent_at_once_cannot_pass_the_limit_together(net):  # noqa: F811
    api = API(usage=COSTLY)                                 # two papers, two requests
    corpus, _, lines = _build(api, limit_usd=0.2)           # each at most about 0.17, really 0.082
    assert len(api.requests) == 1
    assert _spent() == pytest.approx(0.082) and "stopped at the spending limit" in lines[-1]
    assert "" in coverage(corpus, GENES).values() and corpus.statements
    corpus, _, _ = _build(api, resume=True, limit_usd=1)
    assert len(api.requests) == 2 and _said(corpus) == ALL_SAID


@pytest.mark.parametrize("model, limit", [
    (R.READER_MODEL, -1), (R.READER_MODEL, float("nan")), ("claude-of-no-known-price", 5)])
def test_a_build_that_cannot_keep_a_limit_asks_nothing(net, model, limit):  # noqa: F811
    api = API()
    with pytest.raises(CorpusUnavailable, match="limit"):
        B.build(Study.open(DEMO_ID), today=TODAY, receipt=R.Receipt(model=model),
                client=api.client, limit_usd=limit)
    assert net.asked == [] and api.direct == []
    assert not corpus_path(DEMO_ID).exists()


# --------------------------------------------------------------------------- #
# What each depth costs: an estimate
# --------------------------------------------------------------------------- #
# 3.5 characters a token is assumed. The output tokens an answer, thinking included, are about what 8 whole papers and 24
# abstracts took (2027-01-02). The requests themselves are the ones the code builds.
CHARACTERS = 3.5
ANSWER = {R.P1: 800, R.P2: 1700, L.SYSTEM: 1100}


def typical(params):
    asked = (params["system"] + params["messages"][0]["content"]
             + json.dumps(params["output_config"]))
    return int(len(asked) / CHARACTERS), ANSWER[params["system"]]


class Library(Net):
    """``n`` papers of ordinary length for each gene: a 1,700-character abstract, and a full
    text with 12,000 characters of methods and three passages naming the gene and a cell."""

    def __init__(self, genes, n):
        super().__init__({str(9100000 + 100 * i + j): (
            f"{g} in breast tissue, study {j}",
            f"{g} was detected in fibroblasts. " + self._filler(1660))
            for i, g in enumerate(genes) for j in range(n)})

    @staticmethod
    def _filler(n):
        return ("Samples of breast tissue were studied. " * (n // 39 + 1))[:n]

    @staticmethod
    def _names(text, q):
        return f'"{text.split()[0]}"' in q and "fibroblast" in q

    def body(self, pmid):
        far = f"<p>{self._filler(1100)}</p>" * 3
        hit = f"<p>{self.papers[pmid][0].split()[0]} in fibroblasts. {self._filler(1070)}</p>"
        return (f"<article><body><sec><title>Methods</title><p>{self._filler(12000)}</p></sec>"
                f"<sec><title>Results</title>{(far + hit) * 3}{far}</sec></body></article>")


def cost_of_a_gene(monkeypatch, depth, papers, genes):
    """US$ a gene at ``depth``, through a whole build of ``genes`` with ``papers`` each."""
    library = Library(genes, papers)
    monkeypatch.setattr(C, "_get", library)
    monkeypatch.setattr(B.vocab, "_get", library)
    monkeypatch.setattr(B, "panel", lambda study: genes)
    _in_full(monkeypatch, *(genes if depth == "full" else ()))
    corpus, receipt, _ = _build(API(usage=typical), depth=depth, limit_usd=100)
    assert set(coverage(corpus, genes).values()) == {depth}
    return receipt.usd / len(genes)


def test_the_light_depth_costs_at_most_half_of_the_full_one(net, monkeypatch):  # noqa: F811
    full = cost_of_a_gene(monkeypatch, "full", 25, ("POSTN",))
    light = cost_of_a_gene(monkeypatch, "light", 10, tuple(f"GENE{i}" for i in range(12)))
    assert light <= full / 2
    assert full < 0.25 and light < 0.08     # harness-design §13 allows 1.50 and 0.20


# --------------------------------------------------------------------------- #
# Ten minutes
# --------------------------------------------------------------------------- #
def _many(net, monkeypatch, n):
    """``n`` papers on two genes, whole texts and all, and both genes read in full."""
    library = Library(("POSTN",), n)
    library.papers = {i: (t, a.replace("POSTN was", "POSTN and SFRP4 was")) for i, (t, a) in library.papers.items()}
    library._names = lambda text, q: "fibroblast" in q
    monkeypatch.setattr(C, "_get", library)
    monkeypatch.setattr(B.vocab, "_get", library)
    monkeypatch.setattr(B, "panel", lambda study: ("POSTN", "SFRP4"))
    _in_full(monkeypatch, "POSTN", "SFRP4")
    return library


def test_a_gene_is_read_from_its_first_papers_and_asking_for_it_by_name_reads_the_rest(net, monkeypatch):  # noqa: F811
    library = _many(net, monkeypatch, B.FULL_PAPERS + 3)
    corpus, _, lines = _build(API(), limit_usd=100)
    read = [q for q in corpus.queries if q.channel == "read" and q.gene == "POSTN" and q.status is QueryStatus.OK]
    assert len(read) == B.FULL_PAPERS == sum(bool(r.full_text) for r in corpus.records)
    assert set(coverage(corpus, ("POSTN", "SFRP4")).values()) == {"full"} and "stopped" not in lines[-1]
    key = key_state(corpus, "POSTN", "Myoepithelial")       # papers were left out, so silence is no finding
    assert key.state is Support.NOT_BUILT and "read truncated" in key.gaps
    assert not any('"SFRP4"' in a and "[mh]" in a for a in library.asked)   # nor does the search go wider for it

    corpus, _, _ = _build(API(), genes=("POSTN",), limit_usd=100)
    assert sum(q.channel == "read" and q.gene == "POSTN" and q.query.startswith("P2 pmid") for q in corpus.queries) == B.FULL_PAPERS + 3
    assert "read truncated" not in key_state(corpus, "POSTN", "Myoepithelial").gaps
    assert "read truncated" in key_state(corpus, "SFRP4", "Myoepithelial").gaps


def test_a_paper_on_two_genes_is_asked_about_its_setting_once_though_both_are_read_at_once(net, monkeypatch):  # noqa: F811
    _many(net, monkeypatch, 4)
    api = API()
    _build(api, limit_usd=100)
    assert [r["system"] for r in api.direct].count(R.P1) == 4
    assert [r["system"] for r in api.direct].count(R.P2) == 8


@pytest.mark.parametrize("searched", [True, False])
def test_when_the_time_is_up_the_build_ends_with_what_it_has_and_the_next_one_goes_on(net, monkeypatch, searched):  # noqa: F811
    _in_full(monkeypatch, "POSTN")
    monkeypatch.setattr(B, "MINUTES", 2 if searched else 0)
    monkeypatch.setattr(B, "LAST", 1000 if searched else 0)         # no time is left for reading
    api = API()
    corpus, _, lines = _build(api)
    assert api.direct == [] and "; stopped after" in lines[-1] and "Resume" in lines[-1]
    assert corpus.version and not corpus.statements and bool(corpus.records) is searched
    assert key_state(corpus, "POSTN", "Fibroblasts").state is Support.NOT_BUILT
    monkeypatch.setattr(B, "MINUTES", 10)
    monkeypatch.setattr(B, "LAST", 75)
    corpus, _, lines = _build(api, resume=True)
    assert _said(corpus) == ALL_SAID and "stopped" not in lines[-1]


@pytest.mark.parametrize("topped_up", [False, True])
def test_a_reading_that_was_stopped_half_way_goes_on_with_the_papers_it_did_not_get_to(net, monkeypatch, topped_up):  # noqa: F811
    """The row that says which papers are left out is there before any is read; it must not pass for the reading itself."""
    _many(net, monkeypatch, B.FULL_PAPERS + 3)
    genes = ("POSTN",) if topped_up else ()
    if topped_up:
        passages, sizes = R.passages, []
        monkeypatch.setattr(R, "passages", lambda *a: (out := passages(*a), sizes.append(len(out[0])))[0])
        _build(API(), limit_usd=100)
        monkeypatch.setattr(R, "BUDGET_PASSAGES", 2 * max(sizes))     # two of the three that are left
    read_one, n = R._read_one, []

    def stops(*a, **k):
        n.append(1)
        if len(n) > 1:
            raise C.TimeUp("the time is up")
        return read_one(*a, **k)

    def papers(corpus):
        return {i for q in corpus.queries if q.channel == "read" and q.gene == "POSTN" and q.status is QueryStatus.OK for i in q.ids}

    monkeypatch.setattr(R, "_read_one", stops)
    corpus, _, lines = _build(API(), genes=genes, limit_usd=100)
    assert "stopped after" in lines[-1]
    before = papers(corpus)
    if not topped_up:
        assert coverage(corpus, ("POSTN",)) == {"POSTN": ""}
    monkeypatch.setattr(R, "_read_one", read_one)
    corpus, _, lines = _build(API(), genes=genes, resume=True, limit_usd=100)
    assert coverage(corpus, ("POSTN",)) == {"POSTN": "full"} and "stopped" not in lines[-1]
    assert len(papers(corpus)) == (B.FULL_PAPERS + 2 if topped_up else B.FULL_PAPERS) > len(before)
    assert "read truncated" in key_state(corpus, "POSTN", "Myoepithelial").gaps


@pytest.mark.parametrize("trouble", ["busy", "slow"])
def test_a_busy_provider_is_asked_again_and_a_silent_one_is_not_but_is_counted(net, monkeypatch, trouble):  # noqa: F811
    """A repeat that our own code does not see runs past the end of the time, and what it costs is not recorded."""
    first = []

    class Trouble(API):
        def __call__(self, req):
            if not first:
                first.append(1)
                if trouble == "slow":
                    raise httpx.ReadTimeout("no answer", request=req)
                return httpx.Response(429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "x"}})
            return super().__call__(req)

    api = Trouble()
    api.client = api.client.with_options(max_retries=0)
    monkeypatch.setattr(R, "WAITS", (0.01, 0))
    corpus, receipt, lines = _build(api)
    assert len(api.requests) == (2 if trouble == "busy" else 1)     # two papers
    assert ("reading(s) failed" in lines[-1]) is (trouble == "slow")
    assert receipt.calls == 2 and (receipt.output_tokens > R.MAX_TOKENS) is (trouble == "slow")
    corpus, _, _ = _build(api, resume=True)
    assert _said(corpus) == ALL_SAID
