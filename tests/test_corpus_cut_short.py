"""A collection that is cut short, by its clock, its limit or a source that is down: what it did not get to is done by the next
one, and never reads as "nothing was found"."""

from __future__ import annotations

import json
import urllib.parse

import pytest

from panoscope.corpus import build as B
from panoscope.corpus import channels as C
from panoscope.corpus import read as R
from panoscope.corpus import vocab as V
from panoscope.corpus.retrieve import Support, coverage, key_state
from panoscope.corpus.window import CellTypeEntry
from panoscope.data.study import Study
from tests.conftest import DEMO_ID
from tests.test_corpus_light import API, GENES, Net, _build, net, reading  # noqa: F401 - ``net`` is a fixture
from tests.test_corpus_read import _ctx
from tests.test_corpus_requests import _in_full, _many

REAL_GET = V._get


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, n):
        self.t += n


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    for m in (B, C, R, V):
        monkeypatch.setattr(m, "time", c)
    return c


def _answers(monkeypatch, get):
    monkeypatch.setattr(C, "_get", get)
    monkeypatch.setattr(V, "_get", get)


def _only(monkeypatch, *genes, known=True):
    _in_full(monkeypatch, *genes)
    monkeypatch.setattr(B, "panel", lambda study: genes)
    monkeypatch.setattr(B, "known_in", lambda study, ctx, gene: ctx.searched_cells if known else ())


def _left(depth="both"):
    return B.left(Study.open(DEMO_ID), depth)


def _papers_read(corpus, gene):
    return sum(q.channel == "read" and q.gene == gene and q.query.startswith("P2 pmid") for q in corpus.queries)


def test_a_gene_whose_search_was_cut_off_is_not_done_and_not_thin(net, monkeypatch, clock):  # noqa: F811
    _only(monkeypatch, "POSTN")
    real = net.__call__

    def slow(url, params, **k):
        if "searchPOST" in url and not clock.t:
            clock.t = 310
        if "[mh]" in params.get("term", "") and params.get("db") == "pubmed":       # other tissues hold nothing
            return {"esearchresult": {"count": "0", "idlist": []}}
        return real(url, params, **k)
    _answers(monkeypatch, slow)
    corpus, _, _ = _build(API(), depth="full")
    assert coverage(corpus, ("POSTN",)) == {"POSTN": ""} and _left("full") == (1, 0, 0)
    assert all(key_state(corpus, "POSTN", c).state is Support.NOT_BUILT for c in ("Fibroblasts", "Myoepithelial"))
    clock.t = 0.5
    corpus, _, _ = _build(API(), depth="full", resume=True)
    assert corpus.statements and coverage(corpus, ("POSTN",)) == {"POSTN": "full"}


def test_full_texts_that_the_time_did_not_allow_are_fetched_by_the_next_build(net, monkeypatch, clock):  # noqa: F811
    library = _many(net, monkeypatch, 2)

    def slow(url, params, **k):
        out = library(url, params, **k)
        if "SRC:PPR" in params.get("query", ""):
            clock.t = 310
        return out
    _answers(monkeypatch, slow)
    corpus, _, _ = _build(API(), limit_usd=100)
    assert "full" not in coverage(corpus, ("POSTN", "SFRP4")).values()
    clock.t = 0.5
    _answers(monkeypatch, library)
    corpus, _, _ = _build(API(), limit_usd=100, resume=True)
    assert set(coverage(corpus, ("POSTN", "SFRP4")).values()) == {"full"}
    assert sum(bool(r.full_text) for r in corpus.records) == 2


def test_a_search_narrowed_for_all_cell_types_says_nothing_about_the_rare_one(net, monkeypatch):  # noqa: F811
    _only(monkeypatch, "POSTN", known=False)
    net.papers = {str(9000300 + i): (f"Paper {i}", "POSTN in fibroblasts of human breast tissue." + " By immunohistochemistry." * (i < 3))
                  for i in range(C.PICK_FROM + 10)}
    net.papers["9000999"] = ("Basal", "POSTN was seen in basal cells of human breast tissue.")
    monkeypatch.setattr(Net, "_names", staticmethod(lambda text, q: (
        '"POSTN"' in q and any(c in q.casefold() and c in text.casefold() for c in ("fibroblast", "basal cell"))
        and ("immunohistochemistry" not in q or "immunohistochemistry" in text) and "SRC:PPR" not in q)))
    corpus, _, _ = _build(API(), depth="full")
    assert not any(r.uri == "pmid:9000999" for r in corpus.records)
    key = key_state(corpus, "POSTN", "Myoepithelial")
    assert key.state is Support.NOT_BUILT and "C1 truncated" in key.gaps


@pytest.mark.parametrize("main_gene", [True, False])
@pytest.mark.parametrize("where", ["searching", "reading"])
def test_every_paper_that_was_asked_for_is_read_by_a_plain_resume(net, monkeypatch, main_gene, where):  # noqa: F811
    _many(net, monkeypatch, 9)
    if not main_gene:
        _in_full(monkeypatch, "SFRP4")
    _build(API(), limit_usd=100)
    one, full, n = R._read_one, B.retrieve_full, []

    def stops(*a, **k):
        n.append(1)
        if len(n) > 1 or where == "searching":
            raise C.TimeUp("x")
        return one(*a, **k)
    monkeypatch.setattr(*((B, "retrieve_full", stops) if where == "searching" else (R, "_read_one", stops)))
    _, _, lines = _build(API(), genes=("POSTN",), limit_usd=100)
    assert "Resume to go on" in lines[-1] and _left() == (0, 0, 1)
    monkeypatch.setattr(R, "_read_one", one)
    monkeypatch.setattr(B, "retrieve_full", full)
    corpus, _, _ = _build(API(), resume=True, limit_usd=100)
    assert _papers_read(corpus, "POSTN") == 9 and _papers_read(corpus, "SFRP4") == B.FULL_PAPERS
    assert coverage(corpus, ("POSTN",)) == {"POSTN": "full"} and _left() == (0, 0, 0)


def test_asking_for_a_gene_that_was_built_before_finds_all_its_papers(net, monkeypatch):  # noqa: F811
    library = _many(net, monkeypatch, 90)
    library._names = lambda text, q: "fibroblast" in q and "3000" not in q and "tiab:~6" not in q   # none recent, none in proximity
    monkeypatch.setattr(R, "BUDGET_PASSAGES", 10**6)
    _build(API(), limit_usd=100)
    corpus, _, _ = _build(API(), genes=("POSTN",), limit_usd=100)
    assert _papers_read(corpus, "POSTN") == 90
    assert not {"C1 truncated", "C3 truncated"} & set(key_state(corpus, "POSTN", "Myoepithelial").gaps)    # nothing is cut off now


@pytest.mark.parametrize("where, at", [("genenames", 290), ("esearch", 503), ("efetch", 200)])
def test_a_source_that_falls_silent_does_not_hold_the_build_past_its_time(net, monkeypatch, clock, where, at):  # noqa: F811
    monkeypatch.setattr(B, "SEARCHERS", 1)
    _only(monkeypatch, *(f"GENE{i}" for i in range(400 if at == 290 else 75)))
    _answers(monkeypatch, REAL_GET)
    monkeypatch.setattr(V, "_last", {})
    fake, silent = Net(papers={}), []

    class Answer:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def urlopen(req, timeout):
        url = req.full_url
        asked = dict(urllib.parse.parse_qsl((req.data or b"").decode() or urllib.parse.urlsplit(url).query))
        if clock.t >= at and (where in url + str(asked) or where == "efetch"):
            silent.append(1)
        if silent:
            clock.t += timeout
            raise TimeoutError("silent")
        clock.t += 1
        return Answer(json.dumps(fake(url.split("?")[0], asked)).encode())
    monkeypatch.setattr(V.urllib.request, "urlopen", urlopen)
    _build(API(), depth="full")
    assert silent and clock.t < 60 * B.MINUTES


@pytest.mark.parametrize("cut", [False, True])
def test_a_wider_search_that_was_not_reached_is_made_by_the_next_build(net, monkeypatch, cut):  # noqa: F811
    _only(monkeypatch, "KRT14", "POSTN")
    together, one, done = C.together, R._read_one, []
    monkeypatch.setattr(R, "together", lambda run, jobs, n, tell=lambda i, n: None: together(run, jobs, 1, tell))

    def stops(run, ctx, gene, aliases, uri, *a, **k):
        if cut and not done and gene == "POSTN" and sum(q.channel == "read" for q in run.corpus.queries) >= 2:
            done.append(1)
            raise C.TimeUp("x")
        return one(run, ctx, gene, aliases, uri, *a, **k)
    monkeypatch.setattr(R, "_read_one", stops)
    corpus, _, _ = _build(API(), depth="full")
    assert _left("full") == ((2, 0, 0) if cut else (0, 0, 0))
    if cut:
        corpus, _, _ = _build(API(), depth="full", resume=True)
    wide = {g: {q.channel for q in corpus.queries if q.gene == g and q.channel.startswith("wide:")} for g in ("KRT14", "POSTN")}
    assert wide["KRT14"] and wide["KRT14"] == wide["POSTN"]
    assert set(coverage(corpus, ("KRT14", "POSTN")).values()) == {"full"} and _left("full") == (0, 0, 0)


def test_a_cell_type_written_with_other_punctuation_is_not_taken_for_unnamed(net, monkeypatch):  # noqa: F811
    def ctx(study):
        return _ctx(study=study.id, cell_types=(CellTypeEntry("Macrophages", None, ()), CellTypeEntry("CD4+_T_Cells", None, ())))
    monkeypatch.setattr(B, "context_for", ctx)
    monkeypatch.setattr(B, "_context", ctx)
    monkeypatch.setattr(B, "panel", lambda study: ("POSTN",))
    net.papers = {str(9000300 + i): (f"Paper {i}", "POSTN in macrophages and CD4(+) T cells of human breast tissue.") for i in range(9)}
    monkeypatch.setattr(Net, "_names", staticmethod(lambda text, q: '"POSTN"' in q))
    corpus, _, _ = _build(API())
    assert key_state(corpus, "POSTN", "CD4+_T_Cells").state is not Support.NONE_FOUND


def test_a_failed_count_that_is_asked_in_other_words_later_is_not_owed_for_ever(net, monkeypatch):  # noqa: F811
    _only(monkeypatch, "POSTN", known=False)
    down, real = [1], net.__call__

    def get(url, params, **k):
        mesh = params.get("db") == "mesh"
        if down and (mesh or params.get("rettype") == "count"):
            raise V.SourceUnavailable("503")
        if mesh:
            return ({"esearchresult": {"idlist": ["1"]}} if "esearch" in url else
                    {"result": {"uids": ["1"], "1": {"ds_meshterms": ["POSTN protein, human", "periostin protein POSTN"]}}})
        return real(url, params, **k)
    _answers(monkeypatch, get)
    corpus, _, _ = _build(API(), depth="full")
    assert coverage(corpus, ("POSTN",)) == {"POSTN": ""}
    down.clear()
    corpus, _, _ = _build(API(), depth="full", resume=True)
    assert coverage(corpus, ("POSTN",)) == {"POSTN": "full"}


def test_a_shared_light_search_that_failed_is_replaced_by_one_for_each_cell_type(net, monkeypatch):  # noqa: F811
    how, real = [V.SourceUnavailable], net.__call__

    def get(url, params, **k):
        q = params.get("term", "")
        if params.get("db") == "pubmed" and "fibroblast" in q and "basal cell" in q:
            raise how[0]("x")
        return real(url, params, **k)
    _answers(monkeypatch, get)
    corpus, _, _ = _build(API())
    assert set(coverage(corpus, GENES).values()) == {""}
    how[0] = C.Refused
    corpus, _, _ = _build(API(), resume=True)
    assert set(coverage(corpus, GENES).values()) == {"light"}


@pytest.mark.parametrize("cut", [False, True])
def test_a_wider_search_does_not_make_the_next_build_read_every_paper(net, monkeypatch, cut):  # noqa: F811
    _only(monkeypatch, "POSTN")
    net.papers = {str(9000300 + i): (f"Paper {i}", "POSTN in fibroblasts of human breast tissue." + " By immunohistochemistry." * (i < 3))
                  for i in range(60)}
    net.papers |= {"9000901": ("K", "POSTN in basal cells of kidney."), "9000902": ("K2", "POSTN in basal cells of kidney, too.")}

    def names(text, q):
        if "[mh]" in q or "in vitro" in q:
            return "kidney" in text and "NOT (animals" in q and "basal" in q
        return ('"POSTN"' in q and "kidney" not in text and "SRC:PPR" not in q
                and ("immunohistochemistry" not in q or "immunohistochemistry" in text))
    monkeypatch.setattr(Net, "_names", staticmethod(names))
    one, n = R._read_one, []

    def stops(run, ctx, gene, aliases, uri, *a, **k):
        if cut and not n and uri == "pmid:9000902":
            n.append(1)
            raise C.TimeUp("x")
        return one(run, ctx, gene, aliases, uri, *a, **k)
    monkeypatch.setattr(R, "_read_one", stops)
    _build(API(), depth="full", limit_usd=100)
    corpus, _, _ = _build(API(), depth="full", resume=True, limit_usd=100)
    assert _papers_read(corpus, "POSTN") == 5 and _left("full") == (0, 0, 0)


def test_a_wider_search_that_failed_is_not_owed_once_enough_was_found_nearer(net, monkeypatch):  # noqa: F811
    _only(monkeypatch, "POSTN")
    down, real, go = [1], net.__call__, B._go_wider

    def get(url, params, **k):
        if down and "[mh]" in params.get("term", "") and params.get("db") == "pubmed":
            raise V.SourceUnavailable("503")
        return real(url, params, **k)
    _answers(monkeypatch, get)
    corpus, _, _ = _build(API(), depth="full")
    assert coverage(corpus, ("POSTN",)) == {"POSTN": ""}
    down.clear()
    monkeypatch.setattr(B, "_go_wider", lambda *a: go(*a) and False)        # enough is known by now
    corpus, _, _ = _build(API(), depth="full", resume=True)
    assert coverage(corpus, ("POSTN",)) == {"POSTN": "full"}


def test_a_paper_that_failed_and_is_then_left_out_is_not_owed_for_ever(net, monkeypatch):  # noqa: F811
    _only(monkeypatch, "POSTN", known=False)
    refuses = [1]

    def answer(asked):
        if asked["system"] == R.P1 and "POSTN marks fibroblasts" in json.dumps(asked):
            return ("{}", "refusal") if refuses else json.dumps({
                **dict.fromkeys(R.SETTING_FIELDS), "paper_kind": "primary_biology",
                "exclude": {"reason": "other tissue", "quote": "human breast tissue samples"}})
        return reading(asked)
    _build(API(answer), depth="full")
    assert _left("full") == (1, 0, 0)
    refuses.clear()
    corpus, _, lines = _build(API(answer), depth="full", resume=True)
    assert coverage(corpus, ("POSTN",)) == {"POSTN": "full"} and "failed" not in lines[-1]


def test_a_build_that_is_killed_leaves_word_of_the_wider_searches_to_come(net, monkeypatch):  # noqa: F811
    _only(monkeypatch, "KRT14", "POSTN")
    together, one, n = C.together, R._read_one, []
    monkeypatch.setattr(R, "together", lambda run, jobs, k, tell=lambda i, n: None: together(run, jobs, 1, tell))

    def stops(run, ctx, gene, *a, **k):
        if not n and gene == "POSTN" and sum(q.channel == "read" for q in run.corpus.queries) >= 2:
            n.append(1)
            raise KeyboardInterrupt
        return one(run, ctx, gene, *a, **k)
    monkeypatch.setattr(R, "_read_one", stops)
    with pytest.raises(KeyboardInterrupt):
        _build(API(), depth="full")
    held = B._open(B.corpus_path(DEMO_ID), "").corpus
    assert "not searched wider yet" in key_state(held, "KRT14", "Myoepithelial").gaps
    corpus, _, _ = _build(API(), depth="full", resume=True)
    wide = {g: {q.channel for q in corpus.queries if q.gene == g and q.channel.startswith("wide:")} for g in ("KRT14", "POSTN")}
    assert wide["KRT14"] and wide["KRT14"] == wide["POSTN"] and _left("full") == (0, 0, 0)
