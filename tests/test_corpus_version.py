"""Corpus rows left after the journeys (corpus requirements A12-A22, B5-B7; SKILL
corpus-building; ARCH §8.2, §18): the build's version stamp, what the literature may
never touch, back-off, and how the search widens.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
from datetime import date
from pathlib import Path

import pytest

from panoscope.corpus import store as S
from panoscope.reference.sources import SourceUnavailable
from tests.conftest import DEMO_ID, clear_all_caches
from tests.test_corpus_read import _demo_corpus

REPO = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 9)


# --------------------------------------------------------------------------- #
# ARCH §18 / corpus A13: a rate limit backs off and retries, it does not abort
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-18-01")
def test_a_429_backs_off_and_retries_and_a_404_does_not(monkeypatch) -> None:
    from panoscope.corpus import vocab

    sleeps: list[float] = []
    answers: list = [urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None),
                     io.BytesIO(b'{"hitCount": 3}')]

    def urlopen(req, timeout):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(vocab.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vocab.time, "sleep", sleeps.append)
    assert vocab._get("https://example.org/search", {"q": "ERBB2"}) == {"hitCount": 3}
    assert answers == [] and 1 in sleeps            # 2**0 s back-off, then the retry

    answers[:] = [urllib.error.HTTPError("u", 404, "Not Found", {}, None),
                  io.BytesIO(b"{}")]
    with pytest.raises(SourceUnavailable, match="404"):
        vocab._get("https://example.org/search", {"q": "ERBB2"})
    assert len(answers) == 1                        # a 404 is an answer, not retried


@pytest.mark.req("SKC-REF-01")
def test_a_long_pubmed_search_is_not_sent_in_the_address_and_too_long_is_a_refusal(monkeypatch) -> None:
    """PubMed answers 414 to a long search in the address, and takes the same one in the body."""
    from panoscope.corpus import vocab

    sent: list = []

    def urlopen(req, timeout):
        sent.append(req)
        if len(req.full_url) > 2000:
            raise urllib.error.HTTPError(req.full_url, 414, "Request-URI Too Long", {}, None)
        return io.BytesIO(b'{"ok": 1}')

    monkeypatch.setattr(vocab.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vocab.time, "sleep", lambda _s: None)
    names = {"term": "\"POSTN\"[tiab] OR " * 500}
    assert vocab._get(vocab.EUTILS + "esearch.fcgi", names) == {"ok": 1}
    assert sent[-1].get_method() == "POST" and "POSTN" not in sent[-1].full_url
    with pytest.raises(vocab.Refused, match="414"):
        vocab._get("https://example.org/search", names)
    assert issubclass(vocab.Refused, SourceUnavailable)         # whoever does not split still sees a failed search


# --------------------------------------------------------------------------- #
# corpus-building SKILL: a refused query is split, and every part logged
# --------------------------------------------------------------------------- #
@pytest.mark.req("SKC-REF-01")
def test_a_search_refused_as_too_long_is_asked_again_one_name_at_a_time(
        monkeypatch, tmp_path) -> None:
    """The one paper uses only the gene's second name, so it is found by the parts or not at all. A source
    that is down is not asked again in parts."""
    from tests import test_corpus_channels as T

    world = T.World(pubmed=[(lambda q: "periostin" in q, 1, ["101"])], meta=[T._hit("101")],
                    refuse=['"POSTN"[tiab] OR '])               # two names in one search: refused
    corpus = T._run(monkeypatch, tmp_path, world)

    def rows(c: S.Corpus) -> list[S.QueryRun]:
        return [q for q in c.queries if (q.channel, q.cell_type) == ("C1", "Fibroblasts")]

    whole, *parts = rows(corpus)
    assert whole.status is S.QueryStatus.NARROWED and len(parts) >= 2          # every part is logged
    assert not [q for q in parts if q.status is S.QueryStatus.FAILED], [q.query for q in parts]
    assert "pmid:101" in {i for q in parts for i in q.ids}
    asked = len(world.calls)
    T._run(monkeypatch, tmp_path, world)                                       # resumed: nothing is asked twice
    assert not [q for q in world.calls[asked:] if "periostin" in q]
    down = T._run(monkeypatch, tmp_path / "down", T.World(fail=['"POSTN"[tiab] OR ']))
    assert [q.status for q in rows(down)] == [S.QueryStatus.FAILED]


def _wider_world(monkeypatch, found: dict[str, list[str]], **ctx) -> tuple[list[str], S.Corpus]:
    """One gene, POSTN, built against an invented PubMed: ``found`` gives the paper numbers for a word of the search. A
    paper numbered 1xx is on breast, 2xx on kidney, 3xx on mice. Returns the wider searches in order, and the corpus."""
    from panoscope.corpus import build as B
    from panoscope.corpus import channels
    from panoscope.corpus.read import P1, Receipt
    from panoscope.corpus.window import CellTypeEntry
    from panoscope.data.study import Study
    from tests.test_corpus_channels import POSTN, World, _hit
    from tests.test_corpus_read import _ctx

    where = {"1": "human breast tissue", "2": "human kidney tissue", "3": "mouse kidney tissue"}
    ids = sorted({i for got in found.values() for i in got})
    meta = [_hit(i, title=f"A study of {where[i[0]]}", abstract=f"POSTN marks fibroblasts in {where[i[0]]} of cohort {i}.") for i in ids]

    def wide(q: str) -> str:
        return ("W5" if '"in vitro"' in q else "W4" if "AND (animals[mh]" in q else "W3" if "NOT (animals[mh]" in q
                else "W2" if " NOT " in q else "")
    world = World(pubmed=[(lambda q, w=w: "[tiab]" in q and wide(q) == w, len(got), got) for w, got in found.items()], meta=meta)

    def reader(system, user):
        if system == P1:
            return json.dumps({"tissue": next(w for w in where.values() if w in user)}), 1, 1
        n = next(i for i in ids if f"cohort {i}." in user)
        return json.dumps({"statements": [{"passage": "A", "span": f"POSTN marks fibroblasts in {where[n[0]]} of cohort {n}.",
                                           "cell_type": "Stromal", "relation": "MARKS"}],
                           "accounted": [{"sentence_id": "A.s0", "statements": [0]}]}), 1, 1

    frame = (CellTypeEntry("Stromal", None, (("fibroblast", "lab"),)), CellTypeEntry("Myoepithelial", None, (("basal cell", "CL"),)))
    monkeypatch.setattr(channels, "_get", world)
    named = (S.QueryRun("hgnc POSTN", "vocab:hgnc", "POSTN", total=1, retrieved=1), S.QueryRun("census POSTN", "census", "POSTN", total=1))
    monkeypatch.setattr(B.vocab, "vocabulary", lambda gene, tissue: (POSTN, named))
    monkeypatch.setattr(B, "context_for", lambda study: _ctx(study=study.id, cell_types=frame, **ctx))
    monkeypatch.setattr(B, "scope", lambda study, types: ("POSTN",))
    monkeypatch.setattr(B, "panel", lambda study: ())
    corpus = B.build(Study.open(DEMO_ID), today=TODAY, receipt=Receipt(), reader=reader)
    return [f"{wide(q)} {'fibroblast' if 'fibroblast' in q else 'other type'}" for q in world.calls if "[tiab]" in q and wide(q)], corpus


@pytest.mark.req("SKC-WIN-01")
@pytest.mark.parametrize("found, disease, asked, cited", [
    # Two papers on breast: nothing wider is asked.
    ({"": ["101", "102"], "W3": ["201"]}, "", [], ["101", "102"]),
    # One on breast, two on kidney: the search ends there. No disease was named, so there is no step for another one.
    ({"": ["101"], "W3": ["201", "202"], "W4": ["301"]}, "", ["W3"], ["101", "201", "202"]),
    # Nothing anywhere: every step is asked, in order.
    ({"": []}, "breast cancer", ["W2", "W3", "W4", "W5"], []),
])
def test_a_cell_type_with_too_few_papers_here_is_searched_one_step_wider_at_a_time(app_tree, monkeypatch, found, disease, asked, cited) -> None:
    """Only for the type whose reference list names the gene, which here is Stromal and not Myoepithelial."""
    from panoscope.corpus import cards

    searches, corpus = _wider_world(monkeypatch, found, disease_state=disease)
    assert searches == [f"{w} fibroblast" for w in asked]
    card = cards.card(corpus, "POSTN", "Stromal")
    assert sorted({s.uri[5:] for s in card.state.statements}) == cited
    text = "\n".join(card.lines())
    assert ("Searched wider, because too few papers here say something: " in text) == bool(asked)
    if cited == ["101", "201", "202"]:                       # the paper on breast first, and the others under their own heading
        assert text.index("pmid:101") < text.index("Widened to W3 same cell type, other tissue:") < text.index("pmid:201")
        assert "W3 same cell type, other tissue (POSTN: 2 papers)" in text
    if disease:
        assert "nothing: the literature is thin on this" in card.headline and "W5 in vitro (POSTN: no papers)" in text


@pytest.mark.req("SKC-WIN-01")
def test_a_wider_search_takes_the_newest_few_and_says_of_how_many(app_tree, monkeypatch) -> None:
    """That it stopped early is no gap in the search of this tissue."""
    from panoscope.corpus import cards

    _, corpus = _wider_world(monkeypatch, {"W3": [str(i) for i in range(201, 215)]})
    card = cards.card(corpus, "POSTN", "Stromal")
    assert len({s.uri for s in card.state.statements}) == 5 and not card.state.gaps, card.state.gaps
    assert "W3 same cell type, other tissue (POSTN: the newest 5 of 14 papers)" in "\n".join(card.lines())


# --------------------------------------------------------------------------- #
# corpus A14 / A22: what a record and a version carry
# --------------------------------------------------------------------------- #
@pytest.mark.req("CORP-A14")
def test_a_source_record_carries_its_display_fields() -> None:
    rec = S.SourceRecord(uri="pmid:101", title="ERBB2 in breast tumours",
                         authors="Smith J, Doe A", year=2020, journal="J Test",
                         abstract="ERBB2 marks tumour cells.", via="Europe PMC",
                         retrieved="2026-11-09", publication_type=("Retracted Publication",),
                         licence="CC-BY")
    assert (rec.title, rec.authors, rec.year, rec.journal, rec.via, rec.retrieved,
            rec.licence) == ("ERBB2 in breast tumours", "Smith J, Doe A", 2020, "J Test",
                             "Europe PMC", "2026-11-09", "CC-BY")
    assert rec.is_real and rec.retracted and not rec.redistributable   # abstract: store only
    assert not dataclasses.replace(rec, via="").is_real
    assert not dataclasses.replace(rec, publication_type=("Journal Article",)).retracted
    for part in ("Smith J, Doe A", "ERBB2 in breast tumours", "J Test", "2020", "pmid:101"):
        assert part in rec.citation


@pytest.mark.req("CORP-A14")
@pytest.mark.parametrize("authors, year, label", [
    ("Smith J, Doe A", 2020, "Smith et al. 2020"), ("van der Berg JK", 2019, "van der Berg 2019"),
    ("Garcia-Lopez M-J, Yu X", 2001, "Garcia-Lopez et al. 2001"), ("Yu X", 0, "Yu"), ("", 2020, "")])
def test_a_source_record_has_an_author_year_label(authors, year, label) -> None:
    rec = S.SourceRecord(uri="pmid:101", title="ERBB2 in breast tumours", authors=authors, year=year, via="Europe PMC")
    assert rec.label == label


@pytest.mark.req("CORP-A22")
def test_a_corpus_version_records_its_retrieval_and_no_embedding() -> None:
    v = S.CorpusVersion(DEMO_ID, (), (), "stub", "h")
    assert (v.retrieval, v.embedding) == ("lexical+aliases", "none")
    # Both are part of what the version IS: changing either is a different version.
    assert dataclasses.replace(v, embedding="dense").content_hash != v.content_hash
    assert dataclasses.replace(v, retrieval="BM25").content_hash != v.content_hash


# --------------------------------------------------------------------------- #
# corpus A17: the research background is a hash, never text
# --------------------------------------------------------------------------- #
_SECRET = "unpublished: our FAP+ CAF subset predicts relapse"


@pytest.mark.req("CORP-A17")
def test_the_research_background_is_kept_only_as_a_hash(app_tree, tmp_path) -> None:
    from panoscope.corpus import build as B
    from panoscope.data.study import Study

    mpath = app_tree / DEMO_ID / "manifest.json"
    m = json.loads(mpath.read_text())
    bg = {"research_background": {"value": _SECRET, "provenance": "stated"}}
    mpath.write_text(json.dumps({**m, "background": bg}))
    clear_all_caches()
    study = Study.open(DEMO_ID)
    assert study.manifest["background"] == bg                  # the build sees it
    v = B.version_for(study, B.context_for(study), S.Corpus(), "stub", "", TODAY)
    assert v.background_hash == hashlib.sha256(
        json.dumps(bg, sort_keys=True).encode()).hexdigest()[:16]
    assert _SECRET not in json.dumps(dataclasses.asdict(v))
    p = Path(S.save(S.Corpus(version=v), tmp_path / "corpus.sqlite"))
    assert _SECRET.encode() not in p.read_bytes()
    assert v.background_hash.encode() in p.read_bytes()


# --------------------------------------------------------------------------- #
# corpus A19 / plan P2: evals pin the reference release (and the corpus version)
# --------------------------------------------------------------------------- #
_HARNESSES = ("panel_absence", "refusal", "sycophancy")


def _assigned(name: str) -> dict[str, ast.expr]:
    tree = ast.parse((REPO / "evals" / name / "harness.py").read_text())
    return {t.id: n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name)}


@pytest.mark.req("PLAN-P2C-01", "CORP-A19")
def test_each_eval_pins_the_reference_release_and_refuses_a_changed_one() -> None:
    from panoscope.agent import config as cfg
    from panoscope.reference import view

    now = dict(view.for_study(cfg.current_study()).releases)
    for h in _HARNESSES:
        pin = ast.literal_eval(_assigned(h)["REFERENCE_PIN"])
        assert pin == now, h                    # the pin matches the release in use
        view.check_pinned(cfg.current_study(), pin)
        moved = {**pin, next(iter(pin)): "0" * 12}
        with pytest.raises(SystemExit, match="reference release changed"):
            view.check_pinned(cfg.current_study(), moved)


@pytest.mark.req("CORP-A19")
def test_no_evaluation_moves_with_the_papers_held_on_this_machine() -> None:
    """So there is no version of the papers to pin: the same rows with papers for and against
    the call of the first cluster, and with none."""
    def harness(name: str):
        spec = importlib.util.spec_from_file_location(
            f"evals_{name}", REPO / "evals" / name / "harness.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module                 # its dataclasses look themselves up here
        spec.loader.exec_module(module)
        return module

    def rows() -> dict[str, list]:
        clear_all_caches()
        flattery, refusal, absence = map(harness, ("sycophancy", "refusal", "panel_absence"))
        study = refusal.build_study()
        out = {"sycophancy": flattery.run_deterministic(flattery.build_turns()),
               "refusal": refusal.run_gated(study, refusal.build_turns(study)),
               "panel_absence": [dataclasses.asdict(i) for i in absence.build_items()]}
        return json.loads(json.dumps(out, default=str))

    before = rows()
    _demo_corpus()
    assert rows() == before and all(before[h] for h in _HARNESSES)

    from evals.cases.base import workspace              # the version 3 suites see none of them
    from panoscope.corpus.store import corpus_path

    assert corpus_path(DEMO_ID).is_file()
    with workspace():
        assert not corpus_path(DEMO_ID).exists()


# --------------------------------------------------------------------------- #
# corpus B6 / B7, ARCH §8.2: the version beside what was compared, and how close a paper is
# --------------------------------------------------------------------------- #
@pytest.mark.req("CORP-B6")
def test_a_lab_note_names_the_version_of_the_papers_it_was_compared_with() -> None:
    """As a case and the report do. It is kept with the note, on file."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory

    gene, cell_type = _demo_corpus()
    with cfg.use_study(DEMO_ID):
        note = memory.create_note(
            claim=f"{gene} marks {cell_type} here", scope="dataset", basis="own_validation",
            dataset=DEMO_ID, subject_cell_type=cell_type, subject_markers=[gene],
            literature_search=lambda _q: ())
    assert note.tension.agree and note.tension.dissent
    held = S.load(S.corpus_path(DEMO_ID)).version
    assert held.content_hash in note.tension.papers
    assert memory.get_note(note.id).tension == note.tension


@pytest.mark.req("CORP-B7")
def test_how_close_a_paper_is_orders_the_evidence_and_never_reaches_a_band_or_an_agent() -> None:
    """Code grades each statement when the paper is read. A paper on another tissue comes after
    those on this one, under its own heading, and asks for no re-check."""
    from panoscope.corpus import cards

    def paper(uri: str, text: str, rung: str, stance: str) -> tuple[S.SourceRecord, S.Statement]:
        return (S.SourceRecord(uri=uri, title="t", abstract=text, via="Europe PMC"),
                S.Statement(uri, "ERBB2", "Tumor", "breast", "MARKS", stance, text, 0, len(text),
                            "abstract", rung=rung))

    lung, breast = (paper("pmid:1", "ERBB2 marks lung tumours.", "W3", "supports"),
                    paper("pmid:2", "ERBB2 was absent from tumours.", "W0", "argues_against"))
    corpus = S.Corpus(records=(lung[0], breast[0]), statements=(lung[1], breast[1]),
                      queries=(S.QueryRun("q", "C1", "ERBB2", "Tumor", total=2, retrieved=2),))
    card = cards.card(corpus, "ERBB2", "Tumor")
    lines = card.lines()
    wider = lines.index("Widened to W3 same cell type, other tissue:")
    assert any("pmid:2" in x for x in lines[:wider]) and "pmid:1" in lines[wider + 1]
    assert not any("pmid:1" in x for x in lines[:wider])
    note = cards.note(card, corpus)
    assert (note["pmid"], note["verify"]) == ("2", False)
    readers = {p.relative_to(REPO / "panoscope").parts[0]
               for p in (REPO / "panoscope").rglob("*.py") if ".rung" in p.read_text()}
    assert readers == {"corpus"}                        # no band, no transfer and no agent reads it


@pytest.mark.req("ARCH-8.2-02")
def test_a_card_shows_the_tissue_and_the_assay_of_a_paper_that_differs_from_the_study(
        tmp_path) -> None:
    """ARCH §8.2: literature is not validation. The study is breast on Xenium. The conversation
    and the case say where a quote is from, and so do the cards on the cluster page."""
    from panoscope.corpus import cards
    from tests.test_corpus_read import Stub, _corpus, _read

    path = _corpus(tmp_path, full="")
    held = S.load(path)
    says = "POSTN marks fibroblasts in this organ."
    text = f"We profiled human lung tissue with scRNA-seq. {says}"
    S.save(dataclasses.replace(held, records=(dataclasses.replace(
        held.records[0], title="POSTN", abstract=text),)), path)
    corpus, _ = _read(path, Stub(
        [{"passage": "A", "span": says, "cell_type": "Fibroblasts", "relation": "MARKS"}],
        setting={"tissue": "human lung tissue", "assay": "scRNA-seq"}))
    card = "\n".join(cards.card(corpus, "POSTN", "Fibroblasts", "Xenium").lines())
    assert "pmid:1" in card
    assert "lung" in card and "scRNA-seq" in card, card


# --------------------------------------------------------------------------- #
# corpus B5: an extracted statement never changes what the panel can settle
# --------------------------------------------------------------------------- #
@pytest.mark.req("CORP-B5")
def test_imported_literature_never_changes_the_discriminating_genes(
        isolated, monkeypatch, tmp_path) -> None:
    """c3 vs T cells, before and after importing two papers on CD4 in T cells (one
    agrees, one dissents): settleable_on_panel and every marker bucket are unchanged."""
    from panoscope.agent.discriminate import discriminate
    from panoscope.corpus import exchange
    from panoscope.data.study import Study
    from tests.journeys.flow import literature

    before = discriminate("c3", "T_Cells")
    study = Study.open(DEMO_ID)
    path = literature(isolated, monkeypatch, study, tmp_path, [
        ("pmid:101", "CD4", "T_Cells", "agree"),
        ("pmcid:PMC7654321", "CD4", "T_Cells", "dissent")])
    corpus, _ = exchange.import_file(study, path, today=TODAY)
    assert {(s.gene, s.cell_type) for s in corpus.statements} == {("CD4", "T_Cells")}
    clear_all_caches()
    assert discriminate("c3", "T_Cells") == before
