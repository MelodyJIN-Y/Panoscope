"""J3: the biologist overrides the call and the literature agrees and dissents (S3)."""
from __future__ import annotations

import re

import pytest

from tests.agents.fakes import models, scripted, use
from tests.cases.test_session import fact, say
from tests.conftest import DEMO_ID
from tests.journeys.flow import ask, call_it, go, import_corpus, literature, upload
from tests.ui.screen import plain, raw_markdown, run, screen_text


def _notes():
    from panoscope.agent import memory, tools

    return memory.read_notes(tools.memory_base_dir())


def _tension_line(at) -> str:
    return next(plain(m.value) for m in at.markdown if "literature check on your call" in m.value)


@pytest.fixture
def with_corpus(isolated, monkeypatch, tmp_path):
    """The demo plus a corpus from the biologist's own client: CD4 in T cells (one paper
    agrees, a PMC paper dissents) and POSTN in stromal cells (one each way)."""
    from panoscope.data.study import Study

    study = Study.open(DEMO_ID)
    path = literature(isolated, monkeypatch, study, tmp_path, [
        ("pmid:101", "CD4", "T_Cells", "agree"),
        ("pmcid:PMC7654321", "CD4", "T_Cells", "dissent"),
        ("pmid:201", "POSTN", "Stromal", "agree"),
        ("pmid:202", "POSTN", "Stromal", "dissent"),
    ])
    at = import_corpus(upload(), DEMO_ID, path)
    receipt = at.code[0].value
    assert receipt.startswith("accepted 4 statement(s), rejected 0"), receipt
    return run(at.button(key="ob_corpus_skip").click())


def _states(cluster: str, label: str) -> dict:
    from panoscope.data.study import Study
    from panoscope.pipeline import records
    from panoscope.reference import view as V
    from panoscope.ui import review

    s = Study.open(DEMO_ID)
    return dict(review.gene_states(records.build(s, cluster), V.for_study(s).canonical(label)))


@pytest.mark.req("CLAUDE-MEM-01", "ARCH-8.2-01", "UI-5.1-01", "CORP-A2", "PLAN-P3.4-02")
def test_an_override_shows_agreement_and_dissent_with_real_ids_even_with_no_marker_observed(
        with_corpus):
    """Given the demo and a corpus where one paper says CD4 marks T cells and a PMC
    paper says T cells lacked CD4, and the same split for POSTN in stromal cells,
    When the immunologist calls c3 T_Cells (CD4 is observed there),
    Then the proposal and their call sit side by side, the literature line reads
    1 agree / 1 dissent, verify is untouched, and Lab notes links both papers;
    When they call c4 Stromal, where no Stromal marker is observed,
    Then the corpus is still consulted for Stromal's markers: 1 agree / 1 dissent,
    never 'thin' while in-window statements exist."""
    import csv

    from panoscope.data.study import Study
    from panoscope.types.measured import MeasuredState

    with (Study.open(DEMO_ID).dir / "interp" / "verdicts.csv").open() as f:
        verify = {r["cluster"]: r["verify"] for r in csv.DictReader(f)}

    assert _states("c3", "T_Cells").get("CD4") is MeasuredState.OBSERVED
    at = call_it(with_corpus, "c3", pick="T_Cells")
    assert sum('class="pano-rv-assess"' in m.value for m in at.markdown) == 2
    assert "1 agree / 1 dissent" in _tension_line(at)
    (note,) = _notes()
    t = note.tension
    assert ([c.pmid for c in t.agree], [c.pmid for c in t.dissent]) == (["101"], [
        "pmcid:PMC7654321"])
    md = raw_markdown(run(go(at, "summary").button(key="snav_labnotes").click()))
    for paper in ("https://pubmed.ncbi.nlm.nih.gov/101/", "https://europepmc.org/article/PMC/PMC7654321"):
        assert f'href="{paper}"' in md, paper

    c4 = _states("c4", "Stromal")
    assert MeasuredState.OBSERVED not in c4.values() and "POSTN" in c4
    at = call_it(at, "c4", pick="Stromal")
    line = _tension_line(at)
    assert not re.search(r"\bthin\b", line) and "1 agree / 1 dissent" in line, line
    with (Study.open(DEMO_ID).dir / "interp" / "verdicts.csv").open() as f:
        assert {r["cluster"]: r["verify"] for r in csv.DictReader(f)} == verify


@pytest.mark.req("CLAUDE-MEM-01", "CORP-A11")
def test_a_call_made_before_the_papers_were_collected_is_compared_with_them(isolated, monkeypatch, tmp_path):
    """Given a call made while the study held no papers, When papers on both sides are collected later,
    Then the page says what was known then and what the papers say now, the case report names the paper that disagrees,
    and the note stays as it was signed."""
    from panoscope.agent import memory, tools
    from panoscope.cases.report import case_report, markdown
    from panoscope.data.study import Study

    at = call_it(upload(), "c3", pick="T_Cells")
    assert _tension_line(at).count("not looked up, so it cannot settle this") == 1 and "today" not in _tension_line(at)
    [note] = _notes()
    kept = memory.corrections_dir(tools.memory_base_dir()) / f"{note.id}.json"
    before, study = kept.read_bytes(), Study.open(DEMO_ID)
    path = literature(isolated, monkeypatch, study, tmp_path,
                      [("pmid:101", "CD4", "T_Cells", "agree"), ("pmid:102", "CD4", "T_Cells", "dissent")])
    at = go(run(import_corpus(at, DEMO_ID, path).button(key="ob_corpus_skip").click()), "markers")
    line = _tension_line(at)
    assert "not looked up, so it cannot settle this. In the papers held today: 1 agree / 1 dissent" in line, line
    said = markdown(case_report(study, "c3", "marker-analysis"))
    assert "A paper collected after this call disagrees with it: paper 1. 2025 [pmid:102]" in said, said
    assert kept.read_bytes() == before


@pytest.mark.req("UI-5.2-05", "CLAUDE-MEM-02")
def test_an_override_holds_for_its_cluster_until_a_person_widens_it(isolated, monkeypatch):
    """Given the demo, When the biologist calls c3 themselves,
    Then two taps are enough, the call and what it rests on, and the note holds for c3 only;
    When they want it in other studies, Then that is a step of its own in Lab notes: a claim
    about a cluster is refused there, and once said again it reaches the lab under their name.
    The first note stays as it was."""
    from panoscope.agent import memory, tools

    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    at = call_it(upload(), "c3", pick="T_Cells", basis="a paper")
    [note] = _notes()
    assert (note.scope, note.scope_ref.cluster, note.basis) == ("cluster", "c3", "paper")
    kept = memory.corrections_dir(tools.memory_base_dir()) / f"{note.id}.json"
    before = kept.read_bytes()

    at = run(go(at, "summary").button(key="snav_labnotes").click())
    at = run(at.button(key=f"ln_save_{note.id}").click())
    assert "it names a cluster, which means nothing in another study" in screen_text(at)
    assert len(_notes()) == 1
    at.text_area(key=f"ln_text_{note.id}").input("CD4 alone does not tell T cells from macrophages")
    run(at.button(key=f"ln_save_{note.id}").click())
    [wider] = [n for n in _notes() if n.id != note.id]
    assert (wider.scope, wider.scope_ref.cluster, wider.author) == ("lab", None, "Ana")
    assert wider.claim == "CD4 alone does not tell T cells from macrophages"
    assert kept.read_bytes() == before


@pytest.mark.req("UI-2.9-05")
def test_a_papers_own_words_reach_the_conversation_with_a_link_to_it(with_corpus):
    """Given c3 and a paper known only by its PMC id,
    When the biologist has the papers searched and asks what they say,
    Then the answer is the paper's own sentence, and it links to that paper."""
    from panoscope.agents.outputs import LiteratureFindings
    from panoscope.cases.store import Case
    from panoscope.ui import data_access as da

    paper, words = "pmcid:PMC7654321", "t cells lacked CD4 expression"
    reader = scripted(
        use(("search_corpus", {"genes": ["CD4"]})), use(("read_paper", {"paper": paper})),
        use(("submit_quote", dict(paper=paper, quote=words, stance="against", names=["CD4"], tissue="breast",
                                  species="human", assay="unknown"))),
        LiteratureFindings(gap="Nothing on macrophages.", looked_for_both_sides=True))

    def its_quote(_messages):
        [q] = Case.latest(DEMO_ID, "c3", "marker-analysis").of("quote")
        return say(fact("literature", q.data["id"]).model_copy(update={"about": ["c3"]}))

    da.session().models = models(literature_reviewer=reader, case_lead=scripted(its_quote))
    at = go(with_corpus, "markers", "c3")
    run(at.button(key="cp_literature_c3").click())
    da.session().wait()
    at = ask(at, "What do the papers say about CD4 here?")
    [answer] = [m for m in raw_markdown(at).split('<div class="turn ') if m.startswith('a"')]
    assert words in plain(answer) and 'href="https://europepmc.org/article/PMC/PMC7654321"' in answer, plain(answer)
