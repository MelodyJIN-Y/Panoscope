"""The one conversation, as the biologist sees it beside every page.

Only the models are scripted (tests/agents/fakes.py). The checks on an answer, the repair, the answer written by
code, the cards and the files behind them are real. What must hold whoever the model is: nothing invented reaches
the screen, a call nobody asked to see is not named, and only a person's tap saves anything.
"""
from __future__ import annotations

import csv
import re
import threading

import pytest
from langchain_core.messages import AIMessage

from panoscope.agents.outputs import LiteratureFindings, NextStep, Statement
from panoscope.analyses import ANALYSES
from panoscope.cases.store import STUDY, Case
from tests.agents.fakes import models, scripted, sent, use
from tests.cases.test_session import fact, say, think, yes
from tests.conftest import DEMO_ID, MINI_ID
from tests.journeys.flow import accept, ask, call_it, go
from tests.test_ui_cache_keys import CHANGED, built_again
from tests.ui.screen import late, looked, open_app, plain, raw_markdown, run, screen_text, widget_keys

BY_CODE = "Written from the evidence, without AI"
OLDER = "Written before this study’s results changed. What a sentence opens onto is how things stand now."
TCL1A = "TCL1A is a marker of c8: glm_coef 1.88, correlation 0.87."
WORDS = "LILRA4 was detected in plasmacytoid dendritic cells but not in B cells"


@pytest.fixture
def talk(app_tree, monkeypatch):
    """Opens the app with scripted models. The Claim Checker agrees with everything unless a test scripts it."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")

    def start(cluster="c8", **roles):
        made = models(**{"claim_checker": yes(), **roles})
        monkeypatch.setattr("panoscope.cases.session.Models", lambda *a, **k: made)
        return open_app("markers", cluster=cluster)
    return start


def session():
    from panoscope.ui import data_access as da

    return da.session()


def notes() -> list:
    from panoscope.agent import memory, tools

    return memory.read_notes(tools.memory_base_dir())


def decisions() -> dict:
    from panoscope.pipeline import store

    return store.load_decisions(DEMO_ID)


def pane(at) -> str:
    """Everything the conversation says, as a reader sees it."""
    return plain(raw_markdown(at).split('class="conv-title"', 1)[1])


def answer(at) -> str:
    """The newest answer, as HTML."""
    return raw_markdown(at).split('<div class="turn a">')[-1].split("\n")[0]


def cards(at) -> set[str]:
    return {k for k in widget_keys(at) if re.match(r"card\d+_", k)}


def library(*uris) -> None:
    """The papers collected for this study: invented records, each saying WORDS."""
    from panoscope.corpus import store

    store.save(store.Corpus(records=tuple(
        store.SourceRecord(uri=u, title="An invented record for this test", via="test", year=2020, abstract=f"In human tonsil, {WORDS}.")
        for u in uris)), store.corpus_path(DEMO_ID))


def talked(text: str) -> Statement:
    return Statement(kind="talk", text=text, direction="neutral", about=[], evidence=[], premises=[])


# ------------------------------------------------------------------------------- what an answer shows
@pytest.mark.req("UI-2.9-01", "ARCH-10.2-02", "ARCH-13.1-01", "ARCH-13.5-01")
def test_each_sentence_says_who_stands_behind_it_and_opens_onto_its_evidence(talk):
    """One mark for each sentence, a different shape for each source. Under it: the evidence ID, its state, its
    numbers in full and where they come from."""
    at = ask(talk(case_lead=scripted(say(
        fact("measured", "TCL1A@c8", "CLEC4C@c8"), fact("curated", "markers:B_Cells@c8"),
        think("So these cells differ from ordinary B cells.", "LILRA4@c8")))), "Could c8 be B cells?")
    key = re.findall(r"<span>(\S) ([^<]+)</span>", raw_markdown(at).split('class="conv-key"')[1])
    assert len({mark for mark, _ in key}) == len(key) == 6, key
    who = {name: mark for mark, name in key}
    said = re.findall(r'<details class="say"><summary><span class="m [^>]*>(.)</span>(.*?)</summary>(.*?)</details>', answer(at))
    assert [mark for mark, _, _ in said] == [
        who["measured here"], who["supplied, or a reference list"], who["reasoning"]]
    measured, _, reasoning = (plain(under) for _, _, under in said)
    assert "TCL1A@c8 · observed · glm_coef 1.8784 · pearson 0.871583 · panel:" in measured
    assert "CLEC4C@c8 · never measured · panel:" in measured
    assert "It rests on: LILRA4 is a marker of c8" in reasoning


@pytest.mark.req("UI-2.9-05")
def test_a_cited_paper_is_a_link_whichever_id_it_has(talk):
    uris = ("pmid:10000001", "pmcid:PMC7654321")
    library(*uris)
    reader = scripted(
        use(("search_corpus", {"genes": ["LILRA4"]})), use(*(("read_paper", {"paper": u}) for u in uris)),
        use(*(("submit_quote", dict(paper=u, quote=WORDS, stance="for", names=["LILRA4"], tissue="tonsil", species="human",
                                    assay="unknown")) for u in uris)),
        LiteratureFindings(gap="", looked_for_both_sides=True))
    lead = scripted(lambda _: say(fact("literature", *(q.data["id"] for q in Case.all(DEMO_ID)[0].of("quote")))))
    at = run(talk(case_lead=lead, literature_reviewer=reader).button(key="cp_literature_c8").click())
    session().wait(60)
    at = ask(at, "What do the papers say about LILRA4?")
    case = raw_markdown(at).split('class="conv-title"')[0]
    for url in ("https://pubmed.ncbi.nlm.nih.gov/10000001/", "https://europepmc.org/article/PMC/PMC7654321"):
        assert f'href="{url}"' in answer(at) and f'href="{url}"' in case, url


@pytest.fixture
def with_lab_note(talk):
    """The app after an answer that rests on a note of the lab. Two papers speak against the note."""
    from panoscope.agent import memory
    from panoscope.agent.types import Citation

    found = [Citation(pmid=p, title="An invented record for this test", authors="", year=2020, journal="", stance=s)
             for p, s in (("10000001", "agree"), ("10000002", "dissent"), ("pmcid:PMC7654321", "dissent"))]
    note = memory.create_note(claim="TCL1A bleeds into its neighbours", scope="dataset", basis="own_validation", attributed_to="Ana",
                              dataset=DEMO_ID, subject_markers=["TCL1A"], note_type="marker_reinterpretation",
                              literature_search=lambda _: found)
    lead = scripted(use(("recall_knowledge", {"about": "TCL1A"})), say(fact("lab", f"note:{note.id}")))
    return ask(talk(case_lead=lead), "What do we know about TCL1A?")


@pytest.mark.req("UI-2.9-02")
def test_a_lab_note_comes_with_who_said_it_and_the_papers_against_it(with_lab_note):
    said = plain(answer(with_lab_note)).split("Your lab's note. It rests on")[0]
    assert "◆ “TCL1A bleeds into its neighbours” (Your lab, Ana, noted in this study" in said
    assert "10000002" in said and "PMC7654321" in said and "10000001" not in said
    page = screen_text(run(go(with_lab_note, "summary").button(key="snav_labnotes").click()))
    assert "papers for: PMID:10000001 · papers against: PMID:10000002 , PMC7654321" in page


@pytest.mark.req("UI-2.9-05")
def test_every_paper_against_a_lab_note_is_a_link(with_lab_note):
    for url in ("https://europepmc.org/article/PMC/PMC7654321", "https://pubmed.ncbi.nlm.nih.gov/10000002/"):
        assert f'href="{url}"' in answer(with_lab_note), url


@pytest.mark.req("UI-2.9-04", "UI-2.9-01", "CLAUDE-CP-01", "CLAUDE-HR-05")
@pytest.mark.parametrize("invented", [
    pytest.param(think("TCL1A stands far above the rest, at 99.9.", "TCL1A@c8"), id="a number"),
    pytest.param(think("A 2019 study agrees (PMID 99999999).", "TCL1A@c8"), id="a paper"),
    pytest.param(fact("literature", "quote:99999999"), id="a quote"),
    pytest.param(think("This call has very high confidence.", "TCL1A@c8"), id="how sure it is"),
    pytest.param(think("This call needs no re-checking.", "TCL1A@c8"), id="that nothing needs checking"),
    pytest.param(think("These may be two kinds of cell."), id="a reason that rests on nothing"),
])
def test_an_invented_sentence_is_removed_and_the_screen_says_so(talk, invented):
    """The model repeats it when asked to repair it. The sentence that stands stays."""
    lead = scripted(*[say(fact("measured", "TCL1A@c8"), invented)] * 2)
    at = ask(talk(case_lead=lead), "why?")
    said = plain(answer(at))
    assert TCL1A in said and "⊘ 1 statement was removed because the evidence did not support it." in said
    assert not re.search(r"99\.9|99999999|very high|no re-checking|two kinds", screen_text(at).split("Conversation", 1)[1]), said
    assert len(lead.seen) == 2                            # one answer, one repair


def test_the_model_is_told_which_page_the_person_is_looking_at(talk, app_tree):
    """A result that is neither about markers nor about gene sets has its own question."""
    lead = scripted(*[say(fact("measured", "TCL1A@c8"))] * 4)
    ask(talk(case_lead=lead), "why?")
    assert "# On screen\nThe marker genes of c8." in sent(lead.seen[-1])
    ask(open_app("contrasts", cluster="c1", study=(str(app_tree.parent), "synthetic_multisample_fixture")), "why?")
    assert f"# On screen\nThe results for “{ANALYSES['differential-expression'].question}”, with c1 chosen." in sent(lead.seen[-1])


def test_on_a_page_about_the_whole_study_the_conversation_is_too(talk, app_tree, monkeypatch):
    """c1 is still chosen in the rail, but Contrasts now shows every cluster. What an answer offers there starts on
    that result, and not on c1."""
    from panoscope.agent import config as cfg
    from panoscope.data.study import Study

    de, started = "differential-expression", []
    lead = scripted(say(talked("Nothing stands out."), steps=[NextStep(text="Test it", action="start_investigation")]))
    talk(case_lead=lead)
    with cfg.use_study(Study.open("synthetic_multisample_fixture")) as study:
        at = open_app("contrasts", cluster="c1", study=(str(study.data_root), study.id))
        about = at.button_group(key=f"res_about_{de}_c1")
        assert "Conversation on c1 " in pane(run(about.set_value("c1")))
        assert "Conversation on the whole study " in pane(run(about.set_value("The whole study")))
        at = ask(at, "What changed?")
        assert f"# On screen\nThe results for “{ANALYSES[de].question}”, about the whole study." in sent(lead.seen[-1])
        assert [r["unit"] for r in session().log.rows] == ["", ""]
        monkeypatch.setattr(session(), "start", lambda what, brief: started.append((what, brief)))
        run(at.button(key="next_1_0").click())
    assert started == [("investigate", {"unit": STUDY, "analysis": de})]


def test_a_page_with_nothing_to_show_says_so_to_the_main_agent(talk):
    """It must not answer about gene sets that are still closed, or a result that is not there."""
    lead = scripted(say(talked("Call it first."), steps=[]), say(talked("There is none."), steps=[]), say(talked("There is none."), steps=[]))
    at = talk("c2", case_lead=lead)
    for page, unit, seen in (
            ("pathways", "c2", "The gene sets of c2, closed until c2 has a call."),
            ("contrasts", "", "The Contrasts page. It is empty, because this study holds no result for it yet."),
            ("more", "", "The More page. It is empty, because this study holds no result for it yet.")):
        at = ask(go(at, page), "What do I see here?")
        assert f"# On screen\n{seen}" in sent(lead.seen[-1]) and session().log.rows[-1]["unit"] == unit, page


# ------------------------------------------------------------------------------- when no model answers
FAILURES = {"no reply in time": TimeoutError("Request timed out."), "an API error": RuntimeError("529 overloaded_error"),
            "an empty reply": AIMessage(""), "nothing true": say(think("CPA3 is at 99.9 here.", "CPA3@c9"))}


@pytest.mark.req("ARCH-11.1-01", "CLAUDE-HR-05", "CLAUDE-CP-01")
@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_model_still_gets_an_answer_that_says_so_and_saves_nothing(talk, app_tree, failure):
    """c9 is the one call the build flagged for re-checking. The answer written by code keeps that flag."""
    with (app_tree / DEMO_ID / "interp" / "verdicts.csv").open() as f:
        assert [r["cluster"] for r in csv.DictReader(f) if r["verify"] == "TRUE"] == ["c9"]
    down = [True]
    lead = scripted(*[lambda _: FAILURES[failure] if down else say(fact("measured", "TCL1A@c8"))] * 6)
    at = run(talk("c9", case_lead=lead).toggle(key="rv_reveal_c9").set_value(True))
    at = ask(at, "what is c9?")
    said = plain(answer(at))
    assert BY_CODE in said and "CPA3 is a marker of c9: glm_coef 1.95" in said and "99.9" not in said
    assert "Fixed rules say this needs re-checking." in said
    assert notes() == [] and decisions() == {} and not cards(at)

    down.clear()                                          # the model is back
    run(at.button(key="retry_1").click())
    session().wait(60)
    assert BY_CODE not in answer(run(at)) and TCL1A in plain(answer(at))


@pytest.mark.req("CLAUDE-MEM-01", "CORP-A25")
@pytest.mark.parametrize("tab", ["markers", "pathways"])
def test_without_a_model_nothing_promises_a_draft_or_a_live_search(app_tree, tab):
    at = open_app("markers", cluster="c2")
    if tab == "pathways":
        at = go(accept(at, "c2"), tab)                    # gene sets open once the cluster has a call
    kept = decisions()
    at = ask(at, "override: it's a CAF")
    said = pane(at)
    assert f"{BY_CODE}: no model key" in plain(answer(at))
    assert not re.search(r"\b(saved|save|draft\w*|noted|recorded|live)\b", said, re.I), said
    assert not cards(at) and notes() == [] and decisions() == kept
    assert tab == "pathways" or not at.toggle(key="rv_calling_c2").disabled          # where the call can be made


@pytest.mark.req("ARCH-11.1-01", "CLAUDE-HR-05", "UI-2.1-02")
def test_without_a_model_an_answer_on_pathways_is_about_its_gene_sets(app_tree):
    """The gene-set rules flag c2 for re-checking and the marker rules do not, so the answer has to carry the first.
    No confidence word belongs to a page that names no cell type."""
    with (app_tree / DEMO_ID / "interp" / "enrichment.csv").open() as f:
        sets = [r["gene_set"].removeprefix("HALLMARK_").replace("_", " ").lower()
                for r in csv.DictReader(f) if r["cluster"] == "c2" and r["cluster_verify"] == "TRUE"]
    at = ask(go(accept(open_app("markers", cluster="c2"), "c2"), "pathways"), "what is active here?")
    said = plain(answer(at)).lower()
    assert any(s in said for s in sets), said
    assert "re-check" in said and "do not ask for a re-check" not in said and "confidence" not in said, said


# ------------------------------------------------------------------------------- only a tap saves
@pytest.mark.req("CLAUDE-MEM-01", "CLAUDE-MEM-02", "CLAUDE-MEM-03", "SKM-S6-01", "UI-5.1-02", "UI-5.3-07")
def test_a_drafted_call_is_saved_by_a_tap_and_as_the_card_reads(talk):
    """Words decide nothing, not even "save it". What the measurements say against the call stays beside it."""
    from panoscope.agent import memory, tools

    draft = dict(cluster="c8", action="override", call="B cells", basis="our CD20 stain")
    lead = scripted(use(("draft_decision", draft)), say(talked("Your call is on a card.")), say(fact("measured", "LILRA4@c8")))
    at = ask(talk(case_lead=lead), "c8 is B cells, from our CD20 stain")
    at = ask(at, "Save it.")
    said = pane(at)
    assert "Draft decision · nothing is saved yet c8: your own call" in said
    assert at.text_input(key="card1_words").label == "What it rests on. Check these words"         # a model typed them
    against = "measured but not markers of c8: BANK1, CD19, CD79A, CD79B, MS4A1, MZB1"
    assert "Kept on the record, pointing the other way" in said and against in said
    assert notes() == [] and decisions() == {}

    at.button_group(key="card1_kind").set_value("a paper")
    at.text_input(key="card1_words").input("CD20 in a published stain")
    at = run(at.button(key="card1_save").click())
    [note] = notes()
    assert (note.claim, note.type, note.scope, note.scope_ref.cluster, note.basis, note.author) == (
        "c8 is B cells (the biologist's call)", "celltype_override", "cluster", "c8", "paper", "Ana")
    assert note.created_at
    kept = decisions()["c8"]
    assert (kept["state"], kept["label"], kept["by"], kept["note_id"]) == ("OVERRIDDEN", "B cells", "Ana", note.id)
    assert [e["kind"] for e in memory.read_decisions(tools.memory_base_dir())] == ["note_created", "decision_overridden"]
    signed = Case.latest(DEMO_ID, "c8", "marker-analysis").decision
    assert signed["basis"] == "CD20 in a published stain" and against in signed["disagreement"][0]
    assert not cards(at) and "Saved your decision." in pane(at)
    assert at.button(key="rail_c8").label.startswith("✎") and "B cells" in at.button(key="rail_c8").label
    assert "literature check on your call: not looked up, so it cannot settle this" in screen_text(at)


def test_a_card_from_before_a_build_is_saved_only_after_another_look(talk):
    """The conversation draws itself each second while something runs, so a tap can come after it has found the new results."""
    from panoscope.data.study import Study

    draft = dict(cluster="c8", action="override", call="B cells", basis="our CD20 stain")
    at = ask(talk(case_lead=scripted(use(("draft_decision", draft)), say(talked("Your call is on a card.")))), "c8 is B cells, from our CD20 stain")
    built_again(Study.open(DEMO_ID), 1.5)
    at = run(at.button(key="card1_save").click())
    for at in (at, late(at.button(key="card1_save"))):
        assert CHANGED in screen_text(at) and decisions() == {} and cards(at) and at.button(key="card1_save").disabled
    run(looked(at).button(key="card1_save").click())
    assert decisions()["c8"]["label"] == "B cells"


def test_an_answer_that_began_before_a_build_says_so_and_takes_no_place_after_the_decision(talk):
    """It arrived as if it were about the new numbers, and its test opened a case on the old ones behind the signed one. The
    Summary then called a decision out of date that had just been made."""
    go_on = threading.Event()

    def begin(_):
        go_on.wait(60)
        return use(("run_test", {"test": "rival_markers", "settings": {"unit": "c8", "rival": "B_Cells"},
                                 "predictions": [{"explanation": "B cells", "expects": "supports"}]}))
    lead = scripted(begin, say(fact("measured", "LILRA4@c8")), say(fact("measured", "TCL1A@c8")))
    at, asked = talk(case_lead=lead), session()
    run(at.chat_input[0].set_value("Could c8 be B cells?"))
    built_again(asked.study, 1.5)
    at = run(looked(run(at)).toggle(key="rv_reveal_c8").set_value(True))
    at = run(at.button(key="rv_accept_c8").click())
    go_on.set()
    asked.wait(60)
    at = run(at)
    assert "LILRA4 is a marker of c8" in plain(answer(at)) and OLDER in plain(answer(at))
    assert "was built again, or was given a result, since this began" in sent(lead.seen[-1])
    [case] = Case.all(DEMO_ID)
    assert case.signed and case.opened["evidence"] == session().book.fingerprint
    assert OLDER not in answer(ask(at, "How strong is TCL1A?"))


@pytest.mark.req("CLAUDE-MEM-03")
def test_a_cell_type_given_on_another_page_is_saved_as_the_call_of_that_cluster(talk):
    """On Pathways it became the answer to that page's question, and the cluster kept its old cell type. The model says which
    of the two was given. A reading stays a reading, and its card says what it leaves as it is."""
    mine = dict(cluster="c2", action="override", call="Cancer-associated fibroblasts", basis="POSTN is all over it")
    read = {**mine, "call": "Matrix building", "decides": "reading"}
    lead = scripted(use(("draft_decision", mine)), use(("draft_decision", {**mine, "decides": "cell_type"}), ("draft_decision", read)),
                    say(talked("Both are on cards.")))
    at = go(accept(talk("c2", case_lead=lead), "c2"), "pathways")
    at = ask(at, "I call c2 cancer-associated fibroblasts, POSTN is all over it. This page I read as matrix building.")
    assert "say in 'decides' whether they gave the cell type of c2" in sent(lead.seen[1])
    said, leaves = pane(at), "This answers “Which programs are active?” for c2. It does not change the cell type of c2."
    assert "c2: your own call" in said and "c2: your own reading" in said and screen_text(at).count(leaves) == 1

    at = run(at.button(key="card2_save").click())
    assert decisions()["c2"]["state"] == "ACCEPTED" and Case.latest(DEMO_ID, "c2", "gene-set-analysis").decision["label"] == "Matrix building"
    run(at.button(key="card1_save").click())
    assert decisions()["c2"]["label"] == Case.latest(DEMO_ID, "c2", "marker-analysis").decision["label"] == mine["call"]


def test_a_card_that_leaves_a_page_undecided_does_not_say_that_it_answers_it(talk):
    lead = scripted(use(("draft_decision", dict(cluster="c2", action="defer", call="", basis="we wait for the stain", decides="reading"))),
                    say(talked("It is on a card.")))
    said = screen_text(ask(go(accept(talk("c2", case_lead=lead), "c2"), "pathways"), "Leave this open, we wait for the stain."))
    assert "This leaves “Which programs are active?” open for c2. It does not change the cell type of c2." in said


@pytest.mark.req("CLAUDE-MEM-02")
def test_a_discarded_draft_saves_nothing_and_says_so(talk):
    lead = scripted(use(("draft_decision", dict(cluster="c8", action="defer", call="", basis="we wait for the stain")),
                        ("draft_memory", dict(claim="TCL1A bleeds into its neighbours in this block", basis="own_validation"))),
                    say(talked("Both are on cards.")))
    at = ask(talk(case_lead=lead), "Leave c8, we wait for the stain. TCL1A bleeds into its neighbours in this block.")
    for card in ("card1", "card2"):
        at = run(at.button(key=f"{card}_drop").click())
    assert pane(at).count("Draft discarded. Nothing was saved.") == 2 and not cards(at)
    assert notes() == [] and decisions() == {} and at.button(key="rail_c8").label.startswith("○")


@pytest.mark.req("CLAUDE-MEM-04", "UI-5.2-05", "SKM-S6-01")
def test_a_drafted_note_reaches_other_studies_only_from_lab_notes(talk):
    """The card offers this cluster or this study. Going further is a step of its own, and the first note stays."""
    claim = "TCL1A bleeds into its neighbours in this block"
    lead = scripted(use(("draft_memory", dict(claim=claim, basis="convention", cluster="c8"))), say(talked("It is on a card.")))
    at = ask(talk(case_lead=lead), claim)
    where = at.button_group(key="card1_where")
    assert notes() == [] and (where.value, where.options) == ("only c8", ["only c8", "this study"])
    where.set_value("this study")
    at.text_area(key="card1_claim").input("TCL1A bleeds into its neighbours in this FFPE block")
    at.button_group(key="card1_basis").set_value("our own data")
    at = run(at.button(key="card1_save").click())
    [note] = notes()
    assert (note.claim, note.scope, note.scope_ref.cluster, note.basis, note.author) == (
        "TCL1A bleeds into its neighbours in this FFPE block", "dataset", None, "own_validation", "Ana")
    assert "Saved your note." in pane(at) and not cards(at)

    at = run(go(at, "summary").button(key="snav_labnotes").click())
    assert note.claim in screen_text(at)
    at.text_area(key=f"ln_text_{note.id}").input("TCL1A bleeds into neighbouring cells in FFPE")
    run(at.button(key=f"ln_save_{note.id}").click())
    [wider] = [n for n in notes() if n.id != note.id]
    assert (wider.claim, wider.scope, wider.author) == ("TCL1A bleeds into neighbouring cells in FFPE", "lab", "Ana")
    assert note in notes()


@pytest.mark.req("MEM-5-03", "ARCH-10.5-02")
def test_only_its_author_takes_a_note_back_with_a_reason_and_the_file_stays(talk):
    """A note that was wrong stood in use beside the one that corrects it, in the app and in every report, with no way back."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory, tools
    from panoscope.data.study import Study
    from panoscope.knowledge import packs
    from panoscope.ui import report

    first, second, base = "TCL1A is reliable in this block", "TCL1A is not reliable in this block", tools.memory_base_dir()
    drafts = [use(("draft_memory", dict(claim=c, basis="own_validation"))) for c in (first, second)]
    at = ask(talk(case_lead=scripted(drafts[0], say(talked("On a card.")), drafts[1], say(talked("On a card.")))), first)
    at = ask(run(at.button(key="card1_save").click()), second)
    assert f"An earlier note says the opposite: “{first}”. Its author can take it back on the Summary, under Lab notes." in screen_text(at)
    at = call_it(run(at.button(key="card2_save").click()), "c5", free="T cells")
    wrong, right = (next(n for n in notes() if n.claim == said) for said in (first, second))
    with cfg.use_study(Study.open(DEMO_ID)):           # CLEC4C was never measured, and a note made here holds here all the same
        bens, unmeasured = (memory.create_note(claim=f"{g} is patchy in this block", scope="dataset", basis="convention", subject_markers=(g,),
                                           note_type="marker_convention", attributed_to=by, base_dir=base, literature_search=lambda _q: ())
                        for g, by in (("LILRA4", "Ben"), ("CLEC4C", "Ana")))
    file = memory.corrections_dir(base) / f"{wrong.id}.json"
    before = file.read_bytes()

    at = run(go(at, "summary").button(key="snav_labnotes").click())
    page = screen_text(at)
    assert first in page and second in page and "Not used in any study" not in page
    assert "1 suggestion about your notes waits until you have looked at every supplied call" in page
    assert {k for k in widget_keys(at) if k.startswith("ln_back_")} == {f"ln_back_{n.id}" for n in (wrong, right, unmeasured)}
    assert "You saved this note with your call on c5. Reopen that call, and the note goes back with it." in page
    with pytest.raises(ValueError, match="only its author can take it back, and that is Ben"):
        packs.withdraw(bens.id, "Ana", "2030-01-01T00:00:00+00:00", "it is wrong", base_dir=base)

    at = run(at.button(key=f"ln_back_{wrong.id}").click())
    assert "Not taken back: say why it no longer holds." in screen_text(at) and first in screen_text(at).split("kept, but not used here")[0]
    at.text_input(key=f"ln_why_{wrong.id}").input("a second stain shows otherwise")
    used, kept = screen_text(run(at.button(key=f"ln_back_{wrong.id}").click())).split("kept, but not used here")
    assert second in used and first not in used
    assert first in kept and "does not apply here: it was withdrawn (a second stain shows otherwise)" in kept
    assert file.read_bytes() == before
    with cfg.use_study(Study.open(DEMO_ID)):
        said = str(report.build_report_from_sources())
    assert second in said and first not in said


@pytest.mark.req("MEM-5-03")
def test_a_note_that_a_colleague_repeats_is_still_its_authors_to_take_back(talk):
    """Ben said it for the whole lab in the same words. Ana's note then has no card of its own, and nobody asked her."""
    from panoscope.agent import memory, tools
    from panoscope.knowledge import levels

    claim, base = "TCL1A bleeds into its neighbours in this block", tools.memory_base_dir()
    lead = scripted(use(("draft_memory", dict(claim=claim, basis="own_validation"))), say(talked("On a card.")))
    at = run(ask(talk(case_lead=lead), claim).button(key="card1_save").click())
    [anas] = notes()
    levels.promote(anas.id, "lab", "Ben", "2030-01-01T00:00:00+00:00", {}, base_dir=base)
    at = run(go(at, "summary").button(key="snav_labnotes").click())
    assert f"Take your own note back: “{claim}”" in [e.label for e in at.expander]
    assert "Every note made from it goes back with it." in screen_text(at)
    at.text_input(key=f"ln_why_{anas.id}").input("a second stain shows otherwise")
    used, kept = screen_text(run(at.button(key=f"ln_back_{anas.id}").click())).split("kept, but not used here")
    assert claim not in used.split("used in this study")[1] and kept.count("it was withdrawn (a second stain shows otherwise)") == 2
    assert memory.active(notes()) == []


@pytest.mark.req("UI-5.2-05")
@pytest.mark.parametrize("tab", ["markers", "summary"])
def test_an_offer_to_decide_opens_the_form_and_decides_nothing(talk, tab):
    """Wherever the person has gone since the answer."""
    offer = say(fact("measured", "TCL1A@c8"), steps=[NextStep(text="Give your own call", action="decide")])
    at = go(ask(talk(case_lead=scripted(offer)), "what now?"), tab)
    at = run(at.button(key="next_1_0").click())
    assert at.toggle(key="rv_calling_c8").value and "rv_save_c8" in widget_keys(at)
    assert decisions() == {}


def test_an_offer_starts_what_it_was_made_for_whatever_page_is_open(talk, monkeypatch):
    began = []
    monkeypatch.setattr("panoscope.cases.session.Session.start", lambda self, what, brief: began.append((what, brief)))
    offer = say(fact("measured", "TCL1A@c8"), steps=[NextStep(text="Test it", action="start_investigation")])
    at = go(accept(talk(case_lead=scripted(offer)), "c8"), "pathways")
    at = go(ask(at, "is this real?"), "markers")
    run(at.button(key="next_1_0").click())
    assert began == [("investigate", {"unit": "c8", "analysis": "gene-set-analysis"})]


# ------------------------------------------------------------------------------- a call nobody asked to see
@pytest.mark.req("UI-5.3-01")
def test_a_call_nobody_asked_to_see_is_not_named(talk):
    """Not by the opening, not by a model that guesses it, and not to the model. Once shown, it is."""
    guess = say(fact("measured", "TCL1A@c8"), think("So these are dendritic cells.", "TCL1A@c8"))
    lead = scripted(guess, guess, say(fact("curated", "label@c8")))
    at = ask(talk(case_lead=lead), "why?")
    assert not re.search("dendritic", pane(at) + "".join(map(sent, lead.seen[:1])), re.I)
    at = ask(run(at.toggle(key="rv_reveal_c8").set_value(True)), "and now?")
    assert "The supplied label for c8 is Dendritic." in plain(answer(at))


# ------------------------------------------------------------------------------- one thread for each study
def test_a_new_call_moves_the_opening_on_and_keeps_what_was_said(app_tree):
    at = ask(open_app("markers", cluster="c2"), "what marks c2?")
    before = answer(at)
    at = call_it(at, "c2", free="CAF")
    assert "c2 is decided. More work on it opens a new case that continues this one." in pane(at)
    assert answer(at) == before


@pytest.mark.req("UI-2.1-01", "ARCH-13.1-01")
def test_the_thread_follows_the_person_and_stays_with_its_study(talk, app_tree):
    """The same thread on every page and after a refresh. Another study has its own, and coming back from it
    does not put an old figure on screen again."""
    shows = use(("show_figure", dict(figure="gene_map", gene="TCL1A")))
    at = ask(talk(case_lead=scripted(shows, say(fact("measured", "TCL1A@c8")))), "Where is TCL1A?")
    assert at.session_state["selected_markers"] == {"c8": ["TCL1A"]}
    thread = answer(at)
    for page in ("pathways", "summary", "markers"):
        if page == "pathways":
            accept(at, "c8")                              # gene sets open once the cluster has a call
        assert "Where is TCL1A?" in pane(go(at, page)) and answer(at) == thread, page

    root = str(app_tree.parent)
    at = open_app("markers", cluster="c1", study=(root, MINI_ID))
    assert "Where is TCL1A?" not in pane(at)
    at.session_state["_study"] = (root, DEMO_ID)
    at = go(at, "markers", "c1")
    assert "Where is TCL1A?" in pane(at)
    assert at.session_state["selected_cluster"] == "c1" and not at.session_state["selected_markers"].get("c8")


# ------------------------------------------------------------------------------- what it may cost
def test_a_reached_limit_is_said_and_can_be_raised_where_the_answer_says(talk):
    """Without a control the only way on was to edit a file."""
    at = talk(case_lead=scripted(say(think("So these cells differ from ordinary B cells.", "LILRA4@c8"))))
    session().ledger.add(5.0)
    at = ask(at, "Could c8 be B cells?")
    assert "spending limit of US$5.00 is reached; you can raise it under the conversation" in pane(at)
    assert at.get("popover")[0].proto.popover.label == "US\\$5.00 of US\\$5.00 used"
    assert at.button(key="conv_limit_go").disabled                      # nothing to set yet
    at = run(at.number_input(key="conv_limit").set_value(8.0))
    at = run(at.button(key="conv_limit_go").click())
    assert session().ledger.limit == 8.0 and at.get("popover")[0].proto.popover.label == "US\\$5.00 of US\\$8.00 used"
    assert "So these cells differ from ordinary B cells." in pane(ask(at, "Could c8 be B cells?"))


# ------------------------------------------------------------------------------- what the papers cannot say
@pytest.mark.req("CORP-A16", "PLAN-P3.4-02")
def test_a_type_the_papers_never_covered_cannot_be_settled_by_them(app_tree):
    """The study holds papers, but none was collected for this cell type. That is not the same as finding nothing."""
    library("pmid:10000001")
    at = call_it(open_app("markers", cluster="c9"), "c9", pick="B_Cells")
    line = next(x for x in screen_text(at).splitlines() if "literature check on your call" in x)
    assert "not looked up, so it cannot settle this" in line and "thin" not in line


@pytest.mark.req("CORP-A16", "PLAN-P3.4-02")
def test_a_gene_the_papers_never_covered_cannot_be_settled_by_them(talk):
    """The reader is told "TCL1A was never searched for, so this says nothing either way". The case has to say the same."""
    library("pmid:10000001")
    reader = scripted(use(("search_corpus", {"genes": ["TCL1A"]})), LiteratureFindings(gap="", looked_for_both_sides=True))
    at = run(talk(literature_reviewer=reader).button(key="cp_literature_c8").click())
    session().wait(60)
    line = next(x for x in screen_text(run(at)).splitlines() if x.startswith("what was tested"))
    assert "is thin" not in line and "TCL1A was never searched for, so this cannot settle it either way" in line, line


@pytest.mark.req("CORP-A16", "ARCH-8.1-02")
def test_a_gene_the_papers_never_covered_comes_with_an_offer_to_look_it_up(talk, monkeypatch):
    """One tap leads to where papers are collected, with the gene filled in. Nothing is spent by that tap."""
    from panoscope.ui import papers

    monkeypatch.setattr(papers.agent_loop, "has_model_key", lambda: True)
    monkeypatch.setattr(papers, "start", lambda *a, **k: pytest.fail("nobody asked to spend anything"))
    library("pmid:10000001")
    reader = scripted(use(("search_corpus", {"genes": ["TCL1A"]})), LiteratureFindings(gap="", looked_for_both_sides=True))
    at = run(talk(literature_reviewer=reader).button(key="cp_literature_c8").click())
    session().wait(60)
    assert run(at).button(key="cp_papers_c8").label == "Look for papers on TCL1A"
    session().models = models(literature_reviewer=scripted(use(("search_corpus", {"genes": ["SPIB"]})),
                                                           LiteratureFindings(gap="", looked_for_both_sides=True)))
    session().start("literature", {"unit": "c8", "question": "What is known of SPIB?"})          # a later question forgets no gene
    session().wait(60)
    offer = run(at).button(key="cp_papers_c8")
    assert offer.label == "Look for papers on TCL1A, SPIB"
    at = run(offer.click())
    assert at.session_state["active_page"] == "summary" and at.text_input(key=papers.K_GENES).value == "TCL1A, SPIB"
    assert at.number_input(key="papers_limit").value == 5.0 and not at.button(key="papers_more").disabled
