"""The case panel, and the check of the whole study that is drawn with it.

What was asked for must come back on screen, also when nothing was found. What would give away a call nobody
asked to see is held back, and the panel says so.
"""
from __future__ import annotations

import pytest

from panoscope.agent import config as cfg
from panoscope.agents.outputs import AuditFlags, LiteratureFindings, Objection, Objections, ReviewItem
from panoscope.cases.report import case_report, markdown
from panoscope.cases.session import Session
from panoscope.cases.store import STUDY, Case
from panoscope.data.study import Study
from panoscope.ui import data_access as da
from panoscope.ui.case_panel import UNCHECKED, case_html
from tests.agents.fakes import models, scripted, use
from tests.cases.test_session import yes
from tests.conftest import DEMO_ID, clear_all_caches
from tests.journeys.flow import accept, freeze, go, word
from tests.ui.screen import figure_values, open_app, run, screen_text, widget_keys
from tests.ui.test_conversation import WORDS, library
from tests.ui.test_results_page import add_edger


@pytest.fixture
def tap(app_tree, monkeypatch):
    """Taps a button with scripted models, waits for the work, and draws the page again."""
    def go(at, key, **roles):
        monkeypatch.setattr(da.session(), "models", models(claim_checker=yes(), **roles))
        run(run(at).button(key=key).click())
        da.session().wait(60)
        return run(at)
    return go


def test_the_study_check_says_where_to_look_first_and_gives_no_call_away(tap):
    """c9 is supplied as mast cells. Its row already says "c9", so the words beside it would tell."""
    flag = dict(clusters=["c9"], kind="rests_on_doubt", evidence=["TPSAB1@c9"],
                text="The mast cell call rests on genes that other cells carry too.")
    done = AuditFlags(considered=[f"c{i}" for i in range(1, 10)], review_order=[
        ReviewItem(cluster="c9", why="A mast cell call on few markers."), ReviewItem(cluster="c8", why="It sits beside c6 everywhere.")])
    at = tap(open_app("summary"), "sum_audit", study_auditor=scripted(use(("flag_conflict", flag)), done))
    said = screen_text(at)
    assert "worth looking at first" in said and "It sits beside c6 everywhere. (the agent’s reasoning, not checked)" in said
    assert "2 genes are markers of c9, strongest first: CPA3, CTSG." in said     # what its reason can be held against
    assert "mast cell call" not in said and said.count("Held back until somebody asks to see the supplied call of c9: it may give it away.") == 2

    # somebody who was not told the call has thought of the same type. That makes the auditor's words no guess.
    da.session().case("c9").explain("mast cells", False, "They carry CPA3.", ["CPA3@c9"], "investigator", "2026-12-24")
    at = open_app("markers", cluster="c9")
    assert "mast cell call" not in screen_text(at) and "untested mast cells" in screen_text(at)
    assert f"{flag['text']} (the agent’s reasoning, not checked)" in screen_text(run(at.toggle(key="rv_reveal_c9").set_value(True)))


@pytest.mark.req("ARCH-17-01")
def test_what_an_agent_filed_says_that_nobody_checked_it(app_tree):
    """What it wrote with an explanation always said so. An open question and its reason did not, and read like findings."""
    at, case = open_app("markers", cluster="c8"), da.session().case("c8")
    case.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", "2026-12-24")
    case.append("open_question", "investigator", dict(question="Is it one kind of cell?", why_open="It is off the panel.",
                                                      settled_by="Protein staining.", explanations=["e1"]), "2026-12-24")
    said = screen_text(run(at))
    for x in ("It would account for TCL1A.", "Not tested because: It is off the panel.", "Is it one kind of cell?"):
        assert f"{x} (the agent’s reasoning, not checked)" in said, x


def test_the_tests_of_a_case_say_that_they_read_a_part_of_the_cells(app_tree):
    """The demo exports the genes of a quarter of its cells. An answer from a part must not pass for one from all."""
    at, s = open_app("markers", cluster="c8"), da.session()
    asked, case = {"unit": "c8", "rival": "B_Cells"}, s.case("c8")
    case.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", "2026-12-24")
    case.predict("e1", "rival_markers", asked, "supports", "investigator", "2026-12-24")
    s.bench.run(case, "rival_markers", asked, "investigator")
    assert screen_text(run(at)).count("reads at most 40,946 of the 158,379 cells: those with exported genes.") == 1


def test_each_flag_of_the_study_check_is_tested_with_one_tap(tap, monkeypatch):
    """On its first cluster, in the flag's own words. One that is held back offers no tap, and without a model none works."""
    def flag(text: str, *clusters: str) -> tuple:
        return "flag_conflict", dict(clusters=[*clusters], kind="follows_neighbours", evidence=[f"markers@{c}" for c in clusters], text=text)

    no_model, near = da.session().models, "Both follow the cells beside them more than their own markers."
    lead = scripted(use(flag(near, "c6", "c8"), flag("The mast cell call rests on its neighbours.", "c9")),
                    AuditFlags(considered=[f"c{i}" for i in range(1, 10)], review_order=[]))
    at, began = tap(open_app("summary"), "sum_audit", study_auditor=lead), []
    assert "Held back until somebody asks to see the supplied call of c9: it may give it away." in screen_text(at)
    [test] = [b for b in at.button if b.key.startswith("sum_flag_")]
    assert test.label == "Test it on c6" and not test.disabled
    monkeypatch.setattr(da.session(), "start", lambda what, brief: began.append((what, brief)))
    run(test.click())
    assert began == [("investigate", {"unit": "c6", "explanation": f"From a check of all the calls: {near}"})]

    monkeypatch.setattr(da.session(), "models", no_model)
    [test] = [b for b in run(at).button if b.key.startswith("sum_flag_")]
    assert test.disabled and test.help == f"This needs a model: {no_model.why_not()}."


def test_a_search_without_any_papers_says_that_nothing_was_checked(tap):
    at = tap(open_app("markers", cluster="c9"), "cp_literature_c9")
    assert "Not checked: no papers have been collected for this study." in screen_text(at)


def _quotes(*more):
    said = dict(paper="pmid:10000001", quote=WORDS, stance="for", names=["LILRA4"], tissue="tonsil", species="human", assay="unknown")
    return scripted(use(("search_corpus", {"genes": ["LILRA4"]})), use(("read_paper", {"paper": "pmid:10000001"})),
                    use(("submit_quote", said)), LiteratureFindings(gap="", looked_for_both_sides=True), *more)


def test_a_paper_is_quoted_in_the_same_words_on_the_page_and_in_the_report_while_the_call_is_hidden(tap):
    """c8 is supplied as dendritic cells. Whoever read the paper was never told that, so what it says gives nothing away, and
    holding it back would. A test that the Challenger chose does: it was told the call."""
    library("pmid:10000001")
    at = tap(open_app("markers", cluster="c8"), "cp_literature_c8", literature_reviewer=_quotes())
    case = Case.latest(DEMO_ID, "c8", "marker-analysis")
    case.append("objection", "challenger", dict(kind="rival", text="Other cells carry this.", evidence=["TCL1A@c8"], settled_by="a test",
                                                withdraw_if="It does not hold.", matters="most", id="o1", state="open", tests=[]), "2026-12-24")
    case.predict("o1", "rival_markers", {"unit": "c8", "rival": "Dendritic"}, "supports", "challenger", "2026-12-24")
    case.record_test("rival_markers", {"unit": "c8", "rival": "Dendritic"}, dict(
        test="rival_markers", version="1", subject="c8", outcome="supports", missing=[], numbers=[], settings=[],
        summary="The markers of dendritic cells peak here."), "test:1", "code", "2026-12-24")
    page, report = screen_text(run(at)), markdown(case_report(Study.open(DEMO_ID), "c8", "marker-analysis"))
    for said in (page, report):
        assert f"“In human tonsil, {WORDS}.”" in said and "1 checked statement from 1 paper: 1 for" in said
        assert "markers of dendritic cells peak" not in said


def test_a_question_that_was_never_looked_up_stands_on_the_page_too(app_tree):
    """It was asked and stopped, or the app was closed, before its turn came. The report names it."""
    at = open_app("markers", cluster="c8")
    da.session().case("c8").append("literature_question", "biologist", {"question": "Do pericytes carry TCL1A?"}, "2026-12-24")
    said = "Asked, but not looked up: Do pericytes carry TCL1A?"
    assert said in screen_text(run(at)) and said in markdown(case_report(Study.open(DEMO_ID), "c8", "marker-analysis"))


@pytest.mark.req("CORP-A12")
def test_a_second_tap_on_look_for_papers_costs_nothing_and_says_so(tap):
    library("pmid:10000001")
    lit = _quotes()
    at = tap(open_app("markers", cluster="c8"), "cp_literature_c8", literature_reviewer=lit)
    asked = len(lit.seen)
    said = screen_text(run(at.button(key="cp_literature_c8").click()))
    assert len(lit.seen) == asked and "These papers were already searched for this question. What they say is in the case." in said


def test_a_check_that_failed_stands_beside_the_last_whole_one(tap):
    flag = dict(clusters=["c1", "c5"], kind="same_identity", evidence=["KRT8@c1", "KRT8@c5"], text="These carry the same markers.")
    done = AuditFlags(considered=[f"c{i}" for i in range(1, 10)], review_order=[ReviewItem(cluster="c8", why="It sits beside c6 everywhere.")])
    at = tap(open_app("summary"), "sum_audit", study_auditor=scripted(use(("flag_conflict", flag)), done))
    said = screen_text(tap(at, "sum_audit", study_auditor=scripted(RuntimeError("overloaded"))))
    for x in (flag["text"], "It sits beside c6 everywhere.", "Study check finished. 1 thing flagged.",
              "A later check did not finish: the model could not be reached (RuntimeError). 0 things flagged."):
        assert x in said, x


@pytest.mark.req("UI-5.3-04")
def test_one_tap_gets_a_second_opinion_and_it_stays_in_the_case(tap):
    """c9 is the flagged call. The objection is written down, and decides nothing."""
    against = Objections(no_material_objection=False, objections=[Objection(
        kind="depends_on_doubtful_call", text="TPSAB1 marks another cluster.", evidence=["TPSAB1@c9"], settled_by="staining",
        withdraw_if="A stain shows it in these cells.", matters="most")])
    at = run(open_app("markers", cluster="c9").toggle(key="rv_reveal_c9").set_value(True))
    at = tap(at, "cp_challenge_c9", challenger=scripted(against))
    said = screen_text(at)
    assert "the case against" in said and against.objections[0].text in said
    assert da.decisions() == {} and da.verdict_for("c9").verify


def test_a_cluster_that_was_put_off_does_not_say_what_another_is_called(app_tree):
    """On its decision card, and in the Word file. The Investigator, who asked, was told the calls of the other clusters."""
    at, s = open_app("markers", cluster="c8"), da.session()
    s.case("c8").append("open_question", "investigator", dict(question="Is this signal from the B cells of c6?", why_open="They touch.",
                                                              settled_by="Staining.", explanations=[]), "2026-12-24")
    for u in s.book.units:
        s.decide(u, "defer")
    page, text = screen_text(run(at)), word(freeze(open_app("summary")))
    for said in (page, text):
        assert "Is this signal from the B cells of another cluster? Staining." in said and "B cells of c6" not in said


def test_an_objection_may_guess_what_another_cluster_is(app_tree):
    """The Challenger is told the call on c8 alone. Holding back what it says of c9 would tell that it is right."""
    s = Session(Study.open(DEMO_ID), models())
    case = s.case("c8")
    case.append("objection", "challenger", dict(kind="rival", text="TCL1A marks other cells too.", evidence=["TCL1A@c8"], settled_by="staining",
                                                withdraw_if="c9 were no mast cells.", matters="most", id="o1", state="open", tests=[]), "2026-12-24")
    said = case_html(case, s.book.for_reader({"c9"}), "c8")
    assert f"It would be withdrawn if: c9 were no mast cells.{UNCHECKED}" in said and "Held back" not in said
    said = case_html(case, s.book.for_reader({"c8", "c9"}), "c8")
    assert "mast cells" not in said and said.count("Held back until somebody asks to see the supplied call of c8: it may give it away.") == 2


def test_a_reading_of_the_whole_study_is_worded_as_one(app_tree, monkeypatch):
    """Contrasts, with every cluster at once. Nobody supplied a call there, so nobody can have accepted one."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    de = "differential-expression"
    with cfg.use_study(Study.open("synthetic_multisample_fixture")) as study:
        at = open_app("contrasts", cluster="c1", study=(str(study.data_root), study.id))
        at = run(at.button_group(key=f"res_about_{de}_c1").set_value("The whole study"))
        said = screen_text(at)
        assert "what was tested · the whole study" in said and "Nothing has been tested for the whole study yet." in said
        assert at.button(key="cp_investigate_study").label == "Test this result"
        da.session().case(STUDY, de).explain("one sample drives it", False, "It would.", ["condition:tissue"], "investigator", "2026-12-24")
        run(run(at).button(key=f"cp_sign_{de}_study").click())
        assert "Ana agreed with this reading. The case is frozen as it was then." in screen_text(at)
        assert "This reading is signed. More work on it opens a new case" in screen_text(at)


def test_a_signed_case_says_that_the_results_changed_also_when_nothing_was_tested(app_tree):
    def said(at) -> str:
        return screen_text(at).split("what was tested · c8", 1)[1]

    at = accept(open_app("markers", cluster="c8"), "c8")
    assert "Out of date" not in said(at)
    table, was = app_tree / DEMO_ID / "inputs" / "markers_top.csv", "TCL1A,c8,1.87839818449647"
    assert was in table.read_text()
    table.write_text(table.read_text().replace(was, "TCL1A,c8,1.5"))
    (app_tree / DEMO_ID / "manifest.json").touch()                       # as a rebuild does
    clear_all_caches()
    now = said(open_app("markers", cluster="c8"))
    assert "Out of date: this study’s results have changed since. Nothing was tested before it was signed." in now


def test_a_reading_from_before_a_build_is_signed_only_after_another_look(app_tree):
    from tests.test_ui_cache_keys import CHANGED, built_again
    from tests.ui.screen import late, looked

    at = go(accept(open_app("markers", cluster="c2"), "c2"), "pathways")
    da.session().case("c2", "gene-set-analysis").explain("a stress response", False, "It would.", ["EPCAM@c2"], "investigator", "2026-12-24")
    at = go(at, "pathways")
    for key in ("cp_sign_gene-set-analysis_c2", "cp_defer_gene-set-analysis_c2"):
        built_again(Study.open(DEMO_ID), 1.5 if "sign" in key else 1.4)
        at = late(run(at.button(key=key).click()).button(key=key))           # a double click
        assert CHANGED in at.warning[0].value and at.button(key=key).disabled
        assert not Case.latest(DEMO_ID, "c2", "gene-set-analysis").signed
        at = looked(at)
    run(at.button(key="cp_sign_gene-set-analysis_c2").click())
    assert Case.latest(DEMO_ID, "c2", "gene-set-analysis").signed


def test_a_case_that_was_changed_on_disk_is_not_signed_and_says_so_once(app_tree):
    """The person is told, and goes on in a new case. The changed one stays where it is, and the Summary keeps naming it."""
    at = go(accept(open_app("markers", cluster="c2"), "c2"), "pathways")
    case = da.session().case("c2", "gene-set-analysis")
    case.explain("a stress response", False, "It would.", ["EPCAM@c2"], "investigator", "2026-12-24")
    case.path.write_text(case.path.read_text().replace("a stress response", "an immune response"))
    at = run(go(at, "pathways").button(key="cp_sign_gene-set-analysis_c2").click())
    assert not at.exception and "was changed or taken out after it was written" in at.error[0].value
    assert "A new case was opened in its place: look again, then decide" in at.error[0].value
    at = go(at, "pathways")
    assert "cp_sign_gene-set-analysis_c2" not in widget_keys(at) and "cp_investigate_c2" in widget_keys(at)      # looked at again first
    da.session().case("c2", "gene-set-analysis").explain("a stress response", False, "It would.", ["EPCAM@c2"], "investigator", "2026-12-24")
    at = run(go(at, "pathways").button(key="cp_sign_gene-set-analysis_c2").click())
    assert not at.error and Case.latest(DEMO_ID, "c2", "gene-set-analysis").signed
    assert [w.value for w in go(at, "summary").warning] == [
        f"Entry 1 of case {case.id} was changed or taken out after it was written, so nothing in that case can be relied on"]


def test_a_reading_that_went_out_is_left_undecided_only_with_a_reason_and_there_is_a_field_for_it(app_tree):
    at, key = accept(open_app("markers", cluster="c2"), "c2"), "gene-set-analysis_c2"
    s = da.session()
    for name in ("a stress response", "an immune response"):          # signed and reported, then looked at again
        s.case("c2", "gene-set-analysis").explain(name, False, "It would.", ["EPCAM@c2"], "investigator", "2026-12-24")
        if name.startswith("a "):
            assert f"cp_why_{key}" not in widget_keys(go(at, "pathways"))
            s.decide("c2", "accept", analysis="gene-set-analysis", basis="our own data")
            s.record_report("v1")
    at = go(at, "pathways")
    assert at.button(key=f"cp_defer_{key}").disabled
    run(at.text_input(key=f"cp_why_{key}").input("The stain was read wrongly."))
    run(at.button(key=f"cp_defer_{key}").click())
    assert not at.error and not at.exception
    done = Case.latest(DEMO_ID, "c2", "gene-set-analysis")
    assert done.decision["action"] == "defer" and "The stain was read wrongly." in done.of("note")[0].data["text"]


def test_the_page_of_a_cluster_says_when_its_call_is_not_the_signed_one(app_tree):
    da.session().decide("c8", "override", label="B cells", basis="our stain")
    path = app_tree / DEMO_ID / "interp" / "review_state.json"
    assert not open_app("markers", cluster="c8").warning
    path.write_text(path.read_text("utf-8").replace("B cells", "Mast Cells"), "utf-8")
    at = open_app("markers", cluster="c8")
    case = Case.latest(DEMO_ID, "c8", "marker-analysis")
    said = f"c8: the decision in use is not the one that was signed ({case.id}). Reopen it and decide again."
    assert [w.value for w in at.warning] == [said]
    assert [w.value for w in run(at.button(key=f"cp_recheck_{case.id}").click()).warning] == [said, said]


def test_a_reading_typed_for_one_analysis_is_no_reading_of_another(app_tree, tmp_path):
    """Both panels are about c2. A call that changes later sends a signed reading back for another look."""
    add_edger(app_tree, tmp_path)
    at = accept(open_app("markers", cluster="c2"), "c2")
    for a in ("gene-set-analysis", "differential-expression"):
        da.session().case("c2", a).explain("a stress response", False, "It would.", ["EPCAM@c2"], "investigator", "2026-12-24")
    at = go(at, "pathways")
    run(at.text_input(key="cp_own_gene-set-analysis_c2").input("Mostly stress"))
    assert "Mostly stress" not in [x.value for x in go(at, "contrasts").text_input]
    run(go(at, "pathways").button(key="cp_sign_gene-set-analysis_c2").click())
    assert "The cell type of c2 has changed" not in screen_text(at)
    da.session().decide("c2", "override", label="Pericytes", basis="our stain")
    assert "The cell type of c2 has changed since this was signed." in screen_text(go(at, "pathways"))


@pytest.mark.req("UI-5.3-03")
def test_pictures_kept_with_a_case_can_be_shown_again_as_they_were(app_tree):
    """From the Summary too, where no picture is drawn. Nothing about them is worked out again: they are set, and drawn."""
    at = open_app("markers", cluster="c8", markers="LILRA4,SPIB", density_one_scale=True)
    at = run(run(at.radio(key="bin_um_global").set_value(50)).button(key="keep_view_c8").click())
    [again] = [k for k in widget_keys(at) if k.startswith("cp_view_")]
    assert at.button(key=again).label == "Show again: LILRA4, SPIB, in bins of 50 µm, on one colour scale"

    at = open_app("summary", sum_active_section="c8")
    assert again in widget_keys(at), sorted(widget_keys(at))
    at = run(at.button(key=again).click())
    figures = figure_values(at)
    assert {"pano_density_gene_LILRA4_50", "pano_density_gene_SPIB_50"} <= set(figures), sorted(figures)
    assert at.toggle(key="density_one_scale").value and at.radio(key="bin_um_global").value == 50
