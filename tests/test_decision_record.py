"""What a decision leaves behind, and what it must never touch (interface-design §5).

A decision is kept twice. The signed case holds what it rested on, and never changes (cases/store.py). The list
of decisions holds what stands now (pipeline/decisions.py). Expected values come from the demo's committed
verdicts.csv or from the design's own lists, never from the code under test.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from panoscope.agent import config as cfg
from panoscope.agent import memory
from panoscope.agent.tools import memory_base_dir
from panoscope.agent.types import Citation, Tension
from panoscope.agents.evidence import Book
from panoscope.agents.outputs import Statement
from panoscope.cases import view
from panoscope.cases.report import case_report, markdown
from panoscope.cases.session import Session
from panoscope.cases.store import Case, CaseError
from panoscope.corpus.store import Corpus, CorpusVersion
from panoscope.data.study import Study
from panoscope.knowledge import track
from panoscope.pipeline import decisions as D
from panoscope.pipeline import store
from panoscope.tests_library.base import Outcome, TestResult
from panoscope.ui import data_access as da
from tests.agents.fakes import models, scripted, use
from tests.cases.test_session import challenge, investigation, say, yes
from tests.conftest import DEMO_ID, MINI_ID, clear_all_caches
from tests.ui.screen import open_app, run, screen_text

AT = "2026-11-09T00:00:00"


@pytest.fixture
def study(app_tree):
    """The test's own copy of the demo. Decisions are written into it."""
    with cfg.use_study(Study.open(DEMO_ID)) as study:
        assert study.dir.is_relative_to(app_tree)
        yield study


@pytest.fixture
def s(study):
    return Session(study, models(), by="Ana")


@pytest.fixture
def a_paper_disagrees(monkeypatch):
    """Whatever call is drafted, one paper held is against it."""
    draft, paper = memory.draft_note, Citation(pmid="30000009", title="", authors="", year=2020, journal="",
                                               stance="dissent", is_real=True)
    monkeypatch.setattr(memory, "draft_note", lambda **k: replace(draft(**k), tension=Tension((), (paper,), False, "", "")))


def _supplied(study) -> dict[str, dict[str, str]]:
    with (study.interp / "verdicts.csv").open() as f:
        return {r["cluster"]: r for r in csv.DictReader(f)}


# --------------------------------------------------------------------------- the computed reading
@pytest.mark.req("UI-5.8.7-01")
def test_no_decision_moves_the_computed_reading(study, s) -> None:
    """Every file the build wrote stays as it was, and so does every number read from them. A report needs
    each of its clusters decided."""
    def built() -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in (study.interp / "verdicts.csv", *(study.interp / "records").rglob("*.json"))}

    before, supplied = built(), _supplied(study)
    s.reveal("c1")
    s.decide("c1", "accept")
    s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    s.decide("c5", "defer")
    assert built() == before and len(before) > 9
    assert [(v.cluster, v.cell_type, v.confidence, v.confidence_score, v.verify) for v in da.all_verdicts()] == [
        (c, r["cell_type"], r["confidence"], float(r["confidence_score"]), r["verify"] == "TRUE") for c, r in supplied.items()]
    assert D.export_refusal(["c1", "c3", "c5"], da.decisions()) is None
    assert D.export_refusal(list(supplied), da.decisions()).endswith("still OPEN: c2, c4, c6, c7, c8, c9")


@pytest.mark.req("UI-5.2-07", "UI-5.8.7-01")
def test_a_changed_result_marks_a_decision_as_older_and_takes_nothing_back(study, s) -> None:
    """The case names the results it was made on, by their fingerprint."""
    def line() -> view.Line:
        return next(x for x in view.board(Book(study)) if x.unit == "c8")

    s.reveal("c8")
    s.decide("c8", "accept")
    assert not line().out_of_date
    table = study.inputs / "markers_top.csv"
    text, was = table.read_text(), "TCL1A,c8,1.87839818449647"
    assert text.count(was) == 1
    table.write_text(text.replace(was, "TCL1A,c8,1.5"))
    clear_all_caches()
    now = line()
    assert now.out_of_date and (now.decided, now.label, now.by) == ("accepted", "Dendritic", "Ana")
    assert da.effective_call("c8") == "Dendritic"
    assert "The study has changed since this was signed." in markdown(case_report(study, "c8", "marker-analysis"))


# --------------------------------------------------------------------------- the record itself
@pytest.mark.req("UI-5.4-01")
def test_a_decision_keeps_what_the_design_asks_for(study, s) -> None:
    """Every field of the design's record but the exhibits, each where it is kept now."""
    case = s.decide("c3", "override", label="T_Cells", basis="our CD3 stain", against=["CD68@c3"])
    sealed, now, supplied = case.decision, D.current()["c3"], _supplied(study)["c3"]
    # id, dataset, unit, workflow_id
    assert (case.id, case.opened["study"], case.subject, case.analysis) == (
        "marker-analysis--c3--001", DEMO_ID, "c3", "marker-analysis")
    # actor, decision, final_call, and why
    assert (sealed["person"], sealed["action"], sealed["label"], sealed["basis"]) == ("Ana", "override", "T_Cells", "our CD3 stain")
    # claim_ref: the results it was made on, and the supplied call as it was read
    assert sealed["evidence"] == s.book.fingerprint
    assert sealed["verdict"] == {"label": supplied["cell_type"], "band": supplied["confidence"], "verify": False}
    # ts, reason_codes: the list of what stands now says the same as the signed case
    assert (now["state"], now["label"], now["by"], now["at"], now["reason_codes"]) == (
        "OVERRIDDEN", "T_Cells", "Ana", case.entries[-1].at, sealed["codes"])
    # note_ids
    note = memory.get_note(now["note_id"])
    assert (note.subject_cell_type, note.scope_ref.cluster, note.basis, note.author) == ("T_Cells", "c3", "own_validation", "Ana")
    # argument_digest: what pointed the other way, worded as it was then
    assert sealed["disagreement"] == [sealed["facts"]["CD68@c3"]] and "CD68" in sealed["disagreement"][0]
    # supersedes
    again = s.decide("c3", "defer")
    assert again.opened["continues"] == case.id and Case.load(DEMO_ID, case.id).decision == sealed
    assert D.current()["c3"]["state"] == "DEFERRED" and da.effective_call("c3") is None


@pytest.mark.req("UI-5.4-02")
def test_reason_codes_are_a_closed_list_that_code_fills_in(study, s, a_paper_disagrees) -> None:
    """Nobody picks a reason. Each code comes from what was on record, and stands for one sentence in the report."""
    def codes(unit: str, action: str, **how: str) -> set[str]:
        return set(s.decide(unit, action, **how).decision["codes"])

    assert set(D.REASON_CODES) == {"OFFPANEL_CANON", "MIXED_CELLS", "OWN_VALIDATION", "LAB_CONVENTION", "SPILLOVER",
                                   "LIT_CONTRADICTS", "THIN_EVIDENCE", "NEEDS_ASSAY"}
    with pytest.raises(ValueError, match="not a reason code: TISSUE_CONTEXT"):
        D.defer("c1", by="Ana", at=AT, reason_codes=("TISSUE_CONTEXT",))

    for unit in ("c1", "c9"):
        s.reveal(unit)
    assert codes("c1", "accept") <= {"OFFPANEL_CANON"}
    assert {"THIN_EVIDENCE", "OWN_VALIDATION"} <= codes("c9", "accept", basis="toluidine blue")
    assert {"LAB_CONVENTION", "LIT_CONTRADICTS"} <= codes("c2", "override", label="CAF", basis="our name", kind="convention")
    assert "OFFPANEL_CANON" in codes("c3", "defer") and s.book.gene("CSF1R", "c3").state == "never_measured"
    assert "OFFPANEL_CANON" not in codes("c6", "defer")                # every marker of B cells is on this panel

    case = s.case("c5")                                        # two invented results, filed as the bench files its own
    case.explain("signal from elsewhere", True, "It would account for IL7R.", ["IL7R@c5"], "investigator", AT)
    for test in ("mixture", "neighbour_bleed"):
        found = TestResult(test, "1", "c5", Outcome.SUPPORTS, "Found.")
        case.predict("e1", test, {}, "supports", "investigator", AT)
        case.record_test(test, {}, asdict(found), s.book.add_test(found, ("c5",)).id, "code", AT)
    s.reveal("c5")
    assert {"MIXED_CELLS", "SPILLOVER"} <= codes("c5", "accept")
    said = markdown(case_report(study, "c5", "marker-analysis"))
    assert D.REASON_CODES["MIXED_CELLS"] in said and D.REASON_CODES["SPILLOVER"] in said


def test_a_supplied_label_in_other_words_loses_nothing_from_the_record(study) -> None:
    """The lab's list says T_Cells, and this study's labels say "T cells"."""
    labels = study.interp / "annotation.json"
    labels.write_text(labels.read_text().replace("T_Cells", "T cells"))
    s = Session(Study.open(DEMO_ID), models(), by="Ana")
    assert "OFFPANEL_CANON" in s.decide("c5", "defer").decision["codes"] and s.book.supplied("c5") == "T cells"    # CD3D
    s.reveal("c3")
    said = markdown(case_report(study, "c3"))
    assert "T cells was set against the supplied call, Macrophages" in said and "Of 7 reference markers for T Cells, " in said


def test_an_accepted_call_without_a_list_says_so_in_the_record(study) -> None:
    """The supplied label itself may be a name that no list here has. Nothing is said while it is put off unseen."""
    labels = study.interp / "annotation.json"
    labels.write_text(labels.read_text().replace("Stromal", "Fibroblasts"))
    s = Session(Study.open(DEMO_ID), models(), by="Ana")
    s.decide("c2", "defer")
    assert "no reference marker list" not in markdown(case_report(study, "c2"))
    s.reveal("c2")
    s.decide("c2", "accept", basis="our stain")
    assert ": Fibroblasts\n  - There is no reference marker list for Fibroblasts here, so the rules cannot judge it.\n" in markdown(case_report(study, "c2"))


@pytest.mark.req("UI-5.5-01", "UI-5.2-03")
def test_the_argument_is_sealed_with_the_decision(study) -> None:
    """What was considered, where the tests left it and what is still open are frozen, and every reference in it
    has its wording. Later work goes into a new case."""
    s = Session(study, models(investigator=scripted(*investigation()), challenger=scripted(*challenge()),
                              claim_checker=yes()), by="Ana")
    s.start("investigate", {"unit": "c8"})
    s.wait()
    case = s.decide("c8", "defer")
    sealed = case.decision
    assert [(x["name"], x["status"]) for x in sealed["standing"]] == [
        ("plasmacytoid dendritic cells", "survived testing"), ("B cells", "argued against"),
        ("signal from neighbouring B cells", "argued against")]
    cited = {i for x in sealed["standing"] for i in (*x["evidence"], *(test for test, _ in x["tests"]))}
    assert len(cited) == 4 and cited <= set(sealed["facts"]) and all(sealed["facts"].values())
    assert "Would CLEC4C separate these cells?" in sealed["open"] and "NEEDS_ASSAY" in sealed["codes"]
    assert sealed["basis"] == f"Would CLEC4C separate these cells? Protein staining. {view.NOT_CHECKED}"

    later = s.case("c8")
    with pytest.raises(CaseError, match="signed"):
        case.append("note", "biologist", {"text": "one more thing"}, AT)
    assert later.opened["continues"] == case.id and Case.load(DEMO_ID, case.id).decision == sealed


@pytest.mark.req("UI-5.3-03")
def test_what_was_drawn_is_kept_with_the_case_and_printed_with_the_decision(study, s) -> None:
    """What was drawn and how it was set, with the evidence behind it, and no picture. A signed case takes no more."""
    drawn = {"view": "markers", "subject": ["LILRA4", "SPIB"], "bin_um": 50, "sample": "", "one_scale": True}
    s.keep_view("c8", drawn)
    s.keep_view("c8", drawn)                                      # pressed twice, kept once
    case = Case.latest(DEMO_ID, "c8", "marker-analysis")
    assert [e.data for e in case.of("view")] == [{**drawn, "evidence": s.book.fingerprint}]
    s.reveal("c8")
    s.decide("c8", "accept", basis="our CD123 stain")
    printed = markdown(case_report(study, "c8"))
    assert "LILRA4, SPIB, in bins of 50 µm, on one colour scale. Kept 20" in printed and s.book.fingerprint[:12] in printed


# --------------------------------------------------------------------------- what follows a decision
@pytest.mark.req("UI-5.1-02")
def test_a_note_on_its_own_writes_no_decision_and_no_model_is_asked(study) -> None:
    """An override note with no decision behind it was made before decisions had a record. It still counts as the
    call, and nothing is written to say that somebody decided."""
    memory.create_note(claim="c3 is Fooblast", scope="cluster", basis="own_validation", cluster="c3",
                       subject_cell_type="Fooblast", note_type="celltype_override", dataset=DEMO_ID,
                       literature_search=lambda _q: ())
    assert store.load_decisions(DEMO_ID) == {} and Case.all(DEMO_ID) == []
    assert (da.decision("c3")["state"], da.effective_call("c3")) == ("OVERRIDDEN", "Fooblast")
    src = Path(D.__file__).read_text()
    assert not any(w in src for w in ("anthropic", "agent.loop", "agent import loop", "agents.models"))


@pytest.mark.req("UI-5.3-08")
def test_the_cross_cluster_check_follows_every_decision(study, s) -> None:
    """Calling c3 T cells makes two clusters share a call, which the check must say. So must a cluster put off."""
    supplied = _supplied(study)
    assert supplied["c5"]["cell_type"] == "T_Cells" and len({r["cell_type"] for r in supplied.values()}) == len(supplied)
    assert da.holistic().set_is_coherent
    s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    s.decide("c1", "defer")
    now = da.holistic()
    assert not now.set_is_coherent and any("c3, c5 all carry T Cells" in n for n in now.coherence_notes)
    assert "Left undecided (deferred): c1." in now.coherence_notes


@pytest.mark.req("ARCH-10.6-02", "CORP-A11")
def test_a_call_against_a_paper_is_logged_with_the_paper_and_the_corpus(study, s, a_paper_disagrees, monkeypatch) -> None:
    """The signed case is only ever added to. It names the paper a call went against and the papers it came from, and
    the report says both."""
    held = Corpus(version=CorpusVersion(study=study.id, conditions=(), reference=(), generator="a test",
                                        query_log_hash="one", built_at="2026-12-20"))
    monkeypatch.setattr(Session, "corpus", held)
    signed = s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    assert "LIT_CONTRADICTS" in signed.decision["codes"]
    row = signed.path.read_text().splitlines()[-1]
    assert "30000009" in row and held.version.content_hash in row and "2026-12-20" in row, row
    said = markdown(case_report(study, "c3", "marker-analysis"))
    assert "A paper held disagrees with this call" in said and f"version {held.version.known_as}" in said


@pytest.fixture
def note_from_elsewhere(study):
    known = {"disease_state": "breast cancer", "fixation": "FFPE", "segmentation": "nucleus", "method": "jazzPanda"}
    for sid in (DEMO_ID, MINI_ID):                      # an unknown condition would keep the note away from this study
        path = study.dir.parent / sid / "manifest.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | known))
    clear_all_caches()
    return memory.create_note(claim="CD4 marks T cells in our hands", scope="lab", basis="own_validation", dataset=MINI_ID,
                              note_type="marker_convention", subject_cell_type="T_Cells", subject_markers=["CD4"],
                              literature_search=lambda _q: (), base_dir=memory_base_dir())


@pytest.mark.req("ARCH-10.6-02")
def test_a_decision_logs_what_became_of_a_note_from_another_study(note_from_elsewhere) -> None:
    """The other log (memory-design §7). Each row says whether the note was on screen before the call, so that a note
    never counts as support for a call it led to."""
    note, s = note_from_elsewhere, Session(Study.open(DEMO_ID), models(), by="Ana")
    s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    s.decide("c3", "accept", basis="CD68 is high")
    logged = [tuple(r[k] for k in ("claim", "study", "unit", "outcome", "shown_before_call")) for r in track.uses(memory_base_dir())]
    assert logged == [(note.id, DEMO_ID, "c3", outcome, False) for outcome in ("upheld", "overridden")]
    for u in s.book.units:                              # the conversation holds such a note back while any call is open
        s.decide(u, "override", label="Something else", basis="our own stain")
    on = [Statement(kind=k, text="", direction="neutral", about=["c3"], evidence=[i], premises=[])
          for k, i in (("lab", f"note:{note.id}"), ("measured", "CD4@c3"))]
    lead = scripted(use(("recall_knowledge", {"about": "CD4"})), say(*on))
    s = Session(Study.open(DEMO_ID), models(case_lead=lead, claim_checker=yes()), by="Ana")
    s.say("What do we know of CD4?", unit="c3")
    s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    assert track.uses(memory_base_dir())[-1]["shown_before_call"] is True      # this time it was read first


@pytest.mark.req("ARCH-10.6-02")
@pytest.mark.parametrize("page", ["lab notes", "markers"])
def test_a_note_a_page_showed_before_the_call_is_logged_as_shown(note_from_elsewhere, page) -> None:
    """memory-design §7: an outcome is independent only when the call was made before the note was seen."""
    s = Session(Study.open(DEMO_ID), models(), by="Ana")
    if page == "markers":
        s.reveal("c3")                                                         # until then the page holds the note back
        at = open_app("markers", cluster="c3")
    else:
        at = open_app("summary", sum_active_section="labnotes")
        assert note_from_elsewhere.claim not in screen_text(at)
        assert not s.read.rows
        at = run(at.button(key="ln_show").click())
    assert note_from_elsewhere.claim in screen_text(at)
    s.decide("c3", "override", label="T_Cells", basis="our CD3 stain")
    assert track.uses(memory_base_dir())[-1]["shown_before_call"] is True
    assert [r["notes"] for r in s.read.rows] == [[note_from_elsewhere.id]]     # once, however often it is drawn
