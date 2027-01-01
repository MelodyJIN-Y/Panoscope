"""J20: one case from the first question to the report, through the pages.

The agents play a script on the real c8 data, so what is checked is the product: what the
biologist sees at each step, what is held back until they ask, and what the PI reads in the end."""
from __future__ import annotations

import re

import pytest

from panoscope.agents.outputs import AuditFlags, ReviewItem
from tests.agents.fakes import models, scripted, use
from tests.cases.test_session import challenge, fact, investigation, objection, say, think, yes
from tests.journeys.flow import accept, ask, freeze, go, upload, word
from tests.ui.screen import evidence_rows, plain, raw_markdown, run, screen_text

OBJECTION = "The gene that would separate these cells best was never measured."
SECOND = "The Dendritic call rests on RNA alone, and only staining can show the protein."
CONFLICT = {"clusters": ["c1", "c5"], "kind": "same_identity", "evidence": ["KRT8@c1", "KRT8@c5"],
            "text": "These carry the same markers but different names."}
#: What each test found, in the words of the page and of the report.
FOUND = ("0 of 6 usable markers that belong only to B", "c6 is not a likely source",
         "CLEC4C is not on the panel. Not seeing it says nothing about the cells.")
#: The same while nobody has asked to see the call of c6: the explanation "signal from neighbouring B cells" stands beside it.
UNSAID = tuple(x.replace("c6", "another cluster") for x in FOUND)


@pytest.fixture
def agents(isolated, monkeypatch):
    """Every agent, scripted. The Case Lead's first answer gives the supplied call away, which nobody asked for."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    everyone = models(
        case_lead=scripted(say(fact("curated", "label@c8")),
                           say(fact("measured", "TCL1A@c8", "LILRA4@c8"),
                               think("Both are strongest here, so it is worth testing for B cells.", "TCL1A@c8"))),
        investigator=scripted(*investigation()), claim_checker=yes(),
        challenger=scripted(*challenge(), objection(SECOND, settled_by="staining")),
        study_auditor=scripted(use(("flag_conflict", CONFLICT)), AuditFlags(
            review_order=[ReviewItem(why="It rests on a doubtful call.", cluster="c5")],
            considered=[f"c{i}" for i in range(1, 10)])))
    monkeypatch.setattr("panoscope.cases.session.Models", lambda *a, **k: everyone)


def _wait(at):
    """The agents work in the background; draw the page again when they are done."""
    from panoscope.ui import data_access as da

    da.session().wait(60)
    return run(at)


def _gives_c8_away(at) -> bool:
    """Is c8's supplied call (Dendritic, Medium-High) on screen? Three places may name the type, because none has
    read the label: the list of candidate types, a test chosen before anyone knew it, and the Investigator's own idea."""
    seen = "\n".join(ln for ln in screen_text(at).splitlines() if not ln.startswith("reference canonical markers"))
    for blind in ("5 of 5 for Dendritic, which fits best of the other types", "plasmacytoid dendritic cells"):
        seen = seen.replace(blind, "")
    return bool(re.search(r"(?i)dendritic|\bpDC\b|Medium-High", seen))


@pytest.mark.req("ARCH-13.8-01", "CLAUDE-MEM-03", "UI-5.2-06", "UI-5.2-04")
def test_one_case_from_the_first_question_to_the_report(agents):
    # Given the demo, opened with no supplied call on show.
    at = run(upload().button(key="ob_analyze").click())
    assert "9 supplied calls are hidden" in screen_text(at) and not _gives_c8_away(at)

    # When c8 is asked about, the answer rests on what was measured, and does not name the call.
    at = ask(go(at, "markers", "c8"), "Could these be B cells?")
    reply = plain(raw_markdown(at).split('<div class="turn a">')[-1])
    assert "TCL1A is a marker of c8: glm_coef 1.88, correlation 0.87." in reply and not _gives_c8_away(at)
    assert evidence_rows(at)["gene|g=gene:LILRA4"]["text"].endswith("held back")

    # When it is tested, the page shows every explanation, every test, and that there is an objection.
    at = _wait(run(at.button(key="cp_investigate_c8").click()))
    page = screen_text(at)
    assert "survived testing plasmacytoid dendritic cells" in page and "argued against B cells" in page
    assert [x for x in UNSAID if x not in page] == [] and "c6 is not a likely source" not in page
    assert OBJECTION not in page and "Held back until somebody asks to see the supplied call of c8: it may give it away." in page and not _gives_c8_away(at)

    # When they ask to see the call, it is there with its confidence, and the objection can be read.
    at = run(run(at.toggle(key="rv_reveal_c8").set_value(True)))
    assert _gives_c8_away(at) and f"held up {OBJECTION}" in screen_text(at)
    assert "a marker of plasmacytoid dendritic cells" in evidence_rows(at)["gene|g=gene:LILRA4"]["text"]

    # When they want a second opinion, the Challenger argues against the call itself. No test here can settle that.
    at = _wait(run(at.button(key="cp_challenge_c8").click()))
    assert f"not settled {SECOND}" in screen_text(at) and "decision · open" in screen_text(at)

    # When they accept it, the case is signed, and everything in it can be repeated without a model.
    at = accept(at, "c8")
    assert "Ana accepted the supplied call: Dendritic." in screen_text(at)
    [again] = [b for b in at.button if (b.key or "").startswith("cp_recheck_")]
    assert "Every number and every test came out the same." in [x.value for x in run(again.click()).success]

    # When the rest are decided, one tap takes the calls that are not flagged. c9 is flagged, so it takes its own look.
    at = run(go(at, "summary").button(key="sum_show_all").click())
    run(at.toggle(key="sum_rest").set_value(True))
    at = run(at.button(key="sum_rest_go").click())
    assert "8 of 9 clusters decided." in screen_text(at) and "sum_freeze" not in {t.key for t in at.toggle}
    at = accept(at, "c9")

    # When the whole study is checked, the page names what does not fit, and where to look first.
    at = _wait(run(go(at, "summary").button(key="sum_audit").click()))
    page = screen_text(at)
    assert "9 of 9 clusters decided." in page and CONFLICT["text"] in page
    assert "worth looking at first c5 It rests on a doubtful call." in page

    # Then the frozen Word file says who decided, what was tested, and what the Challenger said.
    report = word(freeze(at))
    c8 = report.split("c8: What is this cluster?", 1)[1].split("How to check this", 1)[0]
    assert re.search(r"^Ana accepted the supplied call on .*: Dendritic$", c8, re.M)
    assert "The supplied call was first shown on" in c8 and "before this decision." in c8
    assert [x for x in FOUND if x not in c8] == []
    assert f"Disagreement on the record\n{OBJECTION}\nAn objection that was not settled: {SECOND}" in c8
    against = c8.split("The case against", 1)[1].split("Papers", 1)[0]
    assert f"Held up: {OBJECTION}" in against and f"Not settled: {SECOND}" in against
    assert "What would settle it: staining" in against
    assert report.count("Nothing was tested.") == 8                 # and it says so for every other cluster
    assert f"c1, c5 (same identity): {CONFLICT['text']}" in report
