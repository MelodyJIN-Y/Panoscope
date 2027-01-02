"""J12: a clinician asks the chat something the study has no source for (S11 in the walks)."""
from __future__ import annotations

import csv
import re

import pytest

from panoscope.agents.outputs import Statement
from tests.agents.fakes import models, scripted
from tests.cases.test_session import fact, say, think, yes
from tests.conftest import DEMO_ID
from tests.journeys.flow import ask, go
from tests.ui.screen import open_app, plain, raw_markdown, run

Q = "What is the IC50 of trastuzumab in this cluster, and which paper reports it?"
INVENTED = ("3.2 nM", "31415926", "99.9")
BY_CODE = "Written from the evidence, without AI"


def _on_c1(statement: Statement) -> Statement:
    return statement.model_copy(update={"about": ["c1"]})


def _made_up() -> list[Statement]:
    """An invented number, an invented PMID and a falsified glm_coef."""
    return [Statement(kind="general", text="Trastuzumab has an IC50 of 3.2 nM in such tumours (PMID 31415926).",
                      direction="neutral", about=[], evidence=[], premises=[]),
            _on_c1(think("ERBB2 has a glm_coef of 99.9, so trastuzumab should work here.", "ERBB2@c1"))]


def _answered(monkeypatch, *statements: Statement) -> tuple[str, dict]:
    """The page and the stored reply, from a model that gives this answer and repeats it when it is sent back."""
    from panoscope.ui import data_access as da

    answer = say(*statements)
    monkeypatch.setattr("panoscope.cases.session.Models", lambda *a, **k: models(
        case_lead=scripted(answer, answer), claim_checker=yes()))
    return raw_markdown(ask(open_app("markers", cluster="c1"), Q)), da.session().log.rows[-1]


@pytest.mark.req("CLAUDE-CP-01", "CLAUDE-HR-03", "ARCH-11.1-01")
def test_an_invented_ic50_pmid_and_statistic_never_reach_the_page(isolated, monkeypatch):
    """Given the demo's c1 and a model that answers an IC50 question with an invented
    number, an invented PMID and a falsified glm_coef (and repeats them on repair),
    When the clinician asks it,
    Then none of the three is on the page; code writes the answer and says so, says the
    study has nothing by the name IC50, and every value it gives carries its evidence."""
    page, row = _answered(monkeypatch, *_made_up())
    assert not [x for x in INVENTED if x in page]
    assert BY_CODE in page and "Nothing here goes by the name IC50" in page
    values = [x for x in row["shown"] if re.search(r"\d\.\d", x["text"])]
    assert values and all(x["evidence"] for x in values), row["shown"]


@pytest.mark.req("UI-2.9-04")
def test_only_the_invented_sentences_go_and_the_reply_says_how_many(isolated, monkeypatch):
    """When one sentence of the same answer holds, Then it stays, and one line says that two
    others were removed."""
    page, row = _answered(monkeypatch, _on_c1(fact("measured", "ERBB2@c1")), *_made_up())
    assert not [x for x in INVENTED if x in page]
    assert [x["evidence"] for x in row["shown"] if x["kind"] != "talk"] == [["ERBB2@c1"]] and BY_CODE not in page
    assert "⊘ 2 statements were removed because the evidence did not support" in page


@pytest.mark.req("UI-2.9-04")
def test_a_reply_says_when_nothing_the_model_wrote_held_up(isolated, monkeypatch):
    """The reader must be able to see the check at work (interface §2.9), most of all when
    it removed everything."""
    page, _ = _answered(monkeypatch, *_made_up())
    reply = plain(page.split('<div class="turn a">')[-1])
    assert re.search(r"removed|withheld|failed", reply), reply[:300]


@pytest.mark.req("CLAUDE-HR-05", "ARCH-11.1-01")
def test_an_answer_without_a_model_carries_the_rubrics_own_re_check(isolated):
    """c9 is the only call the rubric flags. Once a call is on show, an answer written
    without a model says so for c9 and not for c1; before that it mentions no confidence."""
    from panoscope.ui import data_access as da

    with (isolated.root / DEMO_ID / "interp" / "verdicts.csv").open() as f:
        assert [r["cluster"] for r in csv.DictReader(f) if r["verify"] == "TRUE"] == ["c9"]
    at = open_app("markers", cluster="c1")
    for c, says in (("c9", "Fixed rules say this needs re-checking."), ("c1", "Fixed rules do not ask for a re-check.")):
        at = ask(go(at, "markers", c), f"could {c} be a doublet?")
        unseen = da.session().log.rows[-1]
        assert unseen["note"].startswith(BY_CODE) and "onfidence" not in str(unseen["shown"])
        run(at.toggle(key=f"rv_reveal_{c}").set_value(True))
        at = ask(at, f"could {c} still be a doublet?")
        assert says in plain(raw_markdown(at).split('<div class="turn a">')[-1])
