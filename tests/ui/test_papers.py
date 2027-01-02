"""The papers of a study, on the page that collects them (ui/papers.py): what it will cost, and adding genes later."""
from __future__ import annotations

import json
import time

import pytest
from streamlit.testing.v1 import AppTest

from panoscope.agent import config as cfg
from panoscope.corpus import build as B
from panoscope.ui import papers
from tests.conftest import DEMO_ID
from tests.test_corpus_build import Refusing, stubbed  # noqa: F401
from tests.test_corpus_read import MARK, Stub
from tests.ui.screen import run, screen_text, widget_keys


def page():
    from panoscope.data.study import Study
    from panoscope.ui import papers

    papers.render(Study.open("xenium_hbreast_sample1"))


@pytest.fixture
def asked(app_tree, stubbed, monkeypatch):  # noqa: F811
    """A key, a scripted reader and no network. Returns what each build was asked for."""
    monkeypatch.setattr(papers, "_JOBS", {})
    monkeypatch.setattr(papers.agent_loop, "has_model_key", lambda: True)
    monkeypatch.setattr(B, "model_client", lambda: None)
    monkeypatch.setattr(B, "model_reader", lambda receipt, client: Stub([MARK]))
    kept, real = [], B.build
    monkeypatch.setattr(B, "build", lambda *a, **kw: kept.append(kw) or real(*a, **kw))
    return kept


def press(at, key):
    at, until = run(at.button(key=key).click()), time.monotonic() + 30
    while not papers._JOBS[DEMO_ID]["done"]:
        assert time.monotonic() < until, papers._JOBS[DEMO_ID]
        time.sleep(0.02)
    return run(at)


@pytest.mark.req("PLAN-P3.1-01")
def test_what_it_may_cost_is_said_before_anything_is_spent(asked):
    said = screen_text(run(AppTest.from_function(page)))
    low, high = B.estimate(1, 0)                          # the stand-in study has one gene to read in full
    assert f"We expect about US\\${low:.2f} to {high:.2f} for the gene left to read (1)" in said
    assert "one collection of breast papers" in said and "US\\$0.00 has been spent so far" in said and asked == []


@pytest.mark.req("CORP-A16", "ARCH-8.1-02")
def test_papers_on_another_gene_can_be_added_later(asked):
    at = run(AppTest.from_function(page))
    assert papers.K_GENES not in widget_keys(at)          # nothing to add to yet
    at = press(at, "papers_build")
    first = B.read_version(B.corpus_path(DEMO_ID))
    assert "Every one of these genes has been read." in screen_text(at) and at.button(key="papers_build").disabled
    at.text_input(key=papers.K_GENES).input("ACTA2, KRT14 ACTA2")
    at = press(run(at), "papers_more")
    assert not at.error and (asked[-1]["genes"], asked[-1]["resume"]) == (("ACTA2", "KRT14"), False)
    again = B.read_version(B.corpus_path(DEMO_ID))
    assert again.content_hash != first.content_hash       # a new version, and the old one is kept
    assert (B.corpus_path(DEMO_ID).parent / "versions" / f"{first.content_hash}.sqlite").is_file()


def test_a_gene_is_filed_under_the_name_the_app_looks_it_up_by(asked):
    """Papers filed under HER2 would leave "ERBB2 was never searched for" on the page. A study's own names are refused."""
    at = press(run(AppTest.from_function(page)), "papers_build")
    at.text_input(key=papers.K_GENES).input("HER2, erbb2")
    press(run(at), "papers_more")
    assert {q.gene for q in B.load(B.corpus_path(DEMO_ID)).queries if q.gene} == {"POSTN", "ERBB2"}
    at.text_input(key=papers.K_GENES).input(DEMO_ID)
    at = press(run(at), "papers_more")
    assert at.error[0].value == f"refused: not a gene symbol: '{DEMO_ID}'"


def test_without_a_key_it_says_what_is_missing_and_the_other_way_stays_open(app_tree, monkeypatch):
    monkeypatch.setattr(papers, "_JOBS", {})
    monkeypatch.setattr(papers.agent_loop, "has_model_key", lambda: False)
    at = run(AppTest.from_function(page))
    assert "no model key" in screen_text(at) and "papers_build" not in widget_keys(at) and "papers_brief" in widget_keys(at)
    assert cfg.BUNDLED_DEMO_ID == DEMO_ID


def test_a_file_from_an_ai_client_takes_the_place_of_paid_papers_only_when_asked_to_and_can_be_undone(asked, tmp_path, monkeypatch):
    from panoscope.corpus import exchange as X

    monkeypatch.setattr(B, "refresh_notes", lambda study: None)
    monkeypatch.setattr(X.vocab, "hgnc", lambda gene: None)
    at = press(run(AppTest.from_function(page)), "papers_build")
    ours = B.held(DEMO_ID)
    theirs = tmp_path / "c.jsonl"
    theirs.write_text(json.dumps({"kind": "header", "format_version": 1, "study_id": DEMO_ID, "brief_hash": B.brief_hash(B_study()),
                                  "client": "Claude Desktop", "provider": "Anthropic", "model": "claude-opus-5-6",
                                  "run_date": "2026-12-24"}) + "\n")
    at = run(at.text_input(key="papers_file").input(str(theirs)))
    box = at.checkbox(key="papers_replace")
    assert box.label == ("Take the place of the 1 paper and 1 checked statement that Panoscope collected (US\\$0.00 spent on this "
                         "study's papers). A copy is kept, and you can go back to it.")
    assert at.button(key="papers_import").disabled and B.held(DEMO_ID) == ours
    at = run(run(box.check()).button(key="papers_import").click())
    assert not at.error and B.held(DEMO_ID).version.generator.startswith("claude-opus-5-6 (Anthropic) in Claude Desktop")
    back = f"papers_again_{ours.version.content_hash}"
    assert at.button(key=back).label == "Use this one again" and "Earlier versions of these papers (1)" in [x.label for x in at.expander]
    assert B.held(DEMO_ID).version.content_hash in at.markdown[0].value     # the page is drawn again after the import
    run(at.button(key=back).click())
    assert B.held(DEMO_ID) == ours


def B_study():
    from panoscope.data.study import Study

    return Study.open(DEMO_ID)


def test_a_build_that_stopped_or_missed_something_is_a_warning_with_the_reason(asked, monkeypatch):
    at = run(AppTest.from_function(page))
    monkeypatch.setattr(B, "model_reader", lambda receipt, client: Refusing(401, "invalid x-api-key"))
    at = press(at, "papers_build")
    assert at.warning[0].value.startswith("Stopped before the end. version ") and "the model key was refused" in at.warning[0].value
    assert not at.success
    monkeypatch.setattr(B, "model_reader", lambda receipt, client: Refusing(529, "overloaded"))
    monkeypatch.setattr("panoscope.corpus.read.WAITS", (0.01, 0))
    at = press(at, "papers_build")
    assert at.warning[0].value.startswith("Build finished, with gaps. ") and "1 reading(s) failed" in at.warning[0].value


def test_the_page_opens_and_says_what_is_wrong_when_the_papers_or_their_costs_cannot_be_read(asked, monkeypatch):
    at = press(run(AppTest.from_function(page)), "papers_build")
    store = B.corpus_path(DEMO_ID)
    (store.parent / "spend.jsonl").write_bytes(b"\x00 not a record\n")
    at = run(at)
    assert not at.exception and "Papers cannot be collected here now: " in at.error[0].value and "spend.jsonl" in at.error[0].value
    (store.parent / "spend.jsonl").unlink()
    store.write_bytes(b"not a database")
    said = screen_text(at := run(at))
    assert not at.exception and "is damaged, so this is the newest copy that is not" in said
