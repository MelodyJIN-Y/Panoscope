"""The conversation in a real browser, with scripted agents (tests/browser/launch.py).

Only a browser refreshes the pane by itself while an answer is written, runs the scroll
script, and follows a link that stands inside a sentence that also opens on a click."""
from __future__ import annotations

import json
import re

import pytest

from tests.browser.conftest import app_env, body, seed, serve, settle
from tests.cases.test_session import fact, think
from tests.conftest import DEMO_ID

pytestmark = pytest.mark.browser

#: Two invented papers, quoted in c1's case: evidence ID -> the paper, its words, where its link leads.
PAPERS = {
    "quote:0000aaaa": ("pmid:12345678", "ERBB2 marks tumour cells in these samples",
                       "https://pubmed.ncbi.nlm.nih.gov/12345678/"),
    "quote:0000bbbb": ("pmcid:PMC7654321", "stromal cells lacked KRT7 in every sample",
                       "https://europepmc.org/article/PMC/PMC7654321"),
}
ASKED = ("What do the papers say?", "Which marker leads?", "And KRT7?")
ANSWERS = [[fact("literature", *PAPERS)], [fact("measured", "ERBB2@c1"), think("It leads the others by far.", "ERBB2@c1")],
           [fact("measured", "KRT7@c1")]]
_SEED = f"""
from panoscope.cases.session import Session
from panoscope.data.study import Study
case = Session(Study.open({DEMO_ID!r}), by='Ana').case('c1')
for i, (paper, words, _) in {PAPERS!r}.items():
    case.append('quote', 'literature_reviewer', dict(id=i, paper=paper, quote=words, stance='for', names=[], tissue='breast',
                species='human', assay='unknown', read='abstract', citation=paper), '2026-11-09T00:00:00+00:00')
"""


@pytest.fixture(scope="module")
def chat_server(tmp_path_factory):
    env = app_env(tmp_path_factory.mktemp("chat"))
    seed(env, _SEED)
    env["PANOSCOPE_FAKE_REPLIES"] = json.dumps(
        [[s.model_copy(update={"about": ["c1"]}).model_dump() for s in answer] for answer in ANSWERS])
    with serve(env, launcher="tests.browser.launch") as base:
        yield base


@pytest.mark.req("UI-2.9-05", "UI-2.1-01")
def test_answers_arrive_by_themselves_link_their_papers_and_stay_in_view(chat_server, page) -> None:
    """Given c1 on screen, When I ask three questions,
    Then each answer appears under its question without a tap or a reload,
    And both papers in the first answer are links, and one opens PubMed in a new tab,
    And after the last answer the thread shows its newest message."""
    page.set_viewport_size({"width": 1440, "height": 700})   # a thread that overflows
    page.context.route(re.compile("pubmed|europepmc"), lambda r: r.fulfill(body="the paper"))    # never the network
    page.goto(f"{chat_server}/?page=markers&cluster=c1")
    settle(page)
    box = page.get_by_placeholder("Ask, disagree, or give your own call")
    for asked, says in zip(ASKED, ("ERBB2 marks tumour cells in these samples", "It leads the others by far.",
                                   "KRT7 is a marker of c1")):
        box.fill(asked)
        box.press("Enter")
        page.locator(".st-key-conv_thread").get_by_text(says).first.wait_for(timeout=30_000)
        settle(page)
        assert re.search(rf"{re.escape(asked)}.*{re.escape(says)}", body(page)), asked

    thread = page.locator(".st-key-conv_thread")
    at = thread.evaluate("t => ({top: t.scrollTop, room: t.clientHeight, height: t.scrollHeight})")
    assert at["height"] > at["room"], f"the thread never overflowed, so there was nothing to scroll: {at}"
    assert at["top"] + at["room"] >= at["height"] - 4, f"the newest message is out of view: {at}"

    for _, _, url in PAPERS.values():
        assert thread.locator(f'a[href="{url}"]').count() >= 1, url
    with page.context.expect_page() as tab:
        thread.locator('a[href*="pubmed"]').first.click()
    assert tab.value.url == PAPERS["quote:0000aaaa"][2]
