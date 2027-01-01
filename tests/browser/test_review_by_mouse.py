"""7.2: the evidence-first decision path on Markers, by mouse (interface §5.2-5.3).

The proposal waits behind the evidence; accepting needs it shown; defer and
override each take a click or two; the rail mark follows the decision; an
override sits beside the proposal's own assessment."""
from __future__ import annotations

import re

import pytest

from tests.browser.conftest import app_env, body, see, seed, serve, settle
from tests.conftest import DEMO_ID

pytestmark = pytest.mark.browser


def _rail(page) -> list[str]:
    return [" ".join(t.split()) for t in page.get_by_role("button").all_inner_texts()
            if t.strip()[:1] in "○✓✎…"]


def _open(page, server: str, cluster: str) -> None:
    page.goto(f"{server}/?page=markers&cluster={cluster}")
    see(page, "Show the proposal")
    settle(page)


@pytest.mark.req("UI-5.3-01", "UI-5.2-01")
def test_accept_needs_the_proposal_shown_and_marks_the_rail(server, page) -> None:
    """Given c4 opened on its evidence, the call hidden,
    Then Accept is disabled and the rail names no cell type for c4;
    When I show the proposal and accept,
    Then the decision reads accepted and the rail marks ✓ c4 Myoepithelial
    (c4's call in the study's verdicts.csv)."""
    _open(page, server, "c4")
    accept = page.get_by_role("button", name="Accept proposal")
    assert accept.is_disabled()
    assert "○ c4" in _rail(page)

    page.get_by_text("Show the proposal (call and band)").click()
    settle(page)
    assert accept.is_enabled()
    accept.click()
    see(page, "decision · accepted")
    assert "✓ c4 Myoepithelial" in _rail(page)


@pytest.mark.req("UI-5.2-01")
def test_defer_is_one_click_and_is_terminal(server, page) -> None:
    _open(page, server, "c5")
    page.get_by_role("button", name="Defer").click()
    see(page, "decision · deferred")
    assert any(r.startswith("… c5") for r in _rail(page)), _rail(page)
    assert page.get_by_role("button", name="Accept proposal").count() == 0


@pytest.mark.req("UI-5.1-01", "ARCH-13.8-01")
def test_an_own_call_sits_beside_the_proposal_with_its_literature_line(server, page) -> None:
    """When I call c6 myself ('Plasma cells') and save,
    Then the rail marks ✎ c6 Plasma cells, the decision reads overridden,
    And the proposal (B_Cells, c6's call in verdicts.csv) and my call are both
    assessed side by side, with the literature line on my call saying no corpus
    was built so it cannot settle this."""
    _open(page, server, "c6")
    page.get_by_text("Call it yourself").click()
    own = page.get_by_label("or your own label")
    own.wait_for()
    own.fill("Plasma cells")
    own.press("Enter")
    settle(page)
    page.get_by_role("button", name="Save call").click()
    see(page, "decision · overridden")

    assert any(r.startswith("✎ c6 Plasma cells") for r in _rail(page)), _rail(page)
    text = body(page)
    assert re.search(r"(?i)proposal B Cells .*your call Plasma cells", text), text[-1500:]
    assert "literature check on your call: not looked up, so it cannot settle this" in text


_READING = """
from panoscope.cases.session import Session
from panoscope.data.study import Study
s = Session(Study.open('xenium_hbreast_sample1'))
s.reveal('c2')
s.decide('c2', 'accept')
s.case('c2', 'gene-set-analysis').explain('a stress response', False, 'It would.', ['EPCAM@c2'], 'investigator', '2026-12-24')
"""


def test_a_reading_on_a_page_from_before_a_build_is_not_signed(tmp_path, page) -> None:
    """The panel that is signed in is drawn again on its own, without the table beside it. Given a study that was built again while I
    read, when I tap to sign, twice and in haste, then nothing is signed, and the whole page shows the new results and says so.
    When I say that I have looked at them, I can sign."""
    from panoscope.data.study import Study
    from tests.test_ui_cache_keys import CHANGED, built_again

    env = app_env(tmp_path)
    seed(env, _READING)
    with serve(env) as base:
        page.goto(f"{base}/?page=pathways&cluster=c2")
        see(page, "Sign this reading")
        settle(page)
        agree = page.get_by_role("button", name="Agree and sign")
        page.get_by_text("Sign this reading").click()
        settle(page)                                             # a click on a button that still moves can miss it
        built_again(Study(id=DEMO_ID, data_root=tmp_path / "data"), 1.5)
        agree.dblclick()
        see(page, CHANGED)
        settle(page)
        assert "This reading is signed" not in body(page) and body(page).count(CHANGED) == 2      # beside the button, and on top
        page.get_by_role("button", name="I have looked at them").first.click()
        settle(page)
        assert CHANGED not in body(page)
        if not agree.is_visible():
            page.get_by_text("Sign this reading").click()
            settle(page)
        agree.click()
        see(page, "This reading is signed")
