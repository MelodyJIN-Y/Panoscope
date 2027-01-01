"""7.3: hover and click-back, which only a browser can do (AppTest reads a ``title``
string but cannot hover, and cannot click HTML).

Every status glyph says its state in words and gives the frame on hover; every
figure caption gives its full conditionality record on hover; a sentence opens onto
what it rests on (CLAUDE.md "Click-back"), built in the conversation only."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from tests.browser.conftest import see, settle, unfold
from tests.conftest import DATASETS_ROOT, DEMO_ID

pytestmark = pytest.mark.browser

# What a row says, and how its hover starts. Every row here is a gene of the panel, so none was
# never measured; and UNDERPOWERED does not occur on a marker unit of the demo.
_WORDS = {"observed": "observed in frame ", "measured, not a marker here": "tested_absent in frame ",
          "measured, given to no cluster": "measured, but jazzPanda gave it to no cluster (frame "}


def _hover(page, loc) -> dict:
    loc.scroll_into_view_if_needed()
    loc.hover()
    return loc.evaluate("e => ({hovered: e.matches(':hover'), title: e.title,"
                        " text: e.innerText.trim()})")


@pytest.fixture
def c1(server, page):
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto(f"{server}/?page=markers&cluster=c1")
    see(page, "never measured")
    settle(page)
    return page


@pytest.mark.req("UI-2.3-01", "ARCH-13.4-01")
@pytest.mark.parametrize("words", sorted(_WORDS))
def test_hovering_a_status_glyph_reaches_it_and_gives_the_reason(c1, words) -> None:
    unfold(c1)
    got = _hover(c1, c1.locator(".pano-sf-row .pano-sf-glyph").filter(has_text=words).first)
    assert got["hovered"], f"the glyph '{words}' is covered: hover does not reach it"
    assert got["title"].startswith(_WORDS[words]), got["title"]


@pytest.mark.req("ARCH-13.2-01", "ARCH-13.2-02")
def test_every_figure_carries_a_caption_whose_hover_is_the_full_record(c1) -> None:
    """One conditionality caption per drawn figure, and its hover names what is drawn,
    the denominator (the panel size read from the study's panel file, never a
    constant), the transform, what it is not, and its provenance."""
    panel = pd.read_parquet(DATASETS_ROOT / DEMO_ID / "inputs" / "panel.parquet")["gene"].nunique()
    figures = c1.locator(".js-plotly-plot").count()
    captions = c1.locator(".plegend")
    assert figures > 0 and captions.count() == figures, (figures, captions.count())
    for i in range(figures):
        got = _hover(c1, captions.nth(i))
        assert got["hovered"], f"caption {i} is covered: hover does not reach it"
        for field in ("drawn:", "denominator:", "transform:", "not this:", "provenance:"):
            assert field in got["title"], (field, got["title"])
        assert f"{panel}-gene targeted panel" in got["title"], got["title"]
    # Only its first lines are on the page, what the figure is not among them, until somebody opens it.
    first = captions.first
    height = first.bounding_box()["height"]
    first.locator("summary").click()
    settle(c1)
    assert height < 120 and first.bounding_box()["height"] > height, (height, first.bounding_box())


@pytest.mark.req("ARCH-13.5-01")
def test_every_claim_anchor_is_on_screen(c1) -> None:
    """The half of click-back that is built: each ``data-claim`` anchor is a real,
    laid-out element that holds what it claims (none empty, hidden or zero-sized), so
    there is something to click. An empty anchor beside its row is the bug fixed in
    38f3b6a, so the anchor itself is measured, never its parent. The folds are opened first."""
    unfold(c1)
    c1.evaluate("() => document.querySelectorAll('details.pano-sf-open').forEach(d => { d.open = true; })")
    boxes = c1.evaluate("""() => [...document.querySelectorAll('[data-claim]')]
        .map(e => { const r = e.getBoundingClientRect();
                    return {claim: e.dataset.claim, w: r.width,
                            h: e.innerText.trim() ? r.height : 0}; })""")
    assert len(boxes) > 50, len(boxes)
    flat = [b["claim"] for b in boxes if b["w"] < 1 or b["h"] < 1]
    assert not flat, f"{len(flat)} claim anchors take no space: {flat[:5]}"


@pytest.mark.req("ARCH-13.5-01")
def test_clicking_a_sentence_of_an_answer_opens_what_it_rests_on(c1) -> None:
    """It names who stands behind the sentence, then the evidence: its state, its numbers and the frames
    it was measured in. A second click closes it."""
    box = c1.get_by_placeholder("Ask, disagree, or give your own call")
    box.fill("Is ERBB2 a marker of c1?")
    box.press("Enter")
    said = c1.locator("details.say").filter(has_text="ERBB2 is a marker of c1").first
    said.wait_for()
    settle(c1)
    why = said.locator(".why")
    assert not why.is_visible()
    said.locator("summary").click()
    text = " ".join(why.inner_text().split())
    assert text.startswith("Measured here. It rests on:"), text
    assert re.search(r"ERBB2@c1 · observed · glm_coef [\d.]+ · pearson [\d.]+ · panel:\S+\+detect:\S+", text), text
    said.locator("summary").click()
    assert not why.is_visible()


@pytest.mark.req("ARCH-13.5-01")
def test_clicking_a_row_of_the_evidence_table_opens_what_it_was_measured_in(c1) -> None:
    """The same text an answer's sentence opens onto: the state, the numbers and the frame."""
    row = c1.locator("details.pano-sf-open").filter(has=c1.locator('[data-claim="ERBB2@c1"]')).first
    assert not row.locator(".why").is_visible()
    row.locator(".pano-sf-glyph").first.click()
    text = " ".join(row.locator(".why").inner_text().split())
    assert re.search(r"ERBB2@c1 · observed · glm_coef [\d.]+ · pearson [\d.]+ · panel:\S+\+detect:\S+", text), text
    row.locator(".pano-sf-glyph").first.click()
    assert not row.locator(".why").is_visible()
