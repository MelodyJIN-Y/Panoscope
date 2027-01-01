"""The Summary board in a real browser: a decision is on disk, so it outlives a reload and the
back button, and a cluster's name in the table is a real link to that cluster."""
from __future__ import annotations

import re

import pytest

from tests.browser.conftest import body, see, settle

pytestmark = pytest.mark.browser


def _decided(page) -> str:
    m = re.search(r"(\d+) of 9 clusters decided", body(page))
    assert m, "the board does not say how many clusters are decided"
    return m.group(1)


@pytest.mark.req("UI-5.3-07")
def test_a_decision_survives_reload_and_the_back_button_until_it_is_reopened(server, page) -> None:
    """Given a board with nothing decided, When I defer c1, Then the board says 1 of 9, and still does
    after a reload and after stepping back and forward. When I reopen c1, Then it says 0 of 9 again."""
    page.goto(f"{server}/?page=summary")
    see(page, "0 of 9 clusters decided")
    page.goto(f"{server}/?page=markers&cluster=c1")
    settle(page)
    page.get_by_role("button", name="Defer").click()
    see(page, "decision · deferred")

    page.goto(f"{server}/?page=summary")
    see(page, "1 of 9 clusters decided")
    page.reload()
    settle(page)
    assert _decided(page) == "1"
    for step in (page.go_back, page.go_back, page.go_forward, page.go_forward):
        step()                                   # nothing is decided or taken back by going through the history
        settle(page)
        if "page=summary" in page.url:
            assert _decided(page) == "1", f"after {step.__name__}"
        else:
            assert "decision · deferred" in body(page).lower(), f"after {step.__name__}: {page.url}"

    page.goto(f"{server}/?page=markers&cluster=c1")
    settle(page)
    page.get_by_role("button", name="Reopen").click()
    see(page, "decision · open")
    page.goto(f"{server}/?page=summary")
    see(page, "0 of 9 clusters decided")


@pytest.mark.req("UI-2.1-01")
def test_a_clusters_name_leads_to_it_and_back(server, page) -> None:
    """Clicking c3 in the table opens its evidence, with the supplied call still hidden and one tap away.
    "All clusters" returns to the board. The address never keeps the click, or a reload would repeat it."""
    page.goto(f"{server}/?page=summary")
    see(page, "clusters decided")
    page.locator('a.cid[href*="drill=c3"]').click()
    see(page, "the supplied call is hidden")
    settle(page)
    assert "c3 the supplied call is hidden" in body(page) and "drill=" not in page.url, page.url
    page.get_by_role("button", name="Show the proposal (call and band)").click()
    see(page, r"c3\s*Macrophages\s*Very High")   # from the study's verdicts.csv

    page.get_by_role("button", name="← All clusters").click()
    see(page, r"\d+ of 9 clusters decided")


def test_opening_the_pages_contacts_no_other_computer(server, page) -> None:
    """What the README says. The fonts used to come from Google, once for every page that was opened."""
    asked = []
    page.on("request", lambda r: asked.append(r.url))
    for where in ("upload", "summary", "pathways&cluster=c1", "markers&cluster=c1"):
        page.goto(f"{server}/?page={where}")
        settle(page)
    away = {u for u in asked if not u.startswith((server, "data:", "blob:"))}
    assert asked and not away, sorted(away)[:5]
    loaded = page.evaluate("() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)")
    assert {"Space Grotesk", "IBM Plex Mono"} <= {f.strip('"') for f in loaded}, loaded
