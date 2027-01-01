"""J18: defer a cluster, then come back to it."""
from __future__ import annotations

import pytest

from tests.conftest import DEMO_ID
from tests.journeys.flow import accept, defer, go
from tests.ui.screen import open_app, run, screen_text


def _replayed(ledger: list[dict]) -> dict:
    """Each cluster's state and label, from the ledger alone."""
    now: dict = {}
    for e in ledger:
        if e["kind"] == "decision_reopened":
            del now[e["cluster"]]
        elif e["kind"].startswith("decision_"):
            now[e["cluster"]] = (e["kind"].removeprefix("decision_").upper(), e["detail"])
    return now


@pytest.mark.req("UI-5.2-03", "UI-5.2-02", "UI-5.3-07")
def test_a_deferred_cluster_keeps_its_reason_and_can_be_reopened_and_accepted(isolated):
    """Given the demo, When the biologist looks at c7's call and defers it,
    Then c7 is DEFERRED (terminal: it no longer blocks export) and one tap kept what would
    settle it: the rival, its genes, and the ones this panel never measured;
    When they reopen c7 and accept it, Then the ledger reads defer -> reopen -> accept, and
    the stored decisions are what the ledger alone gives when it is replayed."""
    from panoscope.agent import memory, tools
    from panoscope.data.study import Study
    from panoscope.pipeline import store

    at = accept(open_app("markers", cluster="c1"), "c1")
    run(go(at, "markers", "c7").toggle(key="rv_reveal_c7").set_value(True))
    at = defer(at, "c7")
    kept = store.load_decisions(DEMO_ID)["c7"]
    assert kept["state"] == "DEFERRED"
    assert kept["reason"].startswith("To settle Endothelial vs Dendritic")
    assert "IL3RA" in kept["reason"] and "CLEC4C, IRF7 are off-panel and were never measured" in kept["reason"]
    assert kept["reason"] in screen_text(at)
    rest = ", ".join(c for c in Study.open(DEMO_ID).units if c not in ("c1", "c7"))
    assert f"still OPEN: {rest}" in screen_text(go(at, "summary"))

    at = accept(run(go(at, "markers", "c7").button(key="rv_reopen_c7").click()), "c7")
    ledger = memory.read_decisions(tools.memory_base_dir())
    assert [e["kind"] for e in ledger if e["cluster"] == "c7"] == [
        "decision_deferred", "decision_reopened", "decision_accepted"]
    assert _replayed(ledger) == {c: (d["state"], d.get("label")) for c, d in store.load_decisions(DEMO_ID).items()}


@pytest.mark.req("UI-5.2-03")
def test_putting_a_cluster_off_without_looking_does_not_show_its_call(isolated):
    """A cluster put off unseen stays hidden. What would settle it could only be worded against
    the supplied call, so the page and the record say instead that nobody had looked."""
    from panoscope.ui import data_access as da

    at = defer(open_app("markers", cluster="c7"), "c7")
    assert "c7" in da.hidden() and da.verdict_for("c7").cell_type == "Endothelial"
    unseen = "Somebody to look at the supplied call. It was put off before anybody asked to see it."
    assert da.decision("c7")["reason"] == unseen and unseen in screen_text(at)
    assert "To settle Endothelial" not in screen_text(at)
