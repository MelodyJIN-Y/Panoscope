"""J8: reopening a call after new evidence (S8)."""
from __future__ import annotations

import pytest

from tests.journeys.flow import accept, go
from tests.ui.screen import open_app, run, screen_text


@pytest.mark.req("UI-5.2-02", "UI-5.3-07", "CLAUDE-MEM-03")
def test_a_pi_reopens_an_accepted_call_and_export_is_blocked_again(isolated):
    """Given the demo, where the PI accepted c9's proposal,
    When the IHC says basophils and they open c9,
    Then one tap reopens it: c9 is OPEN again, the ledger keeps the accept and adds the
    reopening after it, and Summary refuses export naming c9."""
    from panoscope.agent import memory, tools
    from panoscope.pipeline import decisions as D
    from panoscope.ui import data_access as da

    at = accept(open_app("markers", cluster="c9"), "c9")
    assert D.state({"c9": da.decision("c9")}, "c9") == D.ACCEPTED
    at = run(go(at, "markers", "c9").button(key="rv_reopen_c9").click())
    assert D.state({"c9": da.decision("c9")}, "c9") == D.OPEN
    ledger = [(e["kind"], e["cluster"]) for e in memory.read_decisions(tools.memory_base_dir())
              if e["kind"].startswith("decision_")]
    assert ledger == [("decision_accepted", "c9"), ("decision_reopened", "c9")]
    refusal = next(ln for ln in screen_text(go(at, "summary")).splitlines() if "still OPEN" in ln)
    assert "c9" in refusal
