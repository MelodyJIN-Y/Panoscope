"""One cluster, one call, wherever it is named.

Every place is read before the call is made as well, because that is what people do: they look, and then decide. A
place that keeps its first answer is caught only in that order.
"""
from __future__ import annotations

import csv

import pytest

from panoscope.agent import config as cfg
from panoscope.agents import briefs
from panoscope.cases import view
from panoscope.data.study import Study
from panoscope.ui import data_access as da
from panoscope.ui import evidence_table, report, spatial_stage, summary
from tests.conftest import DEMO_ID
from tests.ui.screen import plain


@pytest.fixture(autouse=True)
def s(app_tree, monkeypatch):
    """Ana's session on the test's own copy of the demo. She has looked at three supplied calls."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    with cfg.use_study(Study.open(DEMO_ID)) as study:
        assert study.dir.is_relative_to(app_tree)
        s = da.session()
        for unit in ("c1", "c2", "c3"):
            s.reveal(unit)
        yield s


def _said(unit: str) -> dict[str, str]:
    """What each place says of this cluster, read as the app reads it."""
    desk = da.session().desk("case_lead")
    table = summary.table_html(da.composed_verdicts(), {x.unit: x for x in view.board(desk.book)}, set())
    [part] = [x for x in report.build_report_from_sources().sections if x.cluster == unit]
    return {
        "rail, gene sets": da.display_cell_type(unit),
        "marker header": evidence_table._header_values(unit)["label"],
        "cell map": spatial_stage._cluster_celltype_map()[unit],
        "CSV": next(r["cell_type"] for r in csv.DictReader(da.verdict_csv().splitlines()) if r["cluster"] == unit),
        "Summary table": plain(table.split("<tr>")[2 + cfg.CLUSTER_ORDER.index(unit)]),
        "report": report.default_cluster_summary(part),
        "what the Case Lead reads": next(x for x in briefs.turn(desk, "hello").splitlines() if x.startswith(f"{unit}: ")),
        "check across clusters": report.global_check_text(da.holistic(da.hidden()), None),
    }


def test_every_place_follows_a_call_made_after_it_was_read(s):
    before, other = _said("c2"), _said("c1")
    assert [k for k, text in before.items() if "Stromal" not in text] == []
    s.decide("c2", "override", label="Fooblast", basis="our stain")
    after = _said("c2")
    assert [k for k, text in after.items() if "Fooblast" not in text] == []
    assert {after[k] for k in ("rail, gene sets", "marker header", "cell map", "CSV")} == {"Fooblast"}
    assert "Fooblast your call" in after["Summary table"]
    assert {k: v for k, v in _said("c1").items() if k != "check across clusters"} == {
        k: v for k, v in other.items() if k != "check across clusters"}


def test_a_rival_to_the_old_call_is_taken_off_and_not_relabelled(s):
    """It was worked out against Macrophages, so it says nothing about another call."""
    assert "Macrophages" in evidence_table._header_values("c3")["runner_up"]
    s.decide("c3", "override", label="Fooblast", basis="our stain")
    now = evidence_table._header_values("c3")
    assert (now["label"], now["runner_up"]) == ("Fooblast", "")


def test_a_call_does_not_borrow_the_confidence_of_the_one_it_replaced(s):
    """The Summary gives c2 Low, to re-check, once Ana calls it Fooblast. The board the agent reads says the same, and
    the sentence about the supplied call says whose level it is."""
    s.decide("c2", "override", label="Fooblast", basis="our stain")
    book = s.desk("case_lead").book
    assert book.get("band@c2").text.startswith("Confidence in the supplied call for c2, Stromal, is Very High")
    assert "c2: Fooblast; confidence Low; needs re-checking; overridden" in view.board_text(view.board(book))
