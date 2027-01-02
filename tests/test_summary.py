"""What the Summary page and its CSV say about each cluster. The clicks are in tests/ui/test_summary.py."""
from __future__ import annotations

import csv

import pytest

from panoscope.agent import config as cfg
from panoscope.agent import memory
from panoscope.cases import view
from panoscope.core.compat import SCORE_MAP
from panoscope.core.record import SPEC_VERSION
from panoscope.data.study import NOT_YET_CALLED
from panoscope.ui import data_access as da
from panoscope.ui import summary
from tests.conftest import DEMO_ID
from tests.ui.screen import plain


@pytest.fixture(autouse=True)
def study(app_tree):
    """The test's own copy: decisions are written into the study. It is the open one only while no study that an
    earlier test opened is left open (tests/conftest.py)."""
    study = cfg.current_study()
    assert study.dir.is_relative_to(app_tree)
    return study


def _csv() -> dict[str, dict[str, str]]:
    return {r["cluster"]: r for r in csv.DictReader(da.verdict_csv().splitlines())}


def test_every_cluster_has_a_complete_supplied_call() -> None:
    verdicts = da.all_verdicts()
    assert [v.cluster for v in verdicts] == list(cfg.CLUSTER_ORDER) and len(verdicts) == 9
    for v in verdicts:
        assert v.cell_type and v.cell_type_short and v.confidence and v.category and v.lineage


@pytest.mark.req("ARCH-18-03", "UI-5.8.6-01")
def test_the_csv_keeps_the_locked_columns_then_says_who_decided(study) -> None:
    """The locked columns are the ones in the committed verdicts.csv, in the same order. A call
    nobody asked to see is not in the file at all."""
    with (study.interp / "verdicts.csv").open() as f:
        locked = next(csv.reader(f))
    s = da.session()
    s.reveal("c1")
    case = s.decide("c1", "accept")
    head = next(csv.reader(da.verdict_csv().splitlines()))
    assert len(locked) == 11
    assert head == [*locked, "decided_by", "decided_at", "decision", "reason_codes", "decision_id", "spec_version"]

    rows = _csv()
    assert list(rows) == list(cfg.CLUSTER_ORDER) and {r["spec_version"] for r in rows.values()} == {SPEC_VERSION}
    c1 = rows.pop("c1")
    assert (c1["cell_type"], c1["decision"], c1["decided_by"], c1["decided_at"], c1["decision_id"]) == (
        "Tumor", "accepted", s.by, case.entries[-1].at, case.id)
    for r in rows.values():
        assert (r["cell_type"], r["confidence"], r["decision"], r["decided_by"]) == (NOT_YET_CALLED, "", "open", "")


def test_a_note_that_leaves_a_cluster_out_changes_the_export_and_not_the_result() -> None:
    before = _csv()["c9"]
    assert [v.exclude for v in da.composed_verdicts()] == [v.exclude for v in da.all_verdicts()]
    memory.create_note(claim="c9 is a doublet-rich cluster; exclude it", scope="cluster", basis="own_validation",
                       cluster="c9", note_type="exclude", dataset=DEMO_ID, literature_search=lambda _q: ())
    assert [v.cluster for v in da.composed_verdicts() if v.exclude] == ["c9"]
    assert _csv()["c9"] == before | {"exclude": "TRUE"} and before["exclude"] == "FALSE"
    assert not da.verdict_for("c9").exclude                 # the built result is never written to


@pytest.mark.req("ARCH-8.2-01", "CLAUDE-MEM-01", "UI-5.1-01")
def test_the_biologists_call_is_used_and_a_paper_against_it_is_kept_beside_it() -> None:
    """The call replaces the supplied one wherever calls are listed, with the band the same fixed
    rules give it. A paper that disagrees is shown, and never sets verify."""
    from panoscope.agent.types import Citation

    against = Citation(pmid="30000009", title="", authors="", year=2020, journal="", stance="dissent", is_real=True)
    memory.create_note(claim="c2 is CAF, not generic stroma", scope="cluster", basis="own_validation", cluster="c2",
                       subject_cell_type="CAF", note_type="celltype_override", subject_lineage="Fibroblast",
                       subject_category="Stromal", dataset=DEMO_ID, literature_search=lambda _q: (against,))
    now = {v.cluster: v for v in da.composed_verdicts()}
    assert (now["c2"].cell_type, now["c2"].lineage, now["c2"].category) == ("CAF", "Fibroblast", "Stromal")
    rules = da._biologist_assessment("c2", "CAF")
    assert (now["c2"].confidence, now["c2"].verify) == (rules.band, rules.verify)
    assert now["c2"].confidence_score == SCORE_MAP[rules.band] != da.verdict_for("c2").confidence_score
    assert now["c1"].cell_type == "Tumor" and da.verdict_for("c2").cell_type == "Stromal"


@pytest.mark.req("UI-5.3-01")
def test_a_row_shows_only_markers_until_somebody_asks_for_the_call() -> None:
    def rows() -> dict[str, str]:
        lines = {x.unit: x for x in view.board(da.session().desk("case_lead").book)}
        html = summary.table_html(da.composed_verdicts(), lines, set())
        return dict(zip(cfg.CLUSTER_ORDER, html.split("<tr>")[2:], strict=True))      # after the two heading parts

    for v in da.all_verdicts():
        row, call = rows()[v.cluster], v.cell_type.replace("_", " ")
        assert f"{v.cluster} hidden not tested Key markers: {', '.join(v.key_markers[:4])}." in plain(row)
        assert call not in plain(row) and "pano-cfb" not in row and "&#9873;" not in row
        da.session().reveal(v.cluster)
        row = rows()[v.cluster]
        assert f"{v.cluster} {call} {v.confidence}" in plain(row) and v.key_markers[0] in plain(row)
        assert ("&#9873;" in row) is ("Re-check:" in row) is v.verify


def test_a_flag_names_its_real_cause() -> None:
    """Never a blanket "thin": a call flagged for poor specificity is not a call with few markers."""
    assert summary.flag_reason(da.verdict_for("c9")) == "it rests on 2 markers"
    assert not [v.cluster for v in da.all_verdicts() if "thin" in summary.flag_reason(v).lower()]


def test_a_flag_says_how_little_of_the_marker_list_could_be_read(monkeypatch):
    """A public list names a hundred genes and a small panel holds a few: the person must see that this is why."""
    from types import SimpleNamespace

    from panoscope.ui import data_access as da, summary

    book = da.session().book
    v = SimpleNamespace(cluster="c6", cell_type="B_Cells", evidence=[SimpleNamespace(glm_coef=x, caveats=[]) for x in (3, 2, 1)])
    for ref, says in ((("MS4A1", *(f"OFF{i}" for i in range(9))), "only 1 of the 10 genes on the marker list for this name could be read on this panel"),
                      (("MS4A1", "ERBB2", "LUM"), "only 1 of the 3 listed markers that could be read are markers of this cluster")):
        monkeypatch.setitem(book.reference, "B_Cells", ref)
        assert summary.flag_reason(v) == says


def test_a_b_cell_is_not_a_follicular_helper_t_cell():
    from panoscope.agents.words import KINDS

    b_cells = next(row for row in KINDS if row.search("B cells"))
    assert b_cells.search("follicular B cells") and b_cells.search("follicle") and not b_cells.search("T follicular helper cells")
