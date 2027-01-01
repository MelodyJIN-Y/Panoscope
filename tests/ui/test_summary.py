"""The Summary page, driven by clicks: hidden calls, the decision bar, accepting the plain calls together,
the text of the report, lab notes, and the report itself."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta, timezone

import pytest

from panoscope.agent import config as cfg
from panoscope.agent import memory, tools
from panoscope.cases.bench import when
from panoscope.cases.store import CaseError, cases_dir, context_dir
from panoscope.data import files
from panoscope.data.study import Study, changed
from panoscope.ui import data_access as da
from panoscope.ui import summary
from tests.conftest import DEMO_ID, clear_all_caches
from tests.journeys.flow import freeze, word
from tests.ui.screen import open_app, raw_markdown, run, screen_text, widget_keys


@pytest.fixture(autouse=True)
def study(app_tree, monkeypatch):
    """The test's own copy of the demo, used by Ana."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    with cfg.use_study(Study.open(DEMO_ID)) as study:
        assert study.dir.is_relative_to(app_tree)
        yield study


@pytest.fixture
def another_day(monkeypatch):
    """A lab where the date is not the date in UTC, which is what the record keeps."""
    with monkeypatch.context() as m:
        m.setenv("TZ", "Etc/GMT-14" if datetime.now(timezone.utc).hour >= 10 else "Etc/GMT+12")
        time.tzset()
        yield
    time.tzset()


def _notes() -> list:
    return memory.read_notes(tools.memory_base_dir())


def _ledger() -> list[tuple]:
    return [(e["kind"], e["cluster"], e["actor"]) for e in memory.read_decisions(tools.memory_base_dir())
            if e["kind"].startswith("decision_")]


def test_every_supplied_call_waits_until_somebody_asks_for_it():
    at = open_app("summary")
    seen = screen_text(at)
    assert "0 of 9 clusters decided." in seen and "9 supplied calls are hidden" in seen and "Mast Cells" not in seen
    at = run(at.button(key="sum_show_all").click())
    seen = screen_text(at)
    assert "c9 Mast Cells Medium" in seen and "hidden" not in seen and not da.hidden()


def test_a_study_without_markers_says_what_it_holds_and_asks_for_no_decision(app_tree):
    """A call is made from jazzPanda's markers. Without them there is nothing to decide, and no report to make."""
    inputs = app_tree / "synthetic_multisample_fixture" / "inputs"
    (inputs / "markers_top.csv").unlink()
    with cfg.use_study(Study.open("synthetic_multisample_fixture")) as study:
        at = open_app("summary", study=(str(study.data_root), study.id))
        seen = screen_text(at)
        assert "It does hold: gene set analysis, on the Pathways page; differential expression, on the Contrasts page." in seen
        assert "Export needs a call" not in seen and "clusters decided" not in seen and "ptbl" not in at.markdown[-1].value
        with pytest.raises(CaseError, match="there is no call to make here: a call is made from jazzPanda’s markers, and c1 has none"):
            da.session().decide("c1", "defer", basis="a stain")
        assert not cases_dir(study.id).exists() or not list(cases_dir(study.id).glob("*--c1--*"))
        assert '<table class="ptbl"' not in raw_markdown(at) and "3 supplied calls are hidden" in seen
        at = run(at.button(key="sum_show_all").click())
        assert "hidden" not in screen_text(at) and "sum_rest" not in widget_keys(at)
        at = run(at.button(key="snav_caveats").click())
        assert "no report can be made for this study" in screen_text(at) and not at.text_area

        for name in ("enrichment.csv", "de_edger.csv"):
            (inputs / name).unlink()
        (study.dir / "manifest.json").touch()                              # as a rebuild does
        assert changed(study)
        assert "It holds no other result either. One made elsewhere can be added on the More page." in summary.lead_html([], {})


@pytest.mark.req("UI-5.2-04", "UI-5.3-07", "SKM-S6-01")
def test_a_flagged_call_takes_a_second_tap_with_what_was_checked():
    """Looking at c9 again does not take its flag off, and once reopened it takes both taps again."""
    at = open_app("summary", sum_active_section="c9")
    assert "the supplied call is hidden" in screen_text(at) and at.button(key="rv_accept_c9").disabled
    at = run(at.button(key="sum_show_c9").click())
    at = run(at.button(key="rv_accept_c9").click())
    assert da.decision("c9") == {} and _notes() == []
    rests = at.button_group(key="rv_basis_sure_c9")
    assert rests.options == ["our own data", "a paper", "lab convention"]
    run(rests.set_value("a paper"))
    at = run(at.button(key="rv_sure_save_c9").click())
    [note] = _notes()
    assert (note.type, note.basis, note.author, note.claim) == ("validation", "paper", "Ana", "c9 is Mast Cells: a paper")
    [row] = [r for r in csv.DictReader(da.verdict_csv().splitlines()) if r["cluster"] == "c9"]
    assert (row["decision"], row["verify"]) == ("accepted", "TRUE") and da.display_verdict_for("c9").verify

    at = run(at.button(key="rv_reopen_c9").click())
    assert "rv_accept_c9" in widget_keys(at) and "rv_sure_save_c9" not in widget_keys(at)
    assert _ledger() == [("decision_accepted", "c9", "Ana"), ("decision_reopened", "c9", "Ana")]


@pytest.mark.req("UI-5.6-01", "UI-5.7-01")
def test_accepting_the_plain_calls_together_leaves_the_flagged_one_and_moves_no_number():
    """Agreement is counted as work done, never as support: there is no "8/9 confirmed"."""
    def numbers():
        return [(v.cluster, v.cell_type, v.confidence, v.confidence_score, v.verify) for v in da.composed_verdicts()]

    before = numbers()
    at = run(open_app("summary").button(key="sum_show_all").click())
    at = run(at.toggle(key="sum_rest").set_value(True))
    listed = screen_text(at)
    assert "c8: Dendritic, not tested" in listed and "c9: " not in listed
    at = run(at.button(key="sum_rest_go").click())
    plain = [f"c{n}" for n in range(1, 9)]
    assert {c: d["state"] for c, d in da.decisions().items()} == dict.fromkeys(plain, "ACCEPTED")
    assert numbers() == before and _notes() == [] and _ledger() == [("decision_accepted", c, "Ana") for c in plain]
    seen = screen_text(at)
    assert "8 of 9 clusters decided." in seen and seen.count("✓") == 8
    assert not re.search(r"\d+\s*(?:/|of)\s*\d+\s+(?:confirmed|accepted|agree\w*|validated)", seen, re.I)


def test_the_plain_calls_of_a_page_from_before_a_build_are_not_accepted_together(study):
    """Each has to be looked at again by itself. When a colleague did that for all of them, this page still shows the old results."""
    from panoscope.cases.session import Session
    from tests.test_ui_cache_keys import CHANGED, built_again
    from tests.ui.screen import looked

    at = run(open_app("summary").button(key="sum_show_all").click())
    for glm_coef in (1.5, 1.4):
        assert "sum_rest" in widget_keys(run(at.toggle(key="sum_rest").set_value(True)))
        built_again(study, glm_coef)
        if colleague := glm_coef == 1.4:
            assert changed(study)                                          # in the other window
            for n in range(1, 9):
                Session(study).case(f"c{n}")
        at = run(at.button(key="sum_rest_go").click())
        assert CHANGED in screen_text(at) and da.decisions() == {} and ("sum_rest_go" in widget_keys(at)) == colleague
        for n in range(1, 9):
            da.session().case(f"c{n}")
        at = looked(run(at))
    run(at.button(key="sum_rest_go").click())
    assert len(da.decisions()) == 8


def test_only_what_a_person_types_is_kept_as_their_words(study):
    """A draft changes when the call does. That is never taken for something they wrote."""
    saved, box = study.interp / "summary_edits.json", summary._skey("ws_c2")
    at = open_app("summary", sum_active_section="c2")
    at = run(at.button(key="sum_show_c2").click())
    assert "c2 is Stromal" in at.text_area(key=box).value
    run(at.toggle(key="rv_calling_c2").set_value(True))
    run(at.text_input(key="rv_free_c2").input("CAF"))
    at = run(at.button(key="rv_save_c2").click())
    draft = at.text_area(key=box).value
    assert "c2 is CAF" in draft and not saved.exists()

    run(at.text_area(key=box).input("Fibroblasts of the tumour edge."))
    assert json.loads(saved.read_text())["edits"] == {"c2": "Fibroblasts of the tumour edge."}
    at = open_app("summary", sum_active_section="c2")                      # a refresh
    assert at.text_area(key=box).value == "Fibroblasts of the tumour edge."
    at = run(at.button(key="undo_c2").click())
    assert at.text_area(key=box).value == draft and json.loads(saved.read_text())["edits"] == {}


@pytest.mark.req("MEM-5-01")
def test_a_cluster_excluded_with_a_call_says_so_wherever_the_call_goes_and_changes_no_number(study):
    from panoscope.cases import report as case_report
    from panoscope.ui import report

    def row() -> dict:
        return next(r for r in csv.DictReader(da.verdict_csv().splitlines()) if r["cluster"] == "c2")

    def cells() -> set:
        return {(r["call"], r["exclude"]) for r in csv.DictReader(da.cells_csv().splitlines()) if r["cluster"] == "c2"}

    markers = row()["key_markers"]
    at = run(open_app("summary", sum_active_section="c2").button(key="sum_show_c2").click())
    run(at.toggle(key="rv_calling_c2").set_value(True))
    run(at.text_input(key="rv_free_c2").input("Doublets"))
    run(at.checkbox(key="rv_exclude_c2").check())
    at = run(at.button(key="rv_save_c2").click())
    assert "Ana gave their own call: Doublets, and excluded the cluster." in screen_text(at)
    assert (row()["cell_type"], row()["exclude"], row()["key_markers"]) == ("Doublets", "TRUE", markers)
    assert cells() == {("Doublets", "TRUE")}
    assert "They excluded this cluster. Every number here was made with it" in case_report.markdown(
        case_report.case_report(cfg.current_study(), "c2", "marker-analysis"))
    assert [s.cluster for s in report.build_report_from_sources().sections if s.excluded] == ["c2"]
    assert "your call, excluded" in screen_text(open_app("summary"))

    run(at.button(key="rv_reopen_c2").click())
    assert row()["exclude"] == "FALSE" and cells() == {("", "FALSE")}


@pytest.mark.req("SKM-S6-01")
def test_a_lab_note_says_in_words_what_it_rests_on_and_makes_up_no_author():
    memory.create_note(claim="c2 is CAF here", scope="cluster", basis="own_validation", cluster="c2",
                       subject_cell_type="CAF", dataset=DEMO_ID, literature_search=lambda _q: ())
    seen = screen_text(run(open_app("summary").button(key="snav_labnotes").click()))
    assert "c2 is CAF here" in seen and "rests on our own data · firm" in seen and "own_validation" not in seen
    assert "Your lab, author not recorded, noted in this study" in seen and "you@example.com" not in seen


def test_the_conversation_is_about_the_cluster_on_the_page():
    """Another one can be the last that was looked at on Markers."""
    at = open_app("summary", cluster="c5", sum_active_section="c3")
    assert "Conversation on c3 " in screen_text(at)


def test_similar_past_cases_are_a_direction_to_look_in_and_wait_for_the_call(study, app_tree):
    """Only when asked. A past call would suggest one for a cluster whose own supplied call is still hidden."""
    shutil.copytree(study.dir, app_tree / "next_study", symlinks=True)
    s = da.session()
    s.reveal("c8")
    signed = s.decide("c8", "accept")
    with cfg.use_study(Study.open("next_study")) as following:
        where = dict(study=(str(following.data_root), following.id), sum_active_section="labnotes")
        at = open_app("summary", cluster="c8", **where)
        assert "past cases that look similar" in screen_text(at) and " shares " not in screen_text(at)
        seen = screen_text(run(at.button(key="ln_past_go").click()))
        assert "A direction to look in, not evidence. Nothing here counts for or against a call." in seen
        assert f"c8 in {DEMO_ID} ({study.tissue}) shares 4 of the 4 strongest markers of c8: LILRA4, " in seen
        assert f"signed by Ana on {when(signed.entries[-1].at)} · case {signed.id}" in seen
        assert "What it was called shows once you have seen the supplied call of c8." in seen and "Dendritic" not in seen
        da.session().reveal("c8")
        assert "It was called Dendritic." in screen_text(run(at))

        run(at.selectbox(key="ln_past_unit").select("c9"))
        assert " shares " not in screen_text(at)                           # that was said about c8
        seen = screen_text(run(at.button(key="ln_past_go").click()))
        assert "The other studies hold 1 signed cell type. None shares two strong markers with c9." in seen
    at = run(open_app("summary", sum_active_section="labnotes").button(key="ln_past_go").click())
    assert "No other study here has a signed cell type" in screen_text(at)


def test_another_gene_list_can_be_checked_before_an_experiment_and_is_not_kept(study):
    def files() -> dict:
        return {p: p.stat().st_mtime_ns for root in (study.dir, context_dir()) for p in root.rglob("*") if p.is_file()}

    at = open_app("summary", sum_active_section="panel")
    own, before = raw_markdown(at), files()
    assert "This is about the list you uploaded" not in screen_text(at)
    upload = at.file_uploader(key="sum_panel_file")
    assert upload.proto.max_upload_size_mb == 5                                       # not the size of a raw data folder
    run(upload.set_value(("list.csv", "\ufeffgene,why\nKRT8,lumen\nKIT,mast\nCPA3,mast\n".encode(), "text/csv")))
    assert "This is about the list you uploaded, not about this study’s panel." in screen_text(at)
    assert "3 genes" in screen_text(at) and "280 genes" not in at.markdown[-1].value and raw_markdown(at) != own
    for bad, why in ((b"\xff\xfeK\x00", "it is not plain text"), (b"a,b\n1,2\n", "none is called gene"), (b"", "no genes")):
        run(at.file_uploader(key="sum_panel_file").set_value(("list.csv", bad, "text/csv")))
        [said] = [x.value for x in at.info]
        assert said.startswith("This file cannot be ") and why in said, said
    run(at.file_uploader(key="sum_panel_file").set_value(None))
    assert raw_markdown(at) == own and files() == before


@pytest.mark.req("UI-5.2-06", "UI-5.8.6-01")
def test_a_report_names_itself_and_says_what_changed_since_the_last_one(study, another_day, monkeypatch):
    """Nothing can be downloaded before one deliberate step. Every date in it is the record's, however long it takes to make."""
    s, minutes = da.session(), iter(range(10**6))
    for used in ("panoscope.ui.summary.now", "panoscope.cases.session.now"):
        monkeypatch.setattr(used, lambda: (datetime(2026, 12, 24, tzinfo=timezone.utc) + timedelta(minutes=next(minutes))).isoformat())
    for c in study.units:
        s.reveal(c)
        s.decide(c, "accept", basis="Looked at the stain with 李 for TNF-α." if c == "c9" else "")
    at = open_app("summary")
    assert "9 of 9 clusters decided." in screen_text(at) and not at.download_button
    at = freeze(at)
    assert [b.key for b in at.download_button] == ["dl_docx", "dl_pdf", "dl_csv", "dl_cells.csv"]
    manifest = study.dir / "manifest.json"
    sha, day = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12], when(s.reports.rows[0]["at"])
    first = word(at)
    assert "The PDF cannot print 李, and shows ? instead. The Word file has every letter." in screen_text(at) and "with 李 for TNF-α" in first
    assert f"Report r1, frozen {day} by Ana. Study manifest {sha}, evidence {s.book.fingerprint[:12]}." in first
    assert "Decided again" not in first and f"generated {day}" in first

    markers = study.inputs / "markers_top.csv"
    text = markers.read_text()
    assert text.count("TCL1A,c8,1.87839818449647") == 1
    markers.write_text(text.replace("TCL1A,c8,1.87839818449647", "TCL1A,c8,1.5"))
    os.utime(manifest, (time.time() + 9, time.time() + 9))                 # a rebuild writes it last
    at = open_app("summary")
    assert not at.download_button and screen_text(at).count("not tested; decided on older results") == 9
    second = word(freeze(at))
    assert "Report r2, frozen " in second and f"evidence {da.session().book.fingerprint[:12]}." in second
    assert f"Decided again since report r1 of {day}: none. The study's results changed since then too." in second


def _decide_all(study) -> object:
    s = da.session()
    for c in study.units:
        s.reveal(c)
        s.decide(c, "accept", basis="Looked at the stain." if c == "c9" else "")
    return s


def test_no_report_goes_out_on_results_that_nobody_has_looked_at(study):
    """The step before it lists what a reader will see as unsettled, and that was the list from before the build."""
    from tests.test_ui_cache_keys import CHANGED, built_again
    from tests.ui.screen import late, looked

    _decide_all(study)
    at = open_app("summary")
    assert "decided on older results" not in screen_text(run(at.toggle(key="sum_freeze").set_value(True)))
    built_again(study, 1.5)
    at = late(run(at.button(key="sum_freeze_go").click()).button(key="sum_freeze_go"))            # tapped twice, in haste
    assert da.session().reports.rows == [] and CHANGED in screen_text(at) and "decided on older results" in screen_text(at)
    run(looked(at).button(key="sum_freeze_go").click())
    assert [r["id"] for r in da.session().reports.rows] == ["r1"]


def test_a_report_is_not_kept_when_a_build_ends_while_its_files_are_made(study, monkeypatch):
    """Its text held the old numbers and its table of cells the new clusters, under one number."""
    from panoscope.ui import report
    from tests.test_ui_cache_keys import CHANGED, built_again

    s, made = _decide_all(study), report.working_pdf
    at = run(open_app("summary").toggle(key="sum_freeze").set_value(True))
    monkeypatch.setattr(report, "working_pdf", lambda *a, **k: (built_again(study, 1.5), made(*a, **k))[1])
    at = run(at.button(key="sum_freeze_go").click())
    assert s.reports.rows == da.session().reports.rows == [] and not list(cases_dir(study.id).glob("reports/*"))
    assert CHANGED in screen_text(at) and at.button(key="sum_freeze_go").disabled


def test_a_flagged_cluster_that_was_put_off_unseen_is_named_before_the_report_goes_out(study):
    """The rules flag c9, and the page shows that before the call. The step before the report left it out."""
    for c in study.units:
        da.session().decide(c, "defer")
    seen = screen_text(run(open_app("summary").toggle(key="sum_freeze").set_value(True)))
    assert "c8: not settled, never tested c9: not settled, flagged for re-checking, never tested" in seen and "Mast" not in seen


@pytest.mark.req("UI-5.2-06")
def test_text_written_over_another_draft_is_named_before_the_report_goes_out(study):
    """Ana wrote about the myoepithelial layer in c4, then called c4 something else. Her words stay, and nothing said that
    they were written for the call before."""
    s, saved = _decide_all(study), study.interp / "summary_edits.json"
    other, box = "our text was written over another draft", {c: summary._skey(f"ws_{c}") for c in ("c2", "c4", "caveats")}
    for name in box:
        run(open_app("summary", sum_active_section=name).text_area(key=box[name]).input(f"Ana on {name}."))
    at = open_app("summary", sum_active_section="c4")
    assert other not in screen_text(run(at.toggle(key="sum_freeze").set_value(True)))

    s.reopen("c4")
    s.decide("c4", "override", label="Basal-like tumour", basis="our stain")
    at = open_app("summary", sum_active_section="c4")                      # a refresh
    assert at.text_area(key=box["c4"]).value == "Ana on c4."
    assert f"Y{other}. Check that it still fits, or go back to the draft." in screen_text(at)
    step = next(x for x in screen_text(run(at.toggle(key="sum_freeze").set_value(True))).splitlines() if "with your name on it" in x)
    assert re.search(rf"c4: [^:]*, y{other} c5: ", step) and step.endswith(f"Caveats: y{other}") and step.count(other) == 2

    run(at.text_area(key=box["c4"]).input("c4 is a basal-like tumour."))   # written over today's draft
    assert f"Y{other}" not in screen_text(at) and screen_text(at).count(other) == 1

    held = json.loads(saved.read_text())
    assert held["edits"] == {"c2": "Ana on c2.", "c4": "c4 is a basal-like tumour.", "caveats": "Ana on caveats."} and held.pop("over")
    saved.write_text(json.dumps(held))                                     # as the version before this one wrote it
    at = open_app("summary", sum_active_section="caveats")
    assert at.text_area(key=box["caveats"]).value == "Ana on caveats." and f"Y{other}" not in screen_text(at)


@pytest.mark.req("UI-5.2-06")
def test_a_frozen_report_can_be_had_again_after_a_refresh_and_after_the_next_one(study, monkeypatch):
    """The files were kept by the open page only. A refresh lost them, and freezing again made a report with another number."""
    s, kinds, box = _decide_all(study), ["docx", "pdf", "csv", "cells.csv"], summary._skey("earlier")

    def buttons(at) -> list[str]:
        return [b.key for b in at.download_button]

    def disk_full(*_a):
        raise OSError("no space left on device")
    with monkeypatch.context() as m:
        m.setattr("panoscope.data.files.os.replace", disk_full)
        at = freeze(open_app("summary"))
    assert "The report could not be saved, so it was not made: no space left on device" in screen_text(at)
    assert s.reports.rows == [] and not buttons(at)

    first = word(freeze(open_app("summary")))
    at = open_app("summary")                                               # a refresh, or a colleague
    assert buttons(at) == [f"dl_{k}" for k in kinds] and word(at) == first and "sum_freeze" not in widget_keys(at)
    assert f"Report r1, frozen {when(s.reports.rows[0]['at'])} by Ana." in screen_text(at) and box not in widget_keys(at)
    kept = {k: s.report_file("r1", k).read_bytes() for k in kinds}
    assert kept["csv"].decode() == da.verdict_csv() and kept["cells.csv"].decode() == da.cells_csv()

    s.reopen("c4", why="The stain came back.")
    at = open_app("summary")
    assert "still OPEN: c4" in screen_text(at) and not buttons(at)
    assert at.selectbox(key=box).options == [f"r1, frozen {when(s.reports.rows[0]['at'])} by Ana"]
    s.decide("c4", "override", label="Basal-like tumour", basis="our stain")
    at = freeze(open_app("summary"))
    at = run(at.selectbox(key=box).select("r1"))
    assert buttons(at) == [f"dl_{k}" for k in kinds] + [f"dl_{k}_r1" for k in kinds]
    assert "c4 \u00b7 Basal-like tumour" in word(at) and "Basal-like" not in first
    assert {k: s.report_file("r1", k).read_bytes() for k in kinds} == kept

    s.record_report("another version")                                     # as the version before this one kept it
    at = open_app("summary")
    at = run(at.selectbox(key=box).select("r3"))
    assert "No file of report r3 is kept here." in screen_text(at) and not buttons(at)


@pytest.mark.parametrize("name, what_helps", [
    ("review_state.json", "or move it out of that folder. What was signed is safe, and the Summary will name each cluster to decide again."),
    ("summary_edits.json", "or move it out of that folder. Only the wording typed for the report is lost."),
    ("signed.jsonl", "or take that line out. The decision it belongs to then no longer counts, and the Summary will name the cluster to "
                     "decide again.")])
def test_a_damaged_file_of_the_record_is_a_message_with_what_helps_and_stays_as_it_is(study, name, what_helps):
    s = da.session()
    s.decide("c2", "defer", basis="a stain")
    s.decide("c3", "defer", basis="a stain")
    da.save_summary_edits({"global": "Mine"}, {}, study.id)
    path = (cases_dir(study.id) if name == "signed.jsonl" else study.dir / "interp") / name
    path.write_text(cut := path.read_text("utf-8").replace("{", "", 1), "utf-8")
    for page in ("summary", "markers"):
        at = open_app(page, cluster="c2")
        assert not at.exception and f"{name} cannot be read" in at.warning[0].value and at.warning[0].value.endswith(what_helps)
    assert path.read_text("utf-8") == cut
    if name == "signed.jsonl":                                        # and what the page says does help
        path.write_text(cut.split("\n", 1)[1], "utf-8")
        named = ["c2"]
    else:
        path.unlink()
        named = ["c2", "c3"] if name == "review_state.json" else []
    clear_all_caches()
    at = open_app("summary")
    assert [w.value.split(":")[0] for w in at.warning if w.value[0] == "c"] == named


def test_what_went_out_in_a_report_is_accepted_again_only_with_a_reason_and_there_is_a_field_for_it(study):
    s = da.session()
    for c in ("c3", "c8"):
        s.reveal(c)
        s.decide(c, "accept")
    s.record_report("v1")
    (study.dir / "interp" / "review_state.json").unlink()             # an older copy of the study's folder was put back
    at = open_app("summary")
    assert [w.value.split(":")[0] for w in at.warning] == ["c3", "c8"] and "sum_rest" not in widget_keys(at)
    at = open_app("markers", cluster="c3")
    assert at.button(key="rv_accept_c3").disabled and at.button(key="rv_defer_c3").disabled
    run(at.text_input(key="rv_again_c3").input("The list was lost."))
    run(at.button(key="rv_accept_c3").click())
    assert not at.error and not at.exception and da.decision("c3")["state"] == "ACCEPTED"
    assert "rv_again_c5" not in widget_keys(open_app("markers", cluster="c5"))


def test_a_full_disk_is_said_in_words_with_what_was_saved(study, monkeypatch):
    def full(*_a):
        raise OSError(28, "No space left on device")
    at = open_app("markers", cluster="c3")
    with monkeypatch.context() as m:
        m.setattr(files.os, "replace", full)
        run(at.button(key="rv_defer_c3").click())
    assert not at.exception and "the case was signed, but the rest could not be written to the disk (No space left on device)" in at.error[0].value
    at = open_app("markers", cluster="c3")
    assert [w.value for w in at.warning] == [w.value for w in open_app("summary").warning]
    assert "c3: its signed decision" in at.warning[0].value and "is not in use" in at.warning[0].value
    at = run(at.button(key="rv_defer_c3").click())
    with monkeypatch.context() as m:
        m.setattr(files.os, "replace", full)
        run(at.button(key="rv_reopen_c3").click())
    assert not at.exception and "Make room, then reopen it again" in at.error[0].value


@pytest.mark.req("UI-5.4-01")
def test_a_decision_changed_outside_the_app_is_named_and_no_report_goes_out(study):
    s = da.session()
    for c in cfg.CLUSTER_ORDER:
        s.decide(c, "override", label="B cells", basis="our stain")
    assert "sum_freeze" in widget_keys(open_app("summary"))
    path = study.dir / "interp" / "review_state.json"
    path.write_text(path.read_text("utf-8").replace('"B cells"', '"Mast cells"', 1), "utf-8")
    clear_all_caches()
    at = open_app("summary")
    [said] = [w.value for w in at.warning]
    assert "c1: the decision in use is not the one that was signed" in said and said in screen_text(at)
    assert "sum_freeze" not in widget_keys(at)
