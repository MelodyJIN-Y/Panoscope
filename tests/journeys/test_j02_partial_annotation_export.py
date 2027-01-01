"""J2: partial annotation, a flagged accept, a defer, then export (S2)."""
from __future__ import annotations

import csv
import hashlib
import re

import pytest

from tests.conftest import DEMO_ID
from tests.journeys.flow import accept, defer, freeze, go, import_corpus, literature, upload, word
from tests.ui.screen import open_app, run, screen_text


@pytest.mark.req("UI-5.2-01", "UI-5.2-04", "UI-5.2-03")
def test_a_flagged_accept_says_what_was_checked_and_a_defer_says_what_it_waits_for(
        isolated, monkeypatch, tmp_path):
    """Given the demo with every cluster OPEN, c9 the rubric's only verify=TRUE call, and one
    paper each way on CPA3 in mast cells,
    When the PI opens Summary, Then there is no download and it names every OPEN cluster;
    When they accept c9, Then one tap is not enough: they say what they checked, and that is
    kept as a validation note with both papers on it (interface §5.6);
    When they look at c3 and defer it, Then one tap keeps what would settle it, and the
    report prints it; the other seven take one tap each and leave no note."""
    from panoscope.agent import memory, tools
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da

    study = Study.open(DEMO_ID)
    with (study.interp / "verdicts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["cluster"] for r in rows if r["verify"] == "TRUE"] == ["c9"]
    clusters = [r["cluster"] for r in rows]
    path = literature(isolated, monkeypatch, study, tmp_path, [
        ("pmid:301", "CPA3", "Mast_Cells", "agree"), ("pmid:302", "CPA3", "Mast_Cells", "dissent")])
    at = run(import_corpus(upload(), DEMO_ID, path).button(key="ob_corpus_skip").click())
    at = go(at, "summary")
    assert not at.download_button
    assert f"still OPEN: {', '.join(clusters)}" in screen_text(at)

    at = go(at, "markers", "c9")
    run(at.toggle(key="rv_reveal_c9").set_value(True))
    at = run(at.button(key="rv_accept_c9").click())
    assert "What did you check?" in screen_text(at) and da.decision("c9") == {}
    at = accept(at, "c9", "toluidine blue on the next section")
    assert da.decision("c9")["state"] == "ACCEPTED"
    [note] = memory.read_notes(tools.memory_base_dir())
    assert (note.type, note.claim) == ("validation", "c9 is Mast Cells: toluidine blue on the next section")
    assert ([c.pmid for c in note.tension.agree], [c.pmid for c in note.tension.dissent]) == (["301"], ["302"])

    run(go(at, "markers", "c3").toggle(key="rv_reveal_c3").set_value(True))
    at = defer(at, "c3")
    waits = da.decision("c3")["reason"]
    assert waits.startswith("To settle Macrophages vs T Cells") and "CD4" in waits and "CD3D is not in this analysis, although the instrument measured it" in waits

    for c in clusters:
        if c not in ("c3", "c9"):
            at = accept(at, c)
    assert [n.id for n in memory.read_notes(tools.memory_base_dir())] == [note.id]
    assert f"It waits for: {waits}" in word(freeze(at))


@pytest.mark.req("UI-5.2-06")
def test_a_report_goes_out_in_one_deliberate_step_and_a_later_change_says_why(isolated, monkeypatch):
    """Given every cluster decided, c3 put off,
    When the PI wants the report, Then there is nothing to download until they have read what
    is unsettled and confirmed; the file says which report it is, who froze it and from which
    manifest;
    When they reopen c3 afterwards, Then it asks why, export is refused again, and the next
    report names c3 as decided again, with who had decided it and why that was taken back."""
    from panoscope.ui import data_access as da

    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    at = open_app("summary")
    s = da.session()
    for c in s.study.units:                         # the taps are the first test's subject
        s.reveal(c)
        s.decide(c, "defer" if c == "c3" else "accept", basis="Looked at the stain." if c == "c9" else "")
    at = go(at, "summary")
    assert "9 of 9 clusters decided." in screen_text(at) and not at.download_button
    at = run(at.toggle(key="sum_freeze").set_value(True))
    seen = screen_text(at)
    assert "c3: not settled" in seen and "c9: flagged for re-checking" in seen and not at.download_button
    at = run(at.button(key="sum_freeze_go").click())
    assert [b.key for b in at.download_button] == ["dl_docx", "dl_pdf", "dl_csv", "dl_cells.csv"]
    manifest = hashlib.sha256((s.study.dir / "manifest.json").read_bytes()).hexdigest()[:12]
    assert re.search(rf"Report r1, frozen \S+ \S+ UTC by Ana\. Study manifest {manifest}, evidence ", word(at))

    at = go(at, "markers", "c3")
    assert at.button(key="rv_reopen_c3").disabled
    at = run(at.text_input(key="rv_why_c3").input("The CD3 stain came back."))
    at = run(at.button(key="rv_reopen_c3").click())
    at = go(at, "summary")
    assert "still OPEN: c3" in screen_text(at) and not at.download_button
    report = word(freeze(accept(at, "c3")))
    assert re.search(r"Report r2, frozen .* Decided again since report r1 of \S+ \S+ UTC: c3\.", report)
    assert "since taken back or replaced: Ana left it undecided on" in report
    assert "The decision was taken back. The CD3 stain came back. Report r1 had gone out with it." in report
