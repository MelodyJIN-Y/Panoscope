"""The case file keeps its promises whoever writes to it."""
import json
import os
import sys
import threading
from dataclasses import asdict
from pathlib import Path

import pytest

from panoscope.cases import view
from panoscope.cases.store import Case, CaseError, version
from panoscope.tests_library.base import Outcome, TestResult

AT = "2026-12-24T00:00:00+00:00"


@pytest.fixture
def case():
    return Case.open_new("demo", "c8", "marker-analysis", evidence="fp", at=AT)


def explain(c, name="pDC", technical=False):
    return c.explain(name, technical, "why", ["TCL1A@c8"], "investigator", AT).data["id"]


def result(outcome="argues_against"):
    return asdict(TestResult("mixture", "1", "c8", Outcome(outcome), "Said.", (("n", 3.0),),
                             ("more cells",) if outcome == "cannot_tell" else ()))


def test_a_test_needs_a_prediction_made_before_it(case):
    e = explain(case)
    with pytest.raises(CaseError, match="before it runs"):
        case.record_test("mixture", {"other": "c6"}, result(), "test:1", "investigator", AT)
    case.predict(e, "mixture", {"other": "c6"}, "argues_against", "investigator", AT)
    case.record_test("mixture", {"other": "c6"}, result(), "test:1", "investigator", AT)
    with pytest.raises(CaseError, match="already run"):
        case.predict(explain(case, "mixed", True), "mixture", {"other": "c6"}, "supports", "investigator", AT)


@pytest.mark.parametrize("a,b,outcome,want", [
    ("argues_against", "supports", "argues_against", ["survived testing", "argued against"]),
    ("argues_against", "supports", "cannot_tell", ["still open", "still open"]),
    ("supports", "supports", "supports", ["still open", "still open"]),       # a test that separates nothing
])
def test_outcomes_decide_what_stands(case, a, b, outcome, want):
    x, y = explain(case), explain(case, "mixed with B cells", True)
    case.predict(x, "mixture", {"other": "c6"}, a, "investigator", AT)
    case.predict(y, "mixture", {"other": "c6"}, b, "investigator", AT)
    case.record_test("mixture", {"other": "c6"}, result(outcome), "test:1", "investigator", AT)
    assert [s["status"] for s in case.standing()] == want


def test_cannot_finish_with_an_untested_unexplained_alternative(case):
    assert len(case.unfinished()) == 2
    x, y = explain(case), explain(case, "bleed", True)
    case.predict(x, "mixture", {"other": "c6"}, "argues_against", "investigator", AT)
    case.predict(y, "mixture", {"other": "c6"}, "supports", "investigator", AT)
    assert any("never run" in u for u in case.unfinished())
    case.record_test("mixture", {"other": "c6"}, result(), "test:1", "investigator", AT)
    z = explain(case, "activated B cells")
    assert case.unfinished() == [f"{z} (activated B cells) has no test and no stated reason"]
    case.append("open_question", "investigator", dict(question="B or pDC?", why_open="CLEC4C is off the panel",
                                                      settles="IHC", explanations=[z]), AT)
    assert case.unfinished() == [] and case.open_points() == ["B or pDC?"]


def test_a_tested_explanation_has_no_reason_for_not_being_tested(case):
    """The question was noted while nothing had been tried. A test was found later, and its outcome is what counts."""
    x, y = explain(case), explain(case, "mixed with B cells", True)
    case.append("open_question", "investigator", dict(question="B or pDC?", why_open="CLEC4C is off the panel", settled_by="IHC", explanations=[x]), AT)
    assert [(s["status"], s["reason"]) for s in case.standing()] == [("could not be tested", "CLEC4C is off the panel"), ("untested", "")]
    case.predict(x, "mixture", {"other": "c6"}, "argues_against", "investigator", AT)
    case.predict(y, "mixture", {"other": "c6"}, "supports", "investigator", AT)
    case.record_test("mixture", {"other": "c6"}, result(), "test:1", "investigator", AT)
    assert [(s["status"], s["reason"]) for s in case.standing()] == [("survived testing", ""), ("argued against", "")]


def test_same_explanation_twice_and_no_evidence(case):
    explain(case)
    with pytest.raises(CaseError, match="already proposed"):
        explain(case, " PDC ")
    with pytest.raises(CaseError, match="evidence"):
        case.explain("x", False, "", [], "investigator", AT)


def test_tampering_shows_and_blocks_signing(case):
    explain(case)
    explain(case, "bleed", True)
    lines = case.path.read_text().splitlines()
    d = json.loads(lines[1]); d["data"]["name"] = "changed"
    case.path.write_text("\n".join([lines[0], json.dumps(d), *lines[2:]]) + "\n")
    c = Case(case.path)
    assert c.broken_at() == 1
    with pytest.raises(CaseError, match="was changed or taken out after it was written"):
        c.sign(person="J", action="accept", label="", basis="", at=AT, facts={}, verdict={})
    case.path.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
    assert Case(case.path).broken_at() == 1


def _lines(case):
    return case.path.read_text("utf-8").rstrip("\n").split("\n")


def _put(case, lines):
    case.path.write_text("\n".join(lines) + "\n", "utf-8")


def _rewrite(lines, n, **data):
    """Change entry ``n`` and redo every digest after it, as someone who knows the format could."""
    from panoscope.cases.store import _digest
    out, prev = [], ""
    for i, x in enumerate(map(json.loads, lines)):
        if i == n:
            x["data"].update(data)
        x["prev"] = prev
        prev = x["digest"] = _digest(x["n"], x["kind"], x["by"], x["at"], x["data"], prev)
        out.append(json.dumps(x))
    return out


def test_a_signed_case_shows_a_cut_end_a_rewrite_and_a_change_that_keeps_the_length(case):
    explain(case)
    case.sign(person="Ana", action="accept", label="", basis="", at=AT, facts={}, verdict={})
    whole = _lines(case)
    assert case.broken_at() is None
    _put(case, whole[:-1])
    assert case.broken_at() == 2 and Case(case.path).broken_at() == 2
    _put(case, _rewrite(whole, 2, person="Bob"))
    assert Case(case.path).broken_at() == 0
    _put(case, [whole[0], whole[1].replace("pDC", "pDX"), whole[2]])
    assert case.broken_at() == 1, "a case already in memory reads the file again"
    _put(case, whole)
    assert case.broken_at() is None
    at = case.path.stat().st_mtime_ns
    _put(case, [whole[0], whole[1].replace("pDC", "pDX"), whole[2]])
    os.utime(case.path, ns=(at, at))
    assert case.broken_at() == 1, "neither its length nor its time tells of the change"


@pytest.mark.parametrize("odd", ["\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\r\n", "\r"])
def test_text_pasted_with_any_line_break_is_read_back_as_it_was(case, odd):
    explain(case, f"a{odd}b")
    again = Case(case.path)
    assert again.of("explanation")[0].data["name"] == f"a{odd}b" and again.broken_at() is None


def test_one_damaged_file_does_not_cost_the_others(case):
    other = Case.open_new("demo", "c1", "marker-analysis", evidence="fp", at=AT)
    lines = _lines(case)
    _put(case, ["{not json", *lines])
    assert [c.id for c in Case.all("demo")] == [other.id] and Case.latest("demo", "c8", "marker-analysis") is None
    assert Case.damaged("demo") == [f"line 1 of {case.path.name} cannot be read, so this case cannot be used"]
    with pytest.raises(CaseError, match="cannot be read"):
        case.broken_at()
    assert Case.open_new("demo", "c8", "marker-analysis", evidence="fp", at=AT).id != case.id


def test_an_entry_cut_short_by_a_crash_is_dropped_and_work_goes_on(case):
    explain(case)
    with case.path.open("a", encoding="utf-8") as f:
        f.write('{"n": 2, "kind": "expl')
    c = Case(case.path)
    assert len(c.entries) == 2 and c.broken_at() is None
    explain(c, "bleed", True)
    assert [e.n for e in Case(case.path).entries] == [0, 1, 2] and c.broken_at() is None


def test_signing(case):
    with pytest.raises(CaseError, match="named person"):
        case.sign(person=" ", action="accept", label="", basis="", at=AT, facts={}, verdict={})
    with pytest.raises(CaseError, match="override needs"):
        case.sign(person="J", action="override", label="CAF", basis="", at=AT, facts={}, verdict={})
    case.sign(person="J", action="override", label="CAF", basis="IHC", at=AT, facts={}, verdict={})
    assert case.signed and case.revealed and case.decision["label"] == "CAF"
    with pytest.raises(CaseError, match="signed"):
        explain(case)


@pytest.mark.parametrize("bad", ["../../x", "a--b--1", "", "marker-analysis--c8--001/../x"])
def test_ids_cannot_leave_the_folder(bad):
    with pytest.raises(CaseError):
        Case.load("demo", bad)
    with pytest.raises(CaseError):
        Case.all("../" + bad)


def test_two_cases_side_by_side(case):
    b = Case.open_new("demo", "c8", "marker-analysis", evidence="fp", at=AT, continues=case.id)
    assert b.id != case.id and Case.latest("demo", "c8", "marker-analysis").id == b.id
    assert Case.load("demo", case.id).entries == case.entries


def test_two_subjects_that_share_a_file_name_are_two(case):
    a, b = (Case.open_new("demo", s, "marker-analysis", evidence="fp", at=AT) for s in ("c1, c8", "c1 + c8"))
    assert a.id.rpartition("--")[0] == b.id.rpartition("--")[0]
    assert Case.latest("demo", "c1, c8", "marker-analysis").id == a.id and [c.id for c in b.line()] == [b.id]


def test_a_cluster_reopened_many_times_stays_quick(case, monkeypatch):
    """Each case asked every later one for its searches, and each of those asked again. Twenty cases never came to an end."""
    cases = [case, *(Case.open_new("demo", "c8", "marker-analysis", evidence="fp", at=AT) for _ in range(11))]
    for c in cases:
        c.append("literature_question", "investigator", {"question": f"Is it so, {c.id}?"}, AT)
    lines, line, reads, read = [], Case.line, [], Path.read_bytes
    monkeypatch.setattr(Case, "line", lambda self: lines.append(self.id) or line(self))
    monkeypatch.setattr(Path, "read_bytes", lambda self: reads.append(self) or read(self))
    assert view.searches(case) == ([], [f"Is it so, {case.id}?"]) and lines == [case.id]
    assert len(Case.all("demo")) == 12
    reads.clear()
    assert len(Case.all("demo")) == len(case.line()) == 12 and reads == [], "no file has changed since it was read"
    explain(cases[3])
    assert len(Case.all("demo")[3].entries) == 3 and reads == [cases[3].path]


def test_a_version_is_found_while_a_page_is_being_drawn():
    """Streamlit puts its script's folder in front of the search path and takes it away again, on every run. An agent then
    ended with "it stopped unexpectedly (PackageNotFoundError)"."""
    over = threading.Event()

    def draw():
        while not over.is_set():
            sys.path.insert(0, "/a page")
            sys.path.remove("/a page")
    page = threading.Thread(target=draw)
    page.start()
    try:
        assert len({version("langgraph") for _ in range(300)}) == 1
    finally:
        over.set()
        page.join()


def test_what_the_panel_could_read_is_no_evidence_about_a_cell_type(case):
    """A surprise about the panel would else argue against the right cell type: an absence that was never measured is none."""
    x, y, z = explain(case, "T cells"), explain(case, "NK cells"), explain(case, "the signal is missing because the probe failed", True)
    for e, expects in ((x, "argues_against"), (y, "supports"), (z, "supports")):
        case.predict(e, "panel_capability", {"gene": "CD4"}, expects, "investigator", AT)
    case.record_test("panel_capability", {"gene": "CD4"}, result("supports"), "test:1", "investigator", AT)
    assert [s["status"] for s in case.standing()] == ["still open", "still open", "survived testing"]
