"""What a decision leaves behind: written whole, signed once, and the same wherever it is read.

Each test here comes from a way in which the record was lost, or said something untrue.
"""
import threading

import pytest

from panoscope import tests_library
from panoscope.agent import compose, memory
from panoscope.agent import config as cfg
from panoscope.agents.models import Ledger
from panoscope.agents.tools import reading
from panoscope.cases import flow, session, view
from panoscope.cases.bench import now, recheck
from panoscope.cases.report import markdown, study_report
from panoscope.cases.session import Session
from panoscope.cases.store import Case, CaseError, cases_dir
from panoscope.data import files
from panoscope.data.study import Study
from panoscope.knowledge import levels
from panoscope.pipeline import decisions, paths, store
from panoscope.ui import case_panel, conversation, report
from panoscope.ui import data_access as da
from tests.agents.fakes import models, scripted, sent, use
from tests.cases.test_session import challenge, fact, investigation, say, yes
from tests.conftest import clear_all_caches

DEMO = "xenium_hbreast_sample1"
MARKERS = "marker-analysis"


@pytest.fixture
def study(app_tree):
    return Study.open(DEMO)


def _decisions(study):
    return paths.review_state_json(study.id, study.dir.parent)


def _note(s, claim):
    s.emit(dict(card="memory", claim=claim, basis="own_validation", cluster="", draft={}, conflicts=[]))
    return s.confirm(s.cards()[-1]["id"])


def _told(study):
    return markdown(study_report(study))


def _full(*_a, **_k):
    raise OSError(28, "No space left on device")


# ------------------------------------------------------------------------------ files
def test_a_damaged_list_of_decisions_is_named_and_never_written_over(study):
    s = Session(study, models(), by="Ana")
    s.decide("c1", "defer", basis="a stain")
    path = _decisions(study)
    path.write_text(cut := path.read_text("utf-8")[:-40], "utf-8")
    with pytest.raises(ValueError, match="review_state.json cannot be read"):
        s.decide("c2", "defer", basis="a stain")
    assert path.read_text("utf-8") == cut


def test_a_damaged_note_is_named_and_brings_no_withdrawn_call_back(study):
    """The file may be the one that takes a call back, so no other note counts as a call by itself until it is put right."""
    s = Session(study, models(), by="Ana")
    for u, name in (("c8", "B cells"), ("c9", "Fibroblasts")):
        s.reveal(u)
        s.decide(u, "override", label=name, basis="a stain", kind="own_validation")
    s.reopen("c9", why="the stain was read wrongly")
    assert set(decisions.current(study.id, study.dir.parent)) == {"c8"} and view.out_of_step(study) == {}
    [gone] = [n for n in memory.read_notes() if n.relation == "retire"]
    path = memory.corrections_dir() / f"{gone.id}.json"
    for damage in (path.read_text("utf-8")[:200], "[]", "null"):
        path.write_text(damage, "utf-8")
        assert set(decisions.current(study.id, study.dir.parent)) == {"c8"}
        assert f"The note file {path.name} in the folder corrections cannot be read" in view.out_of_step(study)[path.name]
        with cfg.use_study(study):
            assert compose.override_call("c8") == "B cells" and compose.override_call("c9") is None


def test_a_write_that_fails_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    files.write_whole(path, "none")
    path.chmod(0o640)
    files.write_whole(path, "one")
    assert path.stat().st_mode & 0o777 == 0o640                      # a file shared with the lab stays shared
    monkeypatch.setattr(files.os, "replace", _full)
    with pytest.raises(OSError):
        files.write_whole(path, "two")
    assert path.read_text() == "one" and [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_a_full_disk_costs_no_earlier_decision_and_says_what_was_saved(study, monkeypatch):
    s = Session(study, models(), by="Ana")
    s.decide("c1", "defer", basis="a stain")
    s.decide("c2", "override", label="Fibroblasts", basis="a stain")
    kept = store.load_decisions(study.id, study.dir.parent)
    with monkeypatch.context() as m:
        m.setattr(files.os, "replace", _full)
        with pytest.raises(CaseError, match="the case was signed, but the rest could not be written to the disk .No space left"):
            s.decide("c3", "defer", basis="a stain")
        with pytest.raises(OSError):
            _note(s, "TCL1A is reliable in this assay")
    assert store.load_decisions(study.id, study.dir.parent) == kept and [n.scope_ref.cluster for n in memory.read_notes()] == ["c2"]
    assert "is not in use, although nobody took it back. Decide it again." in view.out_of_step(study)["c3"]
    s.decide("c3", "defer", basis="a stain")
    assert view.out_of_step(study) == {}


@pytest.mark.parametrize("signed", [False, True])
def test_a_case_file_with_nothing_in_it_is_passed_over_and_a_signed_one_is_named(study, signed):
    """A full disk or a stop just as a case is opened leaves one behind."""
    s = Session(study, models(), by="Ana")
    c = s.decide("c3", "defer", basis="a stain") if signed else s.case("c3")
    c.path.write_bytes(b"")
    assert Case.all(study.id) == [] and "c3" in _told(study)
    assert [x.split(" is ")[0] for x in Case.damaged(study.id)] == [f"The signed case {c.id}"] * signed
    assert list(view.out_of_step(study)) == ["c3"] * signed
    with pytest.raises(CaseError, match="no case"):
        Case.load(study.id, c.id)
    again = Session(study, models(), by="Ana").decide("c3", "defer", basis="a stain")
    assert again.id != c.id and view.out_of_step(study) == {}


@pytest.mark.parametrize("name", ["spend", "conversation", "reports", "notes_read", "signed"])
def test_a_last_line_cut_short_costs_only_that_line(study, name):
    s = Session(study, models(), by="Ana")
    s.ledger.add(0.5, role="case_lead")
    s.decide("c1", "defer", basis="a stain")
    s.record_report("v1")
    s.notes_shown(["n1"])
    s.log.add(who="biologist", text="hello", unit="c1")
    path = cases_dir(study.id) / f"{name}.jsonl"
    whole = path.read_text("utf-8")
    path.write_text(whole + '{"n": 7, "cut', "utf-8")
    again = Session(study, models(), by="Ana")
    again.decide("c2", "defer", basis="a stain")
    again.ledger.add(0.25, role="case_lead")
    again.record_report("v2")
    again.notes_shown(["n2"])
    again.log.add(who="biologist", text="again", unit="c1")
    assert path.read_text("utf-8").startswith(whole) and len(files.rows(path)) > len(whole.splitlines())
    path.write_text('{"cut\n' + whole, "utf-8")
    with pytest.raises(ValueError, match=f"line 1 of .*{name}.jsonl cannot be read"):
        (Session(study, models()), Case.damaged(study.id))


def test_two_sessions_of_one_study_spend_from_one_limit_and_see_the_same_work(study):
    a, b = Session(study, models()), Session(study, models())
    a.ledger.set_limit(1.0, now())
    a.ledger.add(0.75, role="investigator")
    assert (b.ledger.spent, b.ledger.limit) == (0.75, 1.0) and a.jobs is b.jobs and a._slots is b._slots
    assert Ledger(None, 2.0).limit == 2.0


def test_a_question_stays_in_sight_until_it_is_answered(study, monkeypatch):
    """Two windows ask at once, and a study that was built again meanwhile has a new session."""
    may_end = {"one": threading.Event(), "two": threading.Event()}
    monkeypatch.setattr(session.lead, "turn", lambda s, text, **k: may_end[text].wait(10))
    a = Session(study, models())
    a.ask("one")
    b = Session(study, models())
    b.ask("two")
    for text, asked in (("one", a), ("two", b)):
        assert a.asking == b.asking == text and a.busy and b.busy
        may_end[text].set()
        asked._reply.join(10)
    assert not (a.busy or b.busy)


# --------------------------------------------------------------------- deciding and signing
def test_two_windows_that_decide_at_once_lose_nothing(study):
    s, wrong = Session(study, models(), by="Ana"), []

    def window(units):
        for u in units:
            try:
                s.decide(u, "defer", basis="a stain")
            except Exception as e:  # noqa: BLE001 - shown by the assertion
                wrong.append(e)
    both = [threading.Thread(target=window, args=(us,)) for us in (["c1", "c2", "c3", "c4"], ["c5", "c6", "c7", "c9"])]
    [t.start() for t in both]
    [t.join() for t in both]
    assert not wrong and len(store.load_decisions(study.id, study.dir.parent)) == 8 and view.out_of_step(study) == {}


def test_two_windows_that_reopen_at_once_take_it_back_once(study, monkeypatch):
    s, ben, said, real = Session(study, models(), by="Ana"), Session(study, models(), by="Ben"), [], decisions.reopen
    s.decide("c8", "defer", basis="a stain")

    def other():
        try:
            ben.reopen("c8")
        except CaseError as e:
            said.append(str(e))
    second = threading.Thread(target=other)

    def meanwhile(*a, **kw):
        monkeypatch.setattr(decisions, "reopen", real)
        second.start()
        second.join(0.5)
        return real(*a, **kw)
    monkeypatch.setattr(decisions, "reopen", meanwhile)
    s.reopen("c8")
    second.join(10)
    assert said == ["c8 has no decision to reopen"]
    assert len([n for c in Case.all(study.id) for n in c.of("note") if n.data["text"].startswith(view.TAKEN_BACK)]) == 1


def test_two_windows_that_freeze_at_once_do_not_mix_their_files(study, monkeypatch):
    s, write, other = Session(study, models(), by="Ana"), files.write_whole, []

    def slow(path, content):
        if not other:                                         # the second window freezes while the first is still writing
            other.append(threading.Thread(target=s.record_report, args=("v2", {"docx": "two", "csv": "two"})))
            other[0].start()
            other[0].join(0.5)
        write(path, content)
    monkeypatch.setattr(files, "write_whole", slow)
    s.record_report("v1", {"docx": "one", "csv": "one"})
    other[0].join()
    assert {r["id"]: [s.report_file(r["id"], k).read_text() for k in ("docx", "csv")] for r in s.reports.rows} == {
        "r1": ["one", "one"], "r2": ["two", "two"]}
    with pytest.raises(CaseError, match="has the number r2. Make this one again"):      # made as r2 while the other window was faster
        s.record_report("v3", {"docx": "three"}, "r2", "2026-12-24T08:10:00+00:00")
    assert len(s.reports.rows) == 2 and s.report_file("r2", "docx").read_text() == "two"


def test_nothing_is_saved_when_the_case_cannot_be_signed(study, monkeypatch):
    """The disk is full just as the seal is written. The decision is taken out again, so it can be made again."""
    s = Session(study, models(), by="Ana")
    s.reveal("c8")
    real = files.add_row
    monkeypatch.setattr(files, "add_row", lambda path, row: _full() if path.name == "signed.jsonl" else real(path, row))
    with pytest.raises(CaseError, match="nothing was saved, because the disk could not be written .No space left"):
        s.decide("c8", "accept")
    assert not Case.latest(study.id, "c8", MARKERS).signed and store.load_decisions(study.id, study.dir.parent) == {}
    monkeypatch.setattr(files, "add_row", real)
    done = s.decide("c8", "accept")
    assert done.signed and done.broken_at() is None and Case.damaged(study.id) == [] and view.out_of_step(study) == {}


@pytest.mark.parametrize("where", ["freeze", "seal"])
def test_nobody_comes_between_the_freeze_the_signature_and_its_seal(study, monkeypatch, where):
    """An agent that is still writing waits, and then finds the case signed. Nobody reads a decision that has no seal yet."""
    s, got = Session(study, models(), by="Ana"), []
    c, freeze, seal = s.case("c8"), session.freeze, files.add_row

    def meanwhile(what):
        def other():
            try:
                got.append(what())
            except CaseError as e:
                got.append(str(e))
        t = threading.Thread(target=other)
        t.start()
        t.join(0.3)
        assert t.is_alive(), got                                     # it waits
        waiting.append(t)

    waiting = []
    if where == "freeze":
        monkeypatch.setattr(session, "freeze", lambda *a: (freeze(*a), meanwhile(lambda: c.append("note", "code", {"text": "late"}, now())))[0])
    else:
        monkeypatch.setattr(files, "add_row", lambda path, row: (
            meanwhile(Case(c.path).broken_at) if path.name == "signed.jsonl" else None, seal(path, row))[1])
    assert s.decide("c8", "defer", basis="a stain").broken_at() is None
    waiting[0].join(10)
    assert got == ["this case is signed; open a new one that continues it" if where == "freeze" else None]


def test_a_case_is_not_said_to_be_changed_because_somebody_signs_it_as_it_is_read(study, monkeypatch):
    c, seals, other = Session(study, models(), by="Ana").case("c8"), Case._seals, []

    def meanwhile(folder):
        if not other:
            other.append(threading.Thread(target=Case(c.path).sign, kwargs=dict(
                person="Ben", action="defer", label="", basis="a stain", at=now(), facts={}, verdict={})))
            other[0].start()
            other[0].join(0.3)
        return seals(folder)
    monkeypatch.setattr(Case, "_seals", staticmethod(meanwhile))
    assert Case(c.path).broken_at() is None
    other[0].join(10)
    assert Case(c.path).signed and Case(c.path).broken_at() is None


@pytest.mark.req("UI-5.4-01")
@pytest.mark.parametrize("harm", ["changed", "cut", "deleted", "another computer"])
def test_the_call_shown_is_the_signed_one_whatever_became_of_its_note(study, harm, monkeypatch, tmp_path):
    Session(study, models(), by="Ana").decide("c3", "override", label="B cells", basis="our stain")
    [note] = memory.read_notes()
    path = memory.corrections_dir() / f"{note.id}.json"
    if harm == "changed":
        path.write_text(path.read_text("utf-8").replace("B cells", "T cells"), "utf-8")
    elif harm == "cut":
        path.write_text(path.read_text("utf-8")[:200], "utf-8")
    elif harm == "deleted":
        path.unlink()
    else:
        monkeypatch.setenv("PANOSCOPE_CONTEXT_DIR", str(tmp_path / "another"))
    with cfg.use_study(study):
        [row] = [v for v in da.composed_verdicts() if v.cluster == "c3"]
        assert {row.cell_type, da.display_verdict_for("c3").cell_type, da.display_cell_type("c3"), compose.override_call("c3")} == {"B cells"}
        [part] = [x for x in report.build_report_from_sources().sections if x.cluster == "c3"]
        assert part.cell_type == "B cells" and "B cells" in da.verdict_csv() and "Macrophages" not in str(da.holistic())
    said = view.out_of_step(study)
    assert list(said) == {"changed": ["c3"], "cut": [path.name]}.get(harm, [])
    assert harm != "changed" or "the lab note behind its call gives another cell type now" in said["c3"]


@pytest.mark.req("UI-5.4-01")
def test_a_decision_that_is_not_the_signed_one_is_named(study):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "override", label="B cells", basis="our stain")
    s.decide("c2", "defer", basis="a stain")
    signed = store.load_decisions(study.id, study.dir.parent)
    for change in ({"label": "Mast_Cells"}, {"by": "Bob"}, {"exclude": True}):
        store.save_decisions(signed | {"c8": signed["c8"] | change}, study.id, study.dir.parent)
        assert list(view.out_of_step(study)) == ["c8"] and "is not the one that was signed" in view.out_of_step(study)["c8"]
    store.save_decisions({"c8": signed["c8"]}, study.id, study.dir.parent)
    assert "c2: its signed decision" in view.out_of_step(study)["c2"]
    s.decide("c2", "defer", basis="a stain")
    assert view.out_of_step(study) == {}
    s.reopen("c8")
    assert view.out_of_step(study) == {}
    store.save_decisions(signed, study.id, study.dir.parent)
    assert "was taken back, but it is still in use" in view.out_of_step(study)["c8"]


def test_a_decision_with_no_case_and_a_case_with_no_cluster_of_its_own_are_left_alone(study):
    """Decisions of version 2 were kept without a case, and what is signed about a pair of clusters is no cluster's call."""
    decisions.defer("c3", by="Ana", at=now(), dataset_id=study.id, root=study.dir.parent)
    Session(study, models(), by="Ana").decide("c5+c6", "defer", basis="a stain")
    assert view.out_of_step(study) == {}


@pytest.mark.parametrize("harm", ["deleted", "cut"])
def test_a_signed_case_that_is_gone_or_cut_is_named_and_blocks_nothing(study, harm):
    s = Session(study, models(), by="Ana")
    first = s.decide("c8", "defer", basis="a stain")
    if harm == "deleted":
        first.path.unlink()
        said = f"The signed case {first.id} is missing"
    else:
        first.path.write_bytes(first.path.read_bytes()[:-300])
        said = f"Entry {len(Case(first.path).entries)} of case {first.id} was changed or taken out"
    s = Session(study, models(), by="Ana")
    [line] = Case.damaged(study.id)
    assert line.startswith(said)
    assert f"the case it was signed in ({first.id}) can no longer be relied on" in view.out_of_step(study)["c8"]      # no report goes out
    assert "can no longer be relied on, so the confidence at the time is missing here" in _told(study)
    assert "No case was signed with this decision" not in _told(study)
    if harm == "cut":                                                # the person looks at one thing and never signs another
        with pytest.raises(CaseError, match="A new case was opened in its place"):
            s.decide("c8", "defer", basis="a stain")
    again = s.decide("c8", "defer", basis="a stain")
    assert again.id != first.id and again.signed and again.broken_at() is None and Case.damaged(study.id) == [line]
    assert view.out_of_step(study) == {}


def test_what_a_changed_case_says_is_never_printed_as_the_decision(study):
    c = Session(study, models(), by="Ana").decide("c3", "override", label="B cells", basis="our stain")
    text = c.path.read_text("utf-8")
    assert text.count('"label": "B cells"') == 1
    c.path.write_text(text.replace('"label": "B cells"', '"label": "Fat cells"'), "utf-8")
    told = _told(study)
    assert "Warning: entry 1 of case" in told and "Ana gave their own answer on" in told and "Fat cells" not in told


def test_a_decision_without_its_seal_does_not_count_and_nobody_is_said_to_have_changed_it(study):
    c = Session(study, models(), by="Ana").decide("c8", "defer", basis="a stain")
    (cases_dir(study.id) / "signed.jsonl").write_text("")
    said = f"The decision in case {c.id} has no seal, so it does not count. The app may have stopped while it was being signed"
    assert c.broken_at() == len(c.entries) - 1 and recheck(c, study) == Case.damaged(study.id) == [said]
    assert "An earlier decision" not in _told(study)                  # it was never one
    assert f"Warning: t{said[1:]}." in _told(study) and "was changed" not in _told(study)
    assert "Reopen it and decide again" in view.out_of_step(study)["c8"]
    _decisions(study).unlink()                                        # it stopped before the list was written, as it does
    assert view.out_of_step(study) == {}
    text = c.path.read_text("utf-8")                                  # the same case, but now somebody did change it
    c.path.write_text(text.replace('"a stain"', '"a guess"'), "utf-8")
    assert "was changed or taken out after it was written" in c.fault()


def test_a_reopening_that_stops_halfway_is_told_as_what_it_is(study, monkeypatch):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "override", label="B cells", basis="our stain")
    with monkeypatch.context() as m:
        m.setattr(files.os, "replace", _full)
        with pytest.raises(CaseError, match="No space left on device.. Make room, then reopen it again"):
            s.reopen("c8", why="the stain was read wrongly")
    assert view.out_of_step(study) == {"c8": "c8: its decision was taken back, but it is still in use. Reopen it again."}
    assert "the stain was read wrongly" in Case.latest(study.id, "c8", MARKERS).of("note")[0].data["text"]
    s.reopen("c8", why="the stain was read wrongly")
    assert view.out_of_step(study) == {} and decisions.current(study.id, study.dir.parent) == {}
    with pytest.raises(CaseError, match="c5 has no decision to reopen"):
        s.reopen("c5")
    assert Case.latest(study.id, "c5", MARKERS) is None


# --------------------------------------------------------------------- reports that went out
def test_a_reported_decision_is_not_replaced_without_a_word(study):
    s = Session(study, models(), by="Ana")
    s.reveal("c8")
    s.decide("c8", "accept")
    s.record_report("v1")
    with pytest.raises(CaseError, match="report r1 went out with the decision this replaces, so say why"):
        s.decide("c8", "accept")
    done = s.decide("c8", "override", label="B cells", basis="our stain")
    assert [e.data["after_report"] for e in done.of("note")] == ["r1"]


def test_the_reason_for_deciding_again_is_kept_as_that_and_not_as_what_the_call_rests_on(study):
    s = Session(study, models(), by="Ana")
    s.reveal("c8")
    s.decide("c8", "accept")
    assert s.unexplained("c8") == ""
    s.record_report("v1")
    _decisions(study).unlink()                                        # an older copy of the list was put back
    assert s.unexplained("c8") == "r1"
    done = s.decide("c8", "accept", why="The list of decisions was lost.")
    assert [e.data["text"] for e in done.of("note")] == ["This replaces the decision in report r1. The list of decisions was lost."]
    assert done.decision["basis"] == "" and memory.read_notes() == [] and view.out_of_step(study) == {}
    s.record_report("v2")
    s.reopen("c8", why="The stain was read wrongly.")
    assert s.unexplained("c8") == ""                                  # it was said on reopening


def test_a_later_decision_on_another_question_does_not_hide_the_report(study, monkeypatch):
    clock = iter(f"2026-12-25T10:{m:02d}:00+00:00" for m in range(60))
    monkeypatch.setattr("panoscope.cases.session.now", lambda: next(clock))
    s = Session(study, models(), by="Ana")
    s.decide("c8", "defer", basis="a stain")
    s.record_report("v1")
    s.decide("c8", "override", label="edge", basis="the map", analysis="spatial-domains")
    assert s.reported("c8") == "r1"
    with pytest.raises(CaseError, match="say why it is reopened"):
        s.reopen("c8")


def test_a_call_put_off_unseen_was_still_hidden(study):
    s = Session(study, models(), by="Ana")
    s.decide("c3", "defer")
    s.reopen("c3")
    assert "Nobody is recorded as asking" not in _told(study)
    s.reveal("c3")
    s.decide("c3", "accept", basis="our stain")
    assert "The supplied call was first shown on" in _told(study) and "has not been hidden since" not in _told(study)


def test_repeating_a_case_names_no_call_that_nobody_asked_to_see(study):
    c = Session(study, models(), by="Ana").decide("c9", "defer")
    path = study.inputs / "markers_top.csv"
    path.write_text(path.read_text("utf-8").replace("CPA3,c9,", "CPA4,c9,"), "utf-8")
    out = "\n".join(recheck(c, study))
    assert "nobody has asked to see that call" in out and "Mast" not in out and "Medium" not in out


def test_a_signed_case_repeats_the_same_and_gives_no_other_hidden_call_away(study):
    """It cites a lab note, and the call of c9, which an Investigator may cite and nobody has asked to see."""
    n = _note(Session(study, models(), by="Ana"), "TCL1A is reliable in this assay")
    s = Session(study, models(), by="Ana")                            # the app was started again
    s.case("c8").explain("B cells", False, "It would.", ["TCL1A@c8", f"note:{n.id}", "label@c9", "band@c9", "markers:Mast_Cells@c9"],
                         "investigator", now())
    s.reveal("c8")
    before = case_panel.case_html(s.case("c8"), s.desk("case_lead", unit="c8").book, "c8")
    c = s.decide("c8", "accept")
    assert "Mast" in c.decision["facts"]["label@c9"] and recheck(c, study) == []
    seen = case_panel.case_html(c, s.desk("case_lead", unit="c8").book, "c8")
    assert "as signed" in seen and "as signed" not in before
    for page in (before, seen):
        assert "TCL1A is reliable" in page and view.held_back({"c9"}) in page and "Mast" not in page and "Medium" not in page

    markers, key = study.inputs / "markers_top.csv", study.dir / "interp" / "annotation.json"
    assert markers.read_text("utf-8").count("CTSG,c9,") == 1
    markers.write_text(markers.read_text("utf-8").replace("CTSG,c9,", "CTSG,c5,"), "utf-8")             # what the page reads of c9
    clear_all_caches()
    out = "\n".join(recheck(c, Study.open(DEMO)))
    assert "something cited about c9 has changed; it may give away a call that nobody has asked to see" in out and "Mast" not in out
    key.write_text(key.read_text("utf-8").replace("Mast_Cells", "Basophils"), "utf-8")                   # and its supplied call
    clear_all_caches()
    out = "\n".join(recheck(c, Study.open(DEMO)))
    page = case_panel.case_html(c, Session(Study.open(DEMO), models(), by="Ana").desk("case_lead", unit="c8").book, "c8")
    assert out.count("something cited about c9") == 2 and "Basophils" not in out + page
    assert "The supplied label for c9" not in out + page and "Confidence in the supplied call for c9" not in out + page


# ---------------------------------------------------------------------------- lab notes
def test_a_note_that_another_disputes_is_recalled_with_the_dispute_and_stops_nothing(study):
    s = Session(study, models(), by="Ana")
    a = _note(s, "TCL1A is reliable in this assay, as seen in c8")
    assert "disagrees" not in reading.recall_knowledge(s.desk("case_lead"), about="TCL1A")
    _note(s, "TCL1A is not reliable in this assay, as seen in c8")
    assert "another note disagrees" in reading.recall_knowledge(s.desk("case_lead"), about="TCL1A")
    assert "another note disagrees" in s.book.get(f"note:{a.id}").text
    s.models = models(investigator=scripted(*investigation()), challenger=scripted(*challenge()), claim_checker=yes())
    s.start("investigate", {"unit": "c8"})
    s.wait()
    assert (s.jobs[-1].state, s.jobs[-1].why) == ("done", "")


def test_a_note_taken_back_is_no_evidence_but_the_work_that_cites_it_goes_on(study):
    s = Session(study, None, by="Ana")
    a, b = _note(s, "TCL1A is reliable in this assay, as seen in c8"), _note(s, "CD3E is reliable in this assay, as seen in c5")
    for unit, n in (("c8", a), ("c5", b)):
        s.case(unit).explain("a cell type", False, "It would.", [f"note:{n.id}"], "investigator", now())
    cites = say(fact("lab", f"note:{a.id}"))
    s.models = models(case_lead=scripted(use(("recall_knowledge", {"about": "TCL1A"})), cites, cites, cites), claim_checker=yes())
    assert "lab" in [x["kind"] for x in s.say("What does the lab know about TCL1A?", unit="c8")["shown"]]
    levels.write_from((memory.get_note(a.id),), "Ana", now(), relation="retire", supersedes=a.id)
    row = s.say("And now?", unit="c8")
    assert not any(x["kind"] == "lab" for x in row["shown"]) and "it was withdrawn" in str(row["run"]["sent_back"])
    asked = scripted(*challenge())
    s = Session(study, models(challenger=asked, claim_checker=yes()), by="Ana")                           # a new day
    s.start("challenge", {"unit": "c8"})
    s.wait()
    assert (s.jobs[-1].state, s.jobs[-1].why) == ("done", "")
    assert "It does not count here now: it was withdrawn" in sent(asked.seen[0])
    assert "It does not count here now: it was withdrawn" in conversation.fact_html(f"note:{a.id}", s.book)
    [gone, held] = [s.decide(u, "defer", basis="a stain").decision["facts"][f"note:{n.id}"] for u, n in (("c8", a), ("c5", b))]
    s.emit(dict(card="decision", cluster="c4", action="defer", label="", basis="a stain", against=[f"note:{a.id}"], analysis=MARKERS))
    assert s.confirm(s.cards()[-1]["id"]).decision["disagreement"] == [gone]          # as the card shows it
    assert "TCL1A is reliable in this assay" in gone and "it was withdrawn" in gone
    assert "CD3E is reliable in this assay" in held and "does not count" not in held


# -------------------------------------------------------------------------- runs cut short
def test_a_report_says_which_model_was_cut_short_by_the_signature(study, monkeypatch):
    s = Session(study, models(investigator=scripted(*investigation())), by="Ana")
    real, inside, go_on = tests_library.run, threading.Event(), threading.Event()

    def slow(*a, **k):
        inside.set()
        go_on.wait(20)
        return real(*a, **k)
    monkeypatch.setattr(tests_library, "run", slow)
    s.start("investigate", {"unit": "c8"})
    assert inside.wait(20)
    told = markdown(study_report(study, {j.case.id for j in s.jobs if j.active}))
    assert "Models still at work when this report was made." in told and "cut short" not in told and "No model worked" not in told
    with cfg.use_study(study):                                        # the report on the page knows it too
        assert "Models still at work" in markdown(report.build_report_from_sources().cases)
    c = s.decide("c8", "defer", basis="a stain")
    go_on.set()
    s.wait()
    assert s.jobs[-1].why == "the case was signed" and c.of("run") == [] and len(c.explanation_ids) == 3
    told = _told(study)
    assert "No model worked" not in told and "cut short" in told and "Investigator: model claude-opus-5-6" in told


def test_a_test_the_app_was_closed_in_runs_when_the_work_goes_on(study, monkeypatch):
    s = Session(study, models(investigator=scripted(*investigation()), challenger=scripted(*challenge()), claim_checker=yes()))
    real, c = tests_library.run, s.case("c8")

    def closed(test, *a, **k):
        if test == "panel_capability":
            raise KeyboardInterrupt
        return real(test, *a, **k)
    monkeypatch.setattr(tests_library, "run", closed)
    with pytest.raises(KeyboardInterrupt):
        flow.run(s.graph, flow.Work(c, lambda role: s.desk(role, c), s.models, s.guard, s.ledger, s.emit))
    monkeypatch.setattr(tests_library, "run", real)
    again = Session(study, models())
    [left] = again.interrupted()
    again.resume(left)
    again.wait()
    assert left.objections()[0].data["state"] == "stands" and "panel_capability" in {t.data["test"] for t in left.of("test")}
    assert not any("could not run" in n.data.get("text", "") for n in left.of("note"))


def test_every_row_is_read_back_as_it_was_written(tmp_path):
    path = tmp_path / "rows.jsonl"
    for x in ("a", "b\u2028c", "é"):
        files.add_row(path, {"x": x})
    assert [r["x"] for r in files.rows(path)] == ["a", "b\u2028c", "é"]
    path.write_bytes(path.read_bytes().rstrip(b"\n"))               # an editor that takes the last line break away
    assert len(files.rows(path)) == 3
    files.add_row(path, {"x": "d"})
    assert [r["x"] for r in files.rows(path)] == ["a", "b\u2028c", "é", "d"]
    path.write_bytes(b'{"x": "a')
    assert files.rows(path) == []
    files.add_row(path, {"x": "e"})
    assert path.read_text("utf-8") == '{"x": "e"}\n'
