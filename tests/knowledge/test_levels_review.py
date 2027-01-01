"""Promotion and consolidation: a person decides, originals never change (§4, §6)."""
from __future__ import annotations

from pathlib import Path

import pytest

from panoscope.agent import memory
from panoscope.agent.types import Citation
from panoscope.knowledge import track
from panoscope.knowledge.applies import Verdict
from panoscope.knowledge.levels import NotPromotable, define_project, leave_project, promote, projects, trace
from panoscope.knowledge.packs import withdraw
from panoscope.knowledge.recall import recall
from panoscope.knowledge.review import accept, propose, reject
from tests.knowledge.conftest import AT


def _files():
    return {p.name: p.read_bytes() for p in memory.corrections_dir().glob("*.json")}


def _kinds(**kw):
    return {p.kind: p for p in propose(**kw)}


def _use(n, s, outcome="upheld"):
    track.log_use(n.id, s, "c1", shown_before_call=False, outcome=outcome, at=AT, by="Ana")


@pytest.mark.req("ARCH-10.6-01")
def test_the_projects_git_keeps_out_what_a_lab_wrote():
    """A note names its author and a case holds unpublished results, so neither goes where the code goes."""
    rules = (Path(__file__).parents[2] / ".gitignore").read_text().splitlines()
    assert {"context/corrections/", "context/decisions/", "context/cases/", "context/profile.json"} <= set(rules)


@pytest.mark.req("ARCH-10.6-01")
def test_a_cluster_note_is_refused_until_restated(study, note):
    n = note("c8 is CAF by PDGFRB", scope="cluster", cluster="c8", genes=("PDGFRB",), subject_cell_type="CAF")
    before = _files()
    for text in (None, "c8 is CAF", "cluster 8 is CAF", "C8 is CAF", "it is a doublet"):
        with pytest.raises(NotPromotable):
            promote(n.id, "lab", "Ana", AT, {}, text)
    up = promote(n.id, "lab", "Ana", AT, {}, "PDGFRB marks CAF in dense stroma")
    assert (up.level, up.scope, up.scope_ref.cluster) == ("lab", "lab", None)
    assert up.subject_markers == ("PDGFRB",) and up.origin == n.id and trace(up.id) == (n.id,)
    assert before.items() <= _files().items()
    assert promote(up.id, "shared", "Ana", AT, {}).origin == n.id


def test_lab_level_needs_conditions_a_name_and_reviewed_conflicts(study, note):
    study("bare", tissue=None)
    a = note("KRT7 is reliable in luminal cells", scope="dataset", genes=("KRT7",))
    b = note("KRT7 is not reliable in luminal cells", genes=("KRT7",))
    with pytest.raises(NotPromotable, match="conditions"):
        promote(a.id, "lab", "Ana", AT, None)
    for who in ("", "  ", "you@example.com"):
        with pytest.raises(ValueError, match="named person"):
            promote(a.id, "lab", who, AT, {})
    with pytest.raises(NotPromotable, match=b.id):
        promote(a.id, "lab", "Ana", AT, {})
    assert promote(a.id, "lab", "Ana", AT, {}, acknowledged_conflicts=[b.id]).level == "lab"
    c = note("POSTN bleeds", study="bare", scope="dataset")
    with pytest.raises(NotPromotable, match="tissue"):
        promote(c.id, "lab", "Ana", AT, {})
    up = promote(c.id, "lab", "Ana", AT, {"tissue": "human breast"})
    assert up.conditions.tissue.provenance == "stated"
    for to in ("study", "lab", "everywhere"):
        with pytest.raises(NotPromotable):
            promote(up.id, to, "Ana", AT, {})
    with pytest.raises(NotPromotable, match="only a lab-level"):
        promote(c.id, "shared", "Ana", AT, {})


def test_a_project_is_a_named_group_and_a_broken_file_shares_nothing(study, note):
    n = note("POSTN bleeds", scope="dataset")
    with pytest.raises(NotPromotable, match="project"):
        promote(n.id, "project", "Ana", AT, {})
    define_project("Stroma", ["breast_a", "breast_b"])
    assert promote(n.id, "project", "Ana", AT, {}).project == "Stroma"
    (track.folder() / "projects.json").write_text("[1,")
    study("breast_b")
    assert projects() == {} and recall("breast_b").items == ()
    for change in (lambda: define_project("Immune", ["breast_c"]), lambda: leave_project("Stroma", "breast_a")):
        with pytest.raises(ValueError, match="projects.json cannot be read"):
            change()
    assert (track.folder() / "projects.json").read_text() == "[1,"                      # nothing writes over it


def test_a_project_grows_by_its_name_and_a_study_leaves_it_only_when_somebody_says_so(study):
    define_project("Stroma", ["breast_a", "breast_b"], by="Ana")
    define_project("Stroma", ["breast_c"], by="Ana")
    assert projects() == {"Stroma": ("breast_a", "breast_b", "breast_c")}
    leave_project("Stroma", "breast_b", by="Ana")
    assert projects() == {"Stroma": ("breast_a", "breast_c")}
    assert [(d["kind"], d["actor"], d["detail"]) for d in memory.read_decisions()] == [
        ("project_add", "Ana", "Stroma: breast_a, breast_b"), ("project_add", "Ana", "Stroma: breast_c"),
        ("project_leave", "Ana", "Stroma: breast_b")]


def test_papers_stay_with_the_words_that_they_were_checked_for(study, note):
    paper = Citation(pmid="10000001", title="t", authors="a", year=2020, journal="j", stance="agree")
    n = note("POSTN bleeds in dense stroma", scope="dataset", literature_search=lambda q: [paper])
    same, new = (promote(n.id, "lab", "Bo", AT, {}, words) for words in (None, "KRT7 is patchy in ducts"))
    assert [c.pmid for c in same.tension.agree] == ["10000001"]
    assert not new.tension.agree and new.tension.looked_up_at == ""       # nobody has looked for these words
    said = {i.claim_id: i.said_by for i in recall("breast_a").items}
    assert said[new.id] == "Your lab, Bo, noted in this study, from a note by Ana"


@pytest.mark.req("ARCH-10.5-02")
@pytest.mark.req("ARCH-10.6-01")
def test_link_traces_back_and_leaves_the_originals(study, note):
    a, b = note("POSTN bleeds in dense stroma"), note("POSTN bleeds in stroma")
    before = _files()
    p = _kinds()["link"]
    assert set(p.sources) == {a.id, b.id} and dict(p.originals)[b.id] == b.claim
    assert _files() == before                                    # proposing writes nothing
    new = accept(p, "Ana", AT, "POSTN signal bleeds in dense stroma")
    assert set(trace(new.id)) == {a.id, b.id} and before.items() <= _files().items()
    assert [i.claim_id for i in recall("breast_a").items] == [new.id]
    assert "link" not in _kinds()
    with pytest.raises(ValueError, match="already decided"):
        accept(p, "Ana", AT)


def test_when_one_of_two_joined_notes_is_taken_back_the_other_stands_again(study, note):
    """The joined note stops then. The pages went on with the other one, while Lab notes and the agents were told of none."""
    a, b = note("POSTN bleeds in dense stroma"), note("POSTN bleeds in stroma")
    new = accept(_kinds()["link"], "Ben", AT, "POSTN signal bleeds in dense stroma")
    withdraw(a.id, "Ana", AT, "a second stain shows otherwise")
    assert {i.claim_id: i.usable for i in recall("breast_a").items} == {a.id: False, b.id: True, new.id: False}
    assert [n.id for n in memory.apply_notes("c1", dataset="breast_a")] == [b.id]


@pytest.mark.req("ARCH-10.5-02")
def test_generalise_needs_a_persons_words(study, note):
    kw = dict(scope="cluster", genes=("POSTN",))
    a = note("POSTN in c2 is bleed from dense stroma", cluster="c2", **kw)
    b = note("POSTN in c5 is bleed from dense stroma", cluster="c5", **kw)
    p = _kinds()["generalise"]
    assert "c2, c5" in p.reason
    for bad in (None, "POSTN in c2 is bleed"):
        with pytest.raises(ValueError):
            accept(p, "Ana", AT, bad)
    new = accept(p, "Ana", AT, "POSTN near dense stroma is bleed")
    assert new.scope == "dataset" and not new.scope_ref.cluster and set(new.derived_from) == {a.id, b.id}


def test_narrow_adds_the_condition_that_made_the_difference(study, note):
    study("held"), study("failed", fixation="fresh frozen")
    n = note("POSTN bleeds in dense stroma")
    _use(n, "held"), _use(n, "failed", "overridden")
    p = _kinds()["narrow"]
    assert p.reason == "Held with fixation FFPE, failed with fresh frozen."
    assert recall("failed").items[0].verdict is Verdict.DIFFERS
    new = accept(p, "Ana", AT)
    got = {i.claim_id: i for i in recall("failed").items}
    assert got[new.id].verdict is Verdict.NO and "fixation" in got[new.id].reason
    assert got[n.id].verdict is Verdict.NO and memory.apply_notes(None, dataset="failed") == []
    assert [i.claim_id for i in recall("held").items if i.usable] == [new.id]


def test_conflict_keeps_both_and_a_hand_made_one_marks_them(study, note):
    a, b = note("KRT7 is reliable in ducts", genes=("KRT7",)), note("KRT7 is not reliable in ducts", genes=("KRT7",))
    rec = accept(_kinds()["conflict"], "Ana", AT)
    assert rec.relation == "conflict" and set(trace(rec.id)) == {a.id, b.id}
    assert {n.id for n in memory.apply_notes("c1", dataset="breast_a")} == {a.id, b.id}
    assert all(i.contested_with for i in recall("breast_a").items)
    assert "conflict" not in _kinds()


def test_retire_when_superseded_or_the_panel_is_gone(study, note):
    n = note("POSTN bleeds in dense stroma")
    assert "retire" not in _kinds()
    p = _kinds(panels_in_use=["another"])["retire"]
    rec = accept(p, "Ana", AT)
    assert trace(rec.id) == (n.id,) and memory.apply_notes(None, dataset="breast_a") == []
    (item,) = recall("breast_a").items
    assert item.claim_id == n.id and item.reason == "it was withdrawn"
    old = note("KRT7 is patchy", genes=("KRT7",))
    memory.supersede_note(old.id, claim="KRT7 is patchy in ducts")
    assert _kinds()["retire"].sources == (old.id,)


def test_promote_is_proposed_after_two_independent_studies(study, note):
    study("s1"), study("s2")
    n = note("POSTN bleeds in dense stroma", scope="dataset")
    _use(n, "s1")
    assert "promote" not in _kinds()
    _use(n, "s2")
    p = _kinds()["promote"]
    log = track.folder() / "reviews.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('{"key": "cut')                                    # the app stopped as it wrote this one
    reject(p, "Ana", AT, "too early")
    assert "promote" not in _kinds()
    m = note("KRT7 is patchy", scope="dataset", genes=("KRT7",))
    _use(m, "s1"), _use(m, "s2")
    assert accept(_kinds()["promote"], "Ana", AT).level == "lab"


def test_a_tampered_proposal_is_refused(study, note):
    from dataclasses import replace
    note("POSTN bleeds in dense stroma"), note("POSTN bleeds in stroma")
    p = _kinds()["link"]
    for bad in (replace(p, kind="merge"), replace(p, sources=("nope",)), replace(p, sources=())):
        with pytest.raises((ValueError, KeyError)):
            accept(bad, "Ana", AT)
    for by, at in (("", AT), ("Ana", "yesterday")):
        with pytest.raises(ValueError):
            accept(p, by, at)
