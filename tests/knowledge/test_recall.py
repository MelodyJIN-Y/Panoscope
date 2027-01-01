"""Finding: level, measured, conditions, relevance (docs/memory-design.md §9, §11)."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from panoscope.agent import memory
from panoscope.agent.types import NoteConditions
from panoscope.claims.notes import UnknownFormation, load_notes_as_claims
from panoscope.claims.store import assess
from panoscope.knowledge import applies, track
from panoscope.knowledge.applies import Verdict, conditions_for
from panoscope.knowledge.levels import define_project, draft_memory, promote, write_from
from panoscope.knowledge.recall import recall
from panoscope.types.measured import MeasuredWorld
from tests.knowledge.conftest import AT, GENES

BLEED = "POSTN bleeds in dense stroma"


def one(study, **kw):
    (item,) = recall(study, **kw).items
    return item


@pytest.mark.req("ARCH-5.3-02")
def test_breast_note_is_not_applied_in_kidney_by_any_reader(study, note):
    kidney = study("kidney", tissue="human kidney")
    n = note(BLEED)
    got = one(kidney, subject="POSTN")
    assert got.verdict is Verdict.NO and not got.usable
    assert "tissue differs (noted in human breast, this study is human kidney)" in got.reason
    assert memory.apply_notes("c1", dataset="kidney") == []
    assert memory.notes_in_study("kidney") == []
    assert not memory.note_in_scope(n, cluster=None, dataset="kidney")
    assert [x.id for x in memory.apply_notes("c1", dataset="breast_a")] == [n.id]


def test_the_claims_path_keeps_the_conditions_the_note_was_formed_under(study, note):
    from panoscope import platforms

    kidney = study("kidney", tissue="human kidney")
    note(BLEED)
    adapter = platforms.for_study(kidney)
    here = adapter.standing_conditions(kidney)
    (claim,) = load_notes_as_claims(None, here)
    assert claim.conditions.tissue.value == "human breast"
    got = assess(claim, MeasuredWorld(adapter.frames(kidney)), here, "dataset:kidney").value
    assert not got.usable and got.transfer.action == "return_blocked_with_reason"


@pytest.mark.req("ARCH-6.2-03")
def test_unknown_tissue_cannot_tell_and_the_app_withholds_it(study, note):
    study("nowhere", tissue=None)
    note(BLEED)
    got = one("nowhere")
    assert got.verdict is Verdict.CANNOT_TELL and got.reason == "tissue and species are not recorded for this study" and not got.shown
    assert memory.apply_notes("c1", dataset="nowhere") == []


def test_a_note_whose_study_is_gone_is_unknown_not_matched(study, note):
    study("breast_b")
    note(BLEED, study="deleted_study")
    assert one("breast_b").verdict is Verdict.CANNOT_TELL
    assert memory.apply_notes(None, dataset="breast_b") == []
    with pytest.raises(UnknownFormation):
        from panoscope import platforms
        s = study("breast_b")
        load_notes_as_claims(None, platforms.for_study(s).standing_conditions(s))


@pytest.mark.req("ARCH-6.2-03")
def test_same_tissue_unknown_fixation_names_fixation(study, note):
    study("breast_b", fixation=None)
    note(BLEED)
    got = one("breast_b")
    assert got.verdict is Verdict.CANNOT_TELL
    assert got.reason == "fixation is not recorded for this study"


def test_the_pages_say_where_a_note_comes_from_and_what_is_different_or_missing(study, note):
    """The pages, the report and the agents go by one rule. "Cannot tell" is shown with what is missing, or not at all."""
    study("breast_b", fixation=None, segmentation=None), study("frozen", fixation="fresh frozen"), study("same")
    n = note(BLEED)
    for where, said in (("same", "noted in breast_a"),
                        ("frozen", "noted in breast_a; fixation differs (noted in FFPE, this study is fresh frozen)"),
                        ("breast_b", "noted in breast_a; fixation and segmentation are not recorded for this study")):
        assert [x.id for x in memory.apply_notes("c1", dataset=where)] == [n.id] and one(where).shown
        assert applies.Here(where).noted_elsewhere(n) == said and one(where).usable is (where != "breast_b")
    assert applies.Here("breast_a").noted_elsewhere(n) == ""


def test_the_marker_table_says_which_method_a_note_rests_on(study, note):
    s = study("unsaid", method=None)
    (s.inputs / "markers_top.csv").write_text("gene,top_cluster,glm_coef,pearson\nPOSTN,c1,2.0,0.9\n")
    assert conditions_for(s).method.value == "jazzPanda"


def test_a_wider_note_stops_when_the_one_it_was_written_from_is_taken_back(study, note):
    """A call is taken back with its note. What was made from that note rested on the same ground."""
    study("breast_b")
    n = note(BLEED, scope="dataset")
    up = promote(n.id, "lab", "Bo", AT, {}, "POSTN bleeds")
    assert {x.id for x in memory.apply_notes("c1")} == {n.id, up.id} and one("breast_b").usable
    write_from([n], "Ana", AT, relation="retire", supersedes=n.id)
    for where in ("breast_a", "breast_b"):
        got = {i.claim_id: i for i in recall(where).items}[up.id]
        assert got.verdict is Verdict.NO and got.reason == "the note it was written from was taken back" and not got.shown
        assert memory.apply_notes("c1", dataset=where) == []


def test_the_four_verdicts_and_their_reasons(study, note):
    study("same"), study("frozen", fixation="fresh frozen"), study("mouse", tissue="human breast", species="mouse")
    study("wider", genes=(*GENES, "ACTA2")), study("lacks", genes=GENES[1:])
    note(BLEED)
    assert one("same").verdict is Verdict.APPLIES
    frozen = one("frozen")
    assert frozen.verdict is Verdict.DIFFERS and "fixation differs (noted in FFPE" in frozen.reason
    assert one("mouse").verdict is Verdict.NO and "species differs" in one("mouse").reason
    wider = one("wider")
    assert wider.verdict is Verdict.DIFFERS and "a 5-gene panel, this study is a 6-gene panel" in wider.reason
    lacks = one("lacks")
    assert lacks.verdict is Verdict.NO and "POSTN was never measured in this study" in lacks.reason


def test_a_gene_given_to_no_cluster_is_told_apart(study, note):
    import pandas as pd
    s = study("weak")
    p = s.inputs / "markers_top.csv"
    t = pd.read_csv(p)
    t.loc[t.gene == "POSTN", "top_cluster"] = "NoSig"
    t.to_csv(p, index=False)
    note(BLEED)
    assert one("weak").reason == "POSTN was measured here, but jazzPanda gave it to no cluster"


def test_a_note_about_a_gene_set_applies_where_the_set_was_tested(study, note):
    """The gene-set result says which sets were tested. Without one, nobody can tell."""
    import pandas as pd
    note("Low hypoxia is a handling artefact", genes=(), subject_gene_sets=["HALLMARK_HYPOXIA"])
    assert "does not say whether Hypoxia could be measured" in one("breast_a").reason
    for where, tested in (("same", "HALLMARK_HYPOXIA"), ("other", "HALLMARK_ANGIOGENESIS")):
        pd.DataFrame([{"cluster": "c1", "gene_set": tested, "test_statistic": 5.0, "p_value": 0.01, "p_adj_bh": 0.01, "status": "ok",
                       "n_overlap": 3, "geneset_size": 200, "genes_tested": "POSTN,PDGFRB,KRT7", "genes_selected": "POSTN,PDGFRB"}]
                     ).to_csv(study(where).inputs / "enrichment.csv", index=False)
    assert one("same").verdict is Verdict.APPLIES
    assert one("other").verdict is Verdict.NO and "Hypoxia was never measured in this study" in one("other").reason


@pytest.mark.req("ARCH-5.3-02")
def test_level_decides_who_may_see_it(study, note):
    study("breast_b"), study("breast_c")
    n = note(BLEED, scope="dataset")
    assert recall("breast_b").items == ()
    define_project("Stroma", ["breast_a", "breast_b"])
    up = promote(n.id, "project", "Ana", AT, {})
    assert one("breast_b").claim_id == up.id and recall("breast_c").items == ()
    assert [x.id for x in memory.apply_notes("c1", dataset="breast_b")] == [up.id]
    assert memory.apply_notes("c1", dataset="breast_c") == []
    assert one("breast_a").claim_id == up.id          # one judgement, listed once


def test_a_cluster_claim_saved_lab_wide_stays_home(study, note):
    study("breast_b")
    note("c8 is doublets", genes=())
    assert "cluster" in one("breast_b").reason and memory.apply_notes("c8", dataset="breast_b") == []


def test_both_sides_of_a_conflict_are_returned_and_date_decides_nothing(study, note):
    study("breast_b")
    a, b = note("KRT7 is reliable in luminal cells", genes=("KRT7",)), note("KRT7 is not reliable in luminal cells", genes=("KRT7",))
    want = {a.id: (b.id,), b.id: (a.id,)}
    got = recall("breast_b", subject="KRT7").items
    assert {i.claim_id: i.contested_with for i in got} == want
    order = [i.claim_id for i in got]
    for x, stamp in ((a, "2030-01-01T00:00:00+00:00"), (b, "2001-01-01T00:00:00+00:00")):
        memory._write_note(replace(x, created_at=stamp), None)
    assert [i.claim_id for i in recall("breast_b", subject="KRT7").items] == order


def test_different_conditions_are_not_a_conflict(study, note):
    study("kidney", tissue="human kidney")
    note("KRT7 is reliable here", genes=("KRT7",)), note("KRT7 is not reliable here", study="kidney", genes=("KRT7",))
    assert all(i.contested_with == () for i in recall("breast_a").items)


def test_a_past_label_is_hidden_on_an_undecided_cluster(study, note):
    study("breast_b", labels={"c1": {"cell_type": "Pericyte"}})
    note("PDGFRB marks CAF", genes=("PDGFRB",), subject_cell_type="CAF")
    note("PDGFRB high cells were pericytes", genes=("PDGFRB",))
    note("PDGFRB bleeds at section edges", genes=("PDGFRB",))
    got = recall("breast_b", subject="PDGFRB", undecided_units={"c5"})
    assert got.hidden == 2 and got.message == "2 past notes may bear on this. Look first, or show them now?"
    assert "CAF" not in repr(got) and "ericyte" not in repr(got)
    assert len(recall("breast_b", subject="PDGFRB", undecided_units={"c5"}, reveal=True).items) == 3


def test_an_own_note_is_hidden_only_for_the_undecided_unit(study, note):
    note("c5 is CAF", scope="cluster", cluster="c5", subject_cell_type="CAF")
    assert recall("breast_a", undecided_units={"c5"}).hidden == 1
    assert recall("breast_a", undecided_units={"c4"}).hidden == 0


def test_relevance_filters_and_ranks(study, note):
    study("breast_b")
    a = note("Stroma reads high for POSTN"); note("CD3E marks T cells", genes=("CD3E",))
    assert [i.claim_id for i in recall("breast_b", subject="POSTN").items] == [a.id]
    assert [i.claim_id for i in recall("breast_b", topic="dense stroma").items] == [a.id]
    assert recall("breast_b", topic="nothing alike").items == ()


# ---- files ------------------------------------------------------------------ #
def _old_file(n):
    path = memory.corrections_dir() / f"{n.id}.json"
    raw = json.loads(path.read_text())
    for k in ("conditions", "requires", "level", "project", "origin", "derived_from", "relation", "lab"):
        raw.pop(k)
    path.write_text(json.dumps(raw))
    return path


def test_an_older_file_loads_unchanged_and_reads_conditions_from_its_study(study, note):
    study("kidney", tissue="human kidney"), study("breast_b")
    path = _old_file(note(BLEED))
    before = path.read_bytes()
    (old,) = memory.read_notes()
    assert old.conditions is None and applies.conditions_of(old).tissue.value == "human breast"
    assert one("kidney").verdict is Verdict.NO and one("breast_b").verdict is Verdict.APPLIES
    assert path.read_bytes() == before


@pytest.mark.parametrize("edit", [
    {"conditions": []}, {"conditions": {"tissue": "human kidney"}},
    {"conditions": {"tissue": {"value": "human kidney", "provenance": "unknown"}}},
    {"conditions": {"tissue": {"value": "x", "provenance": "certain"}}},
    {"level": "global"}, {"level": "study"},
])
def test_a_tampered_file_fires_nowhere(study, note, edit):
    n = note(BLEED)
    path = memory.corrections_dir() / f"{n.id}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | edit))
    assert memory.read_notes() == [] and recall("breast_a").items == ()


def test_conditions_are_filled_at_draft_and_only_gaps_can_be_added(study):
    s = study("part", fixation=None)
    got = draft_memory("POSTN bleeds here", {"fixation": "FFPE"}, study=s)
    assert got.draft.scope == "dataset" and got.draft.subject_markers == ("POSTN",)
    assert got.draft.conditions.fixation.provenance == "inferred"
    assert got.draft.conditions.tissue.provenance == "read"
    assert memory.read_notes() == []                               # nothing saved
    saved = memory.save_draft(got.draft)
    assert memory.get_note(saved.id).conditions == got.draft.conditions
    with pytest.raises(ValueError, match="already recorded"):
        draft_memory("POSTN bleeds here", {"tissue": "human kidney"}, study=s)
    with pytest.raises(ValueError, match="question"):
        draft_memory("Does POSTN bleed here?", study=s)


def test_a_draft_raises_the_note_it_contradicts(study, note):
    study("breast_b")
    old = note("KRT7 is not reliable in luminal cells", genes=("KRT7",))
    assert [n.id for n in draft_memory("KRT7 is reliable in luminal cells", study="breast_b").conflicts] == [old.id]


def test_an_unreadable_study_knows_nothing(study):
    assert conditions_for("missing") == NoteConditions()
    study("odd", platform="Abacus")
    assert not conditions_for("odd").tissue.known


# ---- track record ------------------------------------------------------------ #
def _use(n, study, shown=False, outcome="upheld", unit="c1", **kw):
    track.log_use(n.id, study, unit, shown_before_call=shown, outcome=outcome, at=AT, by="Ana", **kw)


def test_a_claim_shown_first_is_not_independent_support(note, study):
    n = note(BLEED)
    _use(n, "s1"), _use(n, "s2", shown=True), _use(n, "s3", outcome="overridden")
    _use(n, "s4", shown=True), _use(n, "s4")                       # shown once is shown
    _use(n, "s5", shown=True, outside_experiment=True)
    _use(n, "breast_a")                                            # its own study
    rec = track.record(n.id)
    assert rec.upheld_independently == ("s1", "s5") and rec.overridden == ("s3",)
    assert str(rec) == ("Considered in 6 studies. Upheld independently in 2. Overridden in 1. "
                        "Not independent in 3.")


def test_copies_with_one_origin_count_once(note, study):
    n = note(BLEED)
    copy = promote(n.id, "shared", "Ana", AT, {})
    _use(n, "s1"), _use(copy, "s1")
    assert track.record(n.id) == track.record(copy.id)
    assert len(track.record(n.id).upheld_independently) == 1


def test_a_damaged_log_never_adds_support(note, study):
    n = note(BLEED)
    _use(n, "s1", shown=True)
    p = track.folder() / "uses.jsonl"
    row = json.loads(p.read_text())
    row.pop("shown_before_call")
    p.write_text(json.dumps(row) + "\nnot json\n[]\n" + json.dumps(row | {"outcome": "proved"}) + "\n")
    assert track.record(n.id).upheld_independently == () and len(track.uses()) == 1
    p.write_text(p.read_text() + '{"claim": "cut')                    # the app stopped as it wrote this one
    _use(n, "s2", shown=True)
    assert [u["study"] for u in track.uses()] == ["s1", "s2"]
    with pytest.raises(ValueError):
        track.log_use(n.id, "s", "c1", shown_before_call="no", outcome="upheld", at=AT, by="A")
    with pytest.raises(KeyError):
        track.log_use("../../etc/passwd", "s", "c1", shown_before_call=False, outcome="upheld", at=AT, by="A")


@pytest.mark.req("ARCH-10.5-02")
@pytest.mark.parametrize("claim, said", [
    ("ERBB2 is not expressed by tumour epithelium in our hands", "contradicted by what this study measured: ERBB2 is a marker of c1"),
    ("POSTN is absent from stroma", "contradicted by what this study measured: POSTN is a marker of c2"),
    ("KIT is absent from mast cells", "contradicted by what this study measured: the cells of c9 hold more KIT than those of c4, which it marks"),
    ("CD4 marks T cells in our hands", "in this study CD4 is a marker of c3, not of c5"),     # no contradiction: over half of c5's cells hold it
    ("KIT marks mast cells", "in this study KIT is a marker of c4, not of c9"),
    ("KIT is expressed by mast cells", ""),                                  # another cluster has it as a marker, and they hold more of it
    ("CD3D marks T cells", ""),
    ("POSTN is absent from T cells", ""),
    ("ERBB2 is not specific to tumour cells in our hands", ""),              # says nothing of whether it is there
    ("ERBB2 is usually high in tumour", ""),
    ("CLEC4C marks dendritic cells here", ""),                               # never measured, so nothing contradicts it
    ("FOXP3 marks T cells", ""),                                             # measured, and given to no cluster
])
def test_a_note_says_what_this_study_found_against_it(claim, said):
    from panoscope.agents.evidence import Book
    from panoscope.data.study import Study
    from panoscope.knowledge.conflicts import measured_otherwise
    from tests.conftest import DEMO_ID

    book = Book(Study.open(DEMO_ID))
    assert measured_otherwise(claim, book, {u: book.supplied(u) for u in book.units}) == said
    assert not measured_otherwise(claim, book, {})                           # every call hidden: nothing is given away
