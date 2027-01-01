"""Per-cluster annotation decisions: OPEN start, the three terminal calls, the export
gate, and the second deterministic assessment on the biologist's label."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from panoscope.agent import memory
from panoscope.agent.types import NoteDraft, Tension
from panoscope.core.measure import Reading, measure
from panoscope.core.verdict import assess
from panoscope.data.study import NOT_YET_CALLED
from panoscope.pipeline import decisions as D
from panoscope.pipeline import paths, store
from panoscope.reference.graph import Edge, Graph
from panoscope.reference.view import View
from panoscope.types.measured import Coverage, Frame, MeasuredWorld
from panoscope.types.subject import EntityKind, cell_type, gene, subject

AT = "2026-11-08T10:00:00+00:00"
KW = dict(by="tester", at=AT, dataset_id="fresh")


def _view() -> View:
    def marks(g, ct):
        return Edge(subject=gene(g), predicate="marks", object=cell_type(ct),
                    source="test@1", citation="pmid:12345678", licence="CC-BY")
    return View(graph=Graph(edges=(marks("ERBB2", "Tumor"), marks("LUM", "Stromal")),
                            consulted=("test@1",)))


def _build():
    """Items for one cluster, and the proposal ("Tumor") assessed on them as built."""
    panel = Frame(EntityKind.GENE, "panel:t", frozenset({"ERBB2", "LUM", "ACTA2"}))
    world, reported = MeasuredWorld((panel,)), frozenset({"ERBB2", "LUM"})
    items = tuple(measure(Reading(subject("gene", g=gene(g)), s, "glm_coef"),
                          world, reported).value
                  for g, s in (("ERBB2", 21.4), ("LUM", 0.4), ("ACTA2", None)))
    return SimpleNamespace(evidence=SimpleNamespace(items=items),
                           verdict=assess(items, frozenset({"ERBB2"}),
                                          Coverage("replicates", 1, 4, 3)).value)


@pytest.mark.req("UI-5.2-01")
def test_every_cluster_starts_open_and_export_names_the_open_ones(tmp_path) -> None:
    for c in ("c1", "c2", "c3"):
        assert D.state(store.load_decisions("fresh", tmp_path), c) == D.OPEN
    D.accept("c1", "Tumor", root=tmp_path, **KW)
    D.defer("c3", root=tmp_path, **KW)
    got = store.load_decisions("fresh", tmp_path)
    assert D.export_refusal(("c1", "c2", "c3"), got).endswith("still OPEN: c2")
    assert D.call(got, "c1") == "Tumor" and D.call(got, "c3") is None
    assert D.export_refusal(("c1", "c3"), got) is None


def test_nothing_to_accept_without_a_proposal(tmp_path) -> None:
    with pytest.raises(ValueError, match="no proposal"):
        D.accept("c1", NOT_YET_CALLED, root=tmp_path, **KW)


def _reviewed_in_version_2(file, *clusters):
    """The marks an older version kept in the file that now holds the decisions."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"reviewed": {c: {"at": AT, "note_id": None} for c in clusters}}))
    return file


def test_override_commits_a_lab_note_and_keeps_the_sign_offs(tmp_path) -> None:
    kept = _reviewed_in_version_2(paths.review_state_json("fresh", tmp_path), "c1")
    draft = NoteDraft(claim="c2 is CAF by our IHC", scope="cluster", basis="own_validation",
                      status="firm", cluster="c2", subject_cell_type="CAF",
                      subject_markers=(), dataset="fresh",
                      tension=Tension((), (), True, "", ""))
    with pytest.raises(ValueError, match="scoped to 'c2'"):     # the note would fire on c2
        D.override("c3", draft, root=tmp_path, **KW)
    rec = D.override("c2", draft, root=tmp_path, **KW)
    note = memory.get_note(rec["note_id"])
    assert (note.author, note.subject_cell_type, note.basis) == ("tester", "CAF",
                                                                 "own_validation")
    got = store.load_decisions("fresh", tmp_path)
    assert (D.state(got, "c2"), D.call(got, "c2"), got["c2"]["scope"]) == (
        D.OVERRIDDEN, "CAF", "cluster")
    assert "c1" in json.loads(kept.read_text())["reviewed"]
    assert [e["kind"] for e in memory.read_decisions()][-1] == "decision_overridden"


@pytest.mark.req("UI-5.1-01")
def test_the_biologist_label_gets_the_same_band_function_beside_the_proposal() -> None:
    b = _build()
    a = D.assessments(b, "Stromal", _view())
    assert a.proposal is b.verdict
    assert a.biologist.driver.subject.one("g").id == "LUM"      # its own canonical driver
    assert a.biologist.band != a.proposal.band
    assert a.biologist.replicate_coverage is b.verdict.replicate_coverage  # same measurement
    assert D.assessments(b, None, _view()).biologist is None


def test_a_label_with_no_reference_node_assesses_on_an_empty_canonical_set() -> None:
    a = D.assessments(_build(), "Zeta cell", _view())
    assert a.biologist.basis == "no canonical driver" and a.biologist.verify
    assert "not in reference data" in a.reads_as


@pytest.mark.req("UI-5.3-09")
def test_expected_types_sit_beside_candidates_never_alone() -> None:
    assert D.label_space(_view(), ("Zeta cell", "tumor")) == (("Stromal", "Tumor"),
                                                              ("Zeta cell",))
    assert D.label_space(View(graph=Graph()), ("Zeta cell",)) == ((), ())


def test_a_reviewed_mark_of_an_older_version_is_never_a_call(app_tree) -> None:
    """Version 2 kept reviewed marks in the same file. Two of them and one confirmed override note, and no decision."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory
    from panoscope.ui import data_access as da

    _reviewed_in_version_2(paths.review_state_json(cfg.DATASET_ID), "c1", "c2")
    note = memory.create_note(claim="c3 is Fooblast", scope="cluster",
                              basis="own_validation", cluster="c3",
                              subject_cell_type="Fooblast", note_type="celltype_override",
                              dataset=cfg.DATASET_ID, literature_search=lambda _q: ())
    decs = da.decisions()
    # Signed off but undecided: OPEN for the rail/review (decision), Pathways
    # (effective_call) and the export gate, called or not.
    assert da.decision("c1") == {} and da.decision("c2") == {}
    assert da.effective_call("c1") is None and da.effective_call("c2") is None
    assert D.export_refusal(["c1", "c2", "c3"], decs).endswith("still OPEN: c1, c2")
    assert decs["c3"] == {"state": D.OVERRIDDEN, "label": "Fooblast", "note_id": note.id}


def test_the_bundled_demo_opens_with_every_cluster_open(app_tree) -> None:
    """The demo is a real study: its shipped labels are proposals, never decisions."""
    from panoscope.agent import config as cfg
    from panoscope.ui import data_access as da

    assert cfg.DATASET_ID == cfg.BUNDLED_DEMO_ID and len(cfg.CLUSTER_ORDER) == 9
    assert da.decisions() == {}
    assert all(da.effective_call(c) is None for c in cfg.CLUSTER_ORDER)
    assert D.export_refusal(cfg.CLUSTER_ORDER, da.decisions()).endswith(
        "still OPEN: c1, c2, c3, c4, c5, c6, c7, c8, c9")


def test_the_actor_is_this_sessions_user_never_a_placeholder(monkeypatch):
    from panoscope.agent import config as cfg

    monkeypatch.setenv("PANOSCOPE_USER", "a.biologist")
    assert cfg.actor() == "a.biologist"
    monkeypatch.delenv("PANOSCOPE_USER")
    assert cfg.actor() and "example.com" not in cfg.actor()
