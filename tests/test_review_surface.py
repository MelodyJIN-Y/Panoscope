"""Reviewing a cluster on the Markers page: the evidence first, a supplied call only when somebody asks for it,
and gene sets only once the cluster has a call. Every test works on its own copy of the studies."""
from __future__ import annotations

import csv
import re
import shutil

import pandas as pd
import pytest

from panoscope.agent import config as cfg
from panoscope.agent import memory
from panoscope.data.study import Study
from panoscope.pipeline import decisions as D
from panoscope.ui import data_access as da
from tests.conftest import DEMO_ID, clear_all_caches
from tests.journeys.flow import ask, call_it, defer, go
from tests.ui.screen import evidence_rows, open_app, plain, raw_markdown, run, screen_text


@pytest.fixture(autouse=True)
def study(app_tree, monkeypatch):
    """The demo, with a call supplied for every cluster. Ana reviews it."""
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    with cfg.use_study(Study.open(DEMO_ID)) as study:
        assert study.dir.is_relative_to(app_tree)
        yield study


@pytest.fixture
def fresh(app_tree):
    """Results that came with no labels: the small demo, without anything built on it."""
    shutil.copytree(app_tree / "demo_mini", app_tree / "fresh", symlinks=True, ignore=shutil.ignore_patterns("interp"))
    with cfg.use_study(Study.open("fresh")) as study:
        yield study


@pytest.mark.req("ARCH-6.3-04", "UI-5.3-01")
def test_a_study_with_no_labels_is_read_from_its_evidence(fresh):
    """Each candidate type comes with its own markers, and a gene off the panel is marked never measured. There is
    no call to accept. The person's own call is then assessed by the same rules, beside the empty proposal."""
    with (fresh.inputs / "markers_top.csv").open() as f:
        here = {r["gene"] for r in csv.DictReader(f) if r["top_cluster"] == "c1"}
    panel = set(pd.read_parquet(fresh.inputs / "panel.parquet")["gene"])
    listed: dict[str, list[str]] = {}
    with (fresh.inputs / "reference" / "lab_markers.csv").open() as f:
        for r in csv.DictReader(f):
            listed.setdefault(r["cell_type"], []).append(r["gene"])

    at = open_app("markers", study=(str(fresh.data_root), fresh.id))
    seen = plain(raw_markdown(at))
    for cell_type, genes in listed.items():
        marks = " ".join(f"{'●' if g in here else '◐' if g in panel else '⊘'} {g}" for g in genes)
        assert f"{cell_type} {marks}" in seen
    assert here < panel and not {g for gs in listed.values() for g in gs} <= panel
    assert "no papers collected yet, so they cannot settle anything" in seen
    run(at.toggle(key="rv_reveal_c1").set_value(True))
    assert "<h1>not yet called</h1>" in raw_markdown(at) and at.button(key="rv_accept_c1").disabled

    at = call_it(at, "c1", pick="HER2+ Breast Tumor Epithelial")
    seen = plain(raw_markdown(at))
    assert "Proposal not yet called Your call HER2+ Breast Tumor Epithelial High ⚑ verify Set by its strongest reference marker, glm_coef" in seen
    assert re.search(r"on ERBB2: Very High\. .*One step down.*: High\. Of \d+ reference markers for HER2\+ Breast Tumor Epithelial, ", seen), seen[-1500:]
    # The table once said "Supplied call, replaced: not yet called" of a cluster that came without one.
    [row] = [r for r in csv.DictReader(da.verdict_csv().splitlines()) if r["cluster"] == "c1"]
    assert (row["cell_type"], row["notes"]) == ("HER2+ Breast Tumor Epithelial", "")


def test_no_confidence_is_claimed_in_a_call_nobody_made(fresh):
    at = ask(open_app("markers", study=(str(fresh.data_root), fresh.id)), "what is c1?")
    assert "Confidence" not in screen_text(at).split("This is about c1", 1)[-1]


@pytest.mark.req("UI-5.3-01")
def test_a_supplied_call_waits_until_somebody_asks(study):
    """Until then the rail does not name it and it cannot be accepted. One tap shows that call and no other, and it
    is still shown on the next visit."""
    def rail(at, cluster: str) -> str:
        return at.button(key=f"rail_{cluster}").label

    at = open_app("markers", cluster="c1")
    assert "Tumor" not in rail(at, "c1") and 'class="pano-verdict"' not in raw_markdown(at)
    assert at.button(key="rv_accept_c1").disabled
    run(at.toggle(key="rv_reveal_c1").set_value(True))
    for visit in (at, open_app("markers", cluster="c1")):
        assert "Tumor" in rail(visit, "c1") and "Stromal" not in rail(visit, "c2")
        assert 'class="pano-verdict"' in raw_markdown(visit) and not visit.button(key="rv_accept_c1").disabled


def test_a_call_shown_from_the_conversation_is_shown_on_the_page_too(study):
    """The switch follows it once. Whoever switches it off again keeps it off."""
    def shows(at) -> tuple[bool, bool]:
        return at.toggle(key="rv_reveal_c1").value, 'class="pano-verdict"' in raw_markdown(at)

    at = open_app("markers", cluster="c1")
    assert shows(at) == (False, False)
    da.session().reveal("c1", how="asked for it in the conversation")
    assert shows(run(at)) == (True, True)
    assert shows(run(at.toggle(key="rv_reveal_c1").set_value(False))) == shows(run(at)) == (False, False)


def test_the_page_goes_back_to_what_was_tapped_when_the_table_above_it_grows(study):
    """The notes that waited for the call fill the table, and the gene sets open with it: 2,000 pixels and more, above
    the reader's place. Once for each tap, and never for a call that was shown from somewhere else."""
    def moves(at) -> int:
        return sum("frameElement" in f.proto.srcdoc for f in at.get("iframe"))

    at = open_app("markers", cluster="c3")
    assert moves(at) == 0
    assert moves(run(at.toggle(key="rv_reveal_c3").set_value(True))) == 1 and moves(run(at)) == 0
    da.session().reveal("c1", how="asked for it in the conversation")
    assert moves(go(at, "markers", "c1")) == 0
    for page, c in ((open_app("markers", cluster="c4"), "c4"), (open_app("summary", sum_active_section="c5"), "c5")):
        run(page.toggle(key=f"rv_calling_{c}").set_value(True))
        run(page.text_input(key=f"rv_free_{c}").input("Basal cells"))
        assert moves(run(page.button(key=f"rv_save_{c}").click())) == 1 and moves(run(page)) == 0
        assert moves(run(page.button(key=f"rv_reopen_{c}").click())) == 1


def test_the_note_on_a_marker_does_not_name_a_hidden_call(study):
    """'FCER1A is the alpha chain of the high-affinity IgE receptor, which human macrophages …', on c3, before anybody has asked."""
    def row(at) -> dict:
        return evidence_rows(at)["gene|g=gene:FCER1A"]

    at = open_app("markers", cluster="c3")
    n = sum("held back" in r["text"] for r in evidence_rows(at).values())
    waits = f"Held back until you ask for the supplied call: {n} notes naming it and which markers it leads you to expect."
    assert n > 20
    assert "held back" in row(at)["text"] and "href" not in row(at)["html"]          # its paper is named after the type too
    for page in (at, open_app("summary", sum_active_section="c3")):
        assert waits in screen_text(page) and "Macrophage" not in " ".join(r["text"] for r in evidence_rows(page).values())
    da.session().reveal("c3")
    assert "receptor, which human macrophages of the lung express" in row(run(at))["text"] and waits not in screen_text(at)


def test_a_table_does_not_name_a_hidden_call_that_the_reference_data_lack(study, app_tree):
    """The line under the table says why no marker is listed. The heading above it says each name once."""
    marks = app_tree / DEMO_ID / "inputs" / "reference" / "lab_markers.csv"
    rows = marks.read_text().splitlines(keepends=True)
    marks.write_text("".join(r for r in rows if "macrophage" not in r.lower()))
    (app_tree / DEMO_ID / "manifest.json").touch()                                    # as a rebuild does
    clear_all_caches()
    at = open_app("markers", cluster="c3")
    assert "which genes should be here depends on the supplied call" in screen_text(at) and "Macrophage" not in screen_text(at)
    assert "glm_coef" in screen_text(at) and "glm_coef glm_coef" not in screen_text(at)


@pytest.mark.req("PLAN-P4.4-01")
def test_gene_sets_open_on_a_call_and_read_it(study):
    """A cluster that is open or put off stays locked, says which, and leads back to its markers. An older note that
    names a type does not unlock one that was put off. The person's own call does, and the page goes by its name."""
    s = da.session()
    s.decide("c2", "defer")
    memory.create_note(claim="c2 is Barblast", scope="cluster", basis="own_validation", cluster="c2",
                       subject_cell_type="Barblast", note_type="celltype_override", dataset=DEMO_ID,
                       literature_search=lambda _q: ())
    s.decide("c3", "override", label="Fooblast", basis="our stain")
    at = open_app("pathways", cluster="c1")
    for cluster, state in (("c1", "open"), ("c2", "deferred")):
        at = go(at, "pathways", cluster)
        assert f"Call this cluster first: {cluster} is {state}" in screen_text(at)
        run(at.button(key=f"unlock_{cluster}").click())
        assert at.session_state["active_page"] == "markers"
    seen = screen_text(go(at, "pathways", "c3"))
    assert "Call this cluster first" not in seen and re.search(r"CLUSTER 3 · [\d,]+ cells Fooblast", seen)


def test_putting_off_an_uncalled_cluster_claims_nothing_about_the_panel(fresh):
    """Nobody has proposed a call for c2, so nothing on record says that another assay is needed."""
    defer(open_app("markers", study=(str(fresh.data_root), fresh.id)), "c2")
    put_off = D.current()["c2"]
    assert "NEEDS_ASSAY" not in put_off.get("reason_codes", ())
