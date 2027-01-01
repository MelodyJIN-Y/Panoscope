"""The shell around every workflow screen: the multi-sample strip, the class-constant
banner, the DE screen (plan Stage 5: 5.22-5.24), asserted on the screen the biologist uses."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from panoscope.data.study import Study
from panoscope.pipeline import run as pipeline_run
from tests.conftest import DEMO_ID, clear_all_caches
from tests.journeys.flow import go
from tests.ui.screen import figure_values, open_app, run, screen_text, widget_keys

_FIXTURE = "synthetic_multisample_fixture"


def _sections(study, samples) -> pd.DataFrame:
    """Cells of c1 and c2 in every section, each section in its own coordinates from zero."""
    cells = pd.DataFrame([(f"{s}_{c}_{i}", c, 10.0 * (i % 5), 10.0 * (i // 5), s) for s in samples for c in ("c1", "c2") for i in range(20)],
                         columns=["cell_id", "cluster", "x", "y", "sample"])
    (study / "viz").mkdir()
    cells.to_csv(study / "viz" / "cells.csv", index=False)
    return cells


# --------------------------------------------------------------------------- #
# 5.23  Two samples: one primary view plus a context strip that is the switcher
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-13.7-01")
def test_a_two_sample_study_draws_one_sample_and_not_both_on_one_map(study_builder):
    """Each section has its own coordinates, so both on one map would lie on top of each other."""
    study = study_builder("two", samples=["s1", "s2"], clustering="joint")
    _sections(study, ["s1", "s2"])
    pipeline_run.run("two")
    clear_all_caches()
    drawn = figure_values(open_app("markers", cluster="c1", study=(str(study_builder.root), "two")))["pano_cellmap_c1"]
    assert len(drawn[-1]["x"]) == 20, f"{len(drawn[-1]['x'])} cells of c1 on one map"


def _two_sections(study_builder):
    study = study_builder("two", samples=["s1", "s2"], clustering="joint")
    cells = _sections(study, ["s1", "s2"])
    cells.loc[cells["sample"] == "s2", "x"] += 500                 # so that the two maps differ
    cells.to_csv(study / "viz" / "cells.csv", index=False)
    seen = cells.assign(ERBB2=[1.0, 0.0, 4.0, 0.0] * 10 + [9.0, 0.0, 0.0, 0.0] * 10).drop(index=[0, 20])     # these two were not exported
    seen[["cell_id", "ERBB2"]].to_parquet(study / "viz" / "expr.parquet", index=False)
    pipeline_run.run("two")
    clear_all_caches()
    return open_app("markers", cluster="c1", study=(str(study_builder.root), "two"))


@pytest.mark.req("UI-4.1-01")
def test_the_other_sample_has_a_small_picture_under_the_map(study_builder):
    at = _two_sections(study_builder)
    figures, text = figure_values(at), screen_text(at)
    assert {"pano_cellmap_c1", "pano_sample_s2_c1"} <= set(figures) and "pano_sample_s1_c1" not in figures, sorted(figures)
    assert len(figures["pano_cellmap_c1"][-1]["x"]) == len(_dots(figures["pano_sample_s2_c1"][-1])) == 20
    assert "s1 · c1 = 20 of 40 cells" in text and "s2 · c1 = 20 of 40 cells" in text
    assert "that they look alike proves nothing" in text


@pytest.mark.req("UI-4.6-01")
def test_another_sample_can_be_put_on_the_map(study_builder):
    """The small picture is the switch. It holds for this cluster only, and what is chosen in the table stays chosen."""
    at = _two_sections(study_builder)
    at.session_state["selected_markers"] = {"c1": ["ERBB2"]}
    before = figure_values(run(at))["pano_cellmap_c1"][-1]["x"]
    run(at.button(key="sample_s2_c1").click())
    figures = figure_values(at)
    assert figures["pano_cellmap_c1"][-1]["x"] == [x + 500 for x in before]
    assert {"pano_sample_s1_c1", "pano_cells_ERBB2_s1", "pano_cells_ERBB2_s2"} <= set(figures) and "pano_sample_s2_c1" not in figures
    assert at.session_state["selected_markers"] == {"c1": ["ERBB2"]}
    at.session_state["selected_cluster"] = "c2"
    assert "pano_sample_s2_c2" in figure_values(run(at))


def test_a_gene_is_shown_cell_by_cell_where_the_transcripts_cannot_be_drawn(study_builder):
    """A study that the converter made keeps cells and no transcripts, and the transcripts of two sections would lie on
    each other. The large picture and the small one have the same colours, up to the highest value in the study."""
    at = _two_sections(study_builder)
    at.session_state["selected_markers"] = {"c1": ["ERBB2"]}
    figures, text = figure_values(run(at)), screen_text(at)
    (grey, on), (grey2, on2) = figures["pano_cells_ERBB2_s1"], figures["pano_cells_ERBB2_s2"]
    assert on["zmax"] == on2["zmax"] == 3.0 and on["showscale"] and not on2["showscale"]
    assert sorted(_dots(on)) == [1.0] * 4 + [2.0] * 5 and set(_dots(on2)) == {3.0}       # the square root is for the colour only
    assert len(_dots(grey)) == 19 and len(_dots(grey2)) == 20                            # what was not exported is not a zero
    assert "s1 · 38 of 40 cells drawn" in text and "s2 · 40 of 40 cells drawn" in text
    assert "ERBB2 by cell" in text and "ERBB2 transcript detections" not in text
    assert "bin_um_global" not in widget_keys(at)


def _dots(trace) -> list[float]:
    return [v for row in trace["z"] for v in row if v is not None and v == v]


def test_the_top_bar_counts_one_sample_and_does_not_name_it(app_tree):
    """A sample can be named after the person it came from."""
    manifest = app_tree / DEMO_ID / "manifest.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"samples": ["Jane_Doe"]}))
    [bar] = [x for x in screen_text(open_app("markers", cluster="c1")).splitlines() if "280 genes" in x and "9 clusters" in x]
    assert " · 1 sample " in bar and "Jane" not in bar


@pytest.mark.parametrize("samples", ["Jane_Doe", 3])
def test_a_sample_list_that_is_no_list_is_not_counted(app_tree, samples):
    manifest = app_tree / DEMO_ID / "manifest.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"samples": samples}))
    [bar] = [x for x in screen_text(open_app("markers", cluster="c1")).splitlines() if "280 genes" in x and "9 clusters" in x]
    assert "sample" not in bar and "Jane" not in bar


def test_a_study_built_again_outside_the_app_is_read_again(app_tree):
    """In a terminal, or in another window. Everything this one keeps in memory was read before that."""
    at, study = open_app("markers", cluster="c1"), Study(id=DEMO_ID, data_root=app_tree.parent)
    assert "280 genes" in screen_text(at)
    panel = pd.read_parquet(study.inputs / "panel.parquet")
    panel[panel["gene"] != "ZEB1"].to_parquet(study.inputs / "panel.parquet")
    (study.dir / "manifest.json").write_text(json.dumps(study.manifest))
    assert "279 genes" in screen_text(run(at))


# --------------------------------------------------------------------------- #
# Another study opened in the same browser tab
# --------------------------------------------------------------------------- #
def test_nothing_said_about_one_study_is_carried_into_the_next(app_tree):
    """Its c1 is another cluster: what was typed, opened, half accepted or asked to be shown there was not about this one."""
    at = open_app("summary", study=(str(app_tree.parent), _FIXTURE), sum_active_section="c1", ln_show_hidden=True, rv_sure_c1=True)
    run(at.toggle(key="rv_calling_c1").set_value(True))
    run(at.text_input(key="rv_free_c1").input("Typed about the first study"))
    at = run(go(at, "upload").button(key="ob_analyze").click())            # on to the demo
    assert "280 genes" in screen_text(at) and "0 of 9 clusters decided." in screen_text(at)
    assert not any(k in at.session_state for k in ("ln_show_hidden", "rv_sure_c1", "rv_free_c1"))
    at.session_state["sum_active_section"] = "c1"
    assert not run(at).toggle(key="rv_calling_c1").value


# --------------------------------------------------------------------------- #
# 5.24  Class-level constants: one banner, and never "% conditional"
# --------------------------------------------------------------------------- #
def _every_page(app_tree):
    from panoscope.pipeline import decisions as D
    from panoscope.ui import data_access as da

    D.accept("c1", da.verdict_for("c1").cell_type, by="tester", at="2026-11-09T00:00:00")
    yield "markers", open_app("markers", cluster="c1")
    yield "pathways", open_app("pathways", cluster="c1")
    yield "summary", open_app("summary")


@pytest.mark.req("ARCH-7.5-03")
def test_no_page_reports_a_percent_conditional(app_tree):
    for page, at in _every_page(app_tree):
        text = screen_text(at).lower()
        assert "% conditional" not in text and "percent conditional" not in text, page


@pytest.mark.req("CORP-A8")
def test_what_every_reference_list_shares_is_said_once_as_a_banner(app_tree):
    """Known markers were established in dissociated cells, and this is fixed tissue measured in place
    (ARCH §7.5). That holds for every list on the page, so it is said once and not on each."""
    lines = screen_text(open_app("markers", cluster="c1")).splitlines()
    hits = [line for line in lines if re.search(r"dissociated|single-cell", line, re.I)]
    assert len(hits) == 1, hits


# --------------------------------------------------------------------------- #
# 5.22  A DE study opens a COMPARISON screen
# --------------------------------------------------------------------------- #
def _six_donors(study_builder, tmp_path, package):
    """Six sections of six donors, in two conditions. EPCAM is high in one donor only, and that donor has fewer cells of c2."""
    from panoscope import results
    from panoscope.pipeline import decisions
    from tests.analyses.planted import written
    from tests.ui.test_results_page import SIX

    study = study_builder("arms", samples=SIX["sample"], clustering="joint")
    cells = _sections(study, SIX["sample"])
    level = dict.fromkeys(SIX["sample"], 1.0) | {"s5": 9.0}
    cells[["cell_id"]].assign(ERBB2=1.0, EPCAM=np.log1p(cells["sample"].map(level))).to_parquet(study / "viz" / "expr.parquet", index=False)
    cells[(cells["sample"] != "s5") | (cells["cluster"] != "c2") | (cells.index % 2 == 0)].to_csv(study / "viz" / "cells.csv", index=False)
    pipeline_run.run("arms")
    folder = written(tmp_path / "result", package, "arms")
    results.sign(folder, by="A", at="2026-12-24", answers=dict.fromkeys(results.CHECKLIST, True))
    results.import_into(Study(id="arms", data_root=study_builder.root), folder)
    decisions.accept("c1", "Tumor", by="A", at="2026-12-24T08:00:00+00:00", dataset_id="arms", root=study.parent)
    clear_all_caches()
    return open_app("contrasts", cluster="c1", study=(str(study_builder.root), "arms"))


@pytest.mark.req("UI-2.7-04")
def test_contrasts_draws_the_donors_and_both_arms_beside_the_volcano(study_builder, tmp_path, monkeypatch):
    """A point for each donor, the share of its cells under it, and the gene on the tissue of both conditions in the same
    colours. One donor carries the change in EPCAM: that is what the figure is for."""
    from tests.ui.test_results_page import edger

    at = _six_donors(study_builder, tmp_path, edger(("ERBB2", 2.0, 1e-6), ("EPCAM", 2.0, 1e-5), genes=("ERBB2", "EPCAM"), kind="Tumor"))
    assert "donor by donor: ERBB2" in screen_text(at)                              # the strongest, until somebody names one
    at = run(at.text_input(key="res_find_differential-expression").input("epcam"))
    figures, text = figure_values(at), screen_text(at)
    assert "res_volcano_de_edger" in figures
    points, bars = figures["res_donors_differential-expression"]
    assert points["x"] == bars["x"] == [["control"] * 3 + ["treated"] * 3, [f"D{i}" for i in range(1, 7)]]      # by code, never by name
    assert points["y"] == pytest.approx([1, 1, 1, 1, 1, 9]) and bars["y"] == pytest.approx([0.5] * 5 + [2 / 3])
    arms = {key: traces for key, traces in figures.items() if key.startswith("pano_cells_EPCAM_")}
    assert set(arms) == {f"pano_cells_EPCAM_s{i}" for i in range(6)}
    assert len({traces[-1]["zmax"] for traces in arms.values()}) == 1              # one scale, set by the highest cell of all six
    assert "donor by donor: EPCAM" in text and "EPCAM in control" in text and "EPCAM in treated" in text
    assert "a level is the mean over those whose genes the approved tests read" in text and "at most" not in text

    monkeypatch.setattr("panoscope.cases.bench.MOST_VALUES", 200)                  # as for a large panel
    clear_all_caches()
    text = screen_text(run(at))
    n = re.search(r"those whose genes the approved tests read\. A test that needs the genes of single cells reads at most (\d+) of the (\d+) cells: an "
                  r"even share of every cluster in every sample", text)
    assert n and int(n[1]) < int(n[2]), text


def test_a_change_in_how_many_cells_there_are_is_drawn_donor_by_donor(study_builder, tmp_path):
    from tests.analyses.planted import planted
    from tests.ui.test_results_page import SIX

    at = _six_donors(study_builder, tmp_path, planted("abundance_propeller", [
        {"cell_type": "Tumor", "contrast": "treated vs control", "PropRatio": 1.1, "Tstatistic": 1.0, "P.Value": 0.4, "FDR": 0.4}],
        genes=("ERBB2", "EPCAM"), groups=SIX, contrast="treated vs control"))
    [bars] = figure_values(at)["res_donors_differential-abundance"]
    assert bars["y"] == pytest.approx([0.5] * 5 + [2 / 3]) and bars["text"] == [20] * 6
    assert "donor by donor: how many cells" in screen_text(at) and not any(k.startswith("pano_cells") for k in figure_values(at))


def test_a_change_between_donors_nobody_can_tell_apart_is_not_drawn_donor_by_donor(app_tree, tmp_path):
    """The demo has one section, and the result names six samples that are not in it."""
    from panoscope.ui import data_access as da
    from tests.ui.test_results_page import add, edger

    add(app_tree, tmp_path / "edger", edger(("EPCAM", 2.1, 1e-6), kind="Tumor"))
    da.session().reveal("c1")
    at = open_app("contrasts", cluster="c1")
    assert "this study does not say which donor and which condition each cell came from" in screen_text(at)
    assert not any(k.startswith(("res_donors", "pano_cells")) for k in figure_values(at))
