"""A folder of raw data becomes a study on screen, through the real app.

The folders are invented (those of tests/convert) and the Data Converter is scripted, so no model is
called. Every name in them that could identify somebody is in ``test_load.PEOPLE``.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("anndata")
from panoscope import methods  # noqa: E402
from panoscope.agent import config as cfg  # noqa: E402
from panoscope.data.study import Study  # noqa: E402
from panoscope.ui import raw_folder  # noqa: E402
from panoscope.ui.report import _section_lines, build_report_from_sources  # noqa: E402
from tests.agents.fakes import models  # noqa: E402
from tests.convert.test_load import (  # noqa: E402
    EXPR, META, PEOPLE, clusters_table, converter, cosmx, cosmx_mapping, grid, left_in, markers, merfish, merfish_mapping, nobody_named,
    sets,
)
from tests.ui.screen import figure_values, open_app, raw_markdown, run, screen_text, widget_keys  # noqa: E402


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The biologist's own data root, still empty."""
    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("PANOSCOPE_USER", "R. Viewer")
    return tmp_path / "root"


def paste(folder: Path):
    return run(open_app("upload").text_input(key="ob_folder").input(str(folder)))


def look(folder: Path, platform: str, monkeypatch=None, agent=None):
    """The folder is typed, the platform is named, and the files are looked at once."""
    if agent is not None:
        monkeypatch.setattr(raw_folder, "Models", lambda: models(data_converter=agent))
    at = paste(folder)
    at.text_input(key="raw_platform").input(platform)
    return run(at.button(key="raw_propose").click())


def press(at, key: str):
    return run(at.button(key=key).click())


def answer(at, **given):
    """Fill in the form, each input by its own key, and load."""
    kinds = {"um_per_pixel": "number_input", "genes": "number_input", "units": "radio", "xy": "radio", "controls": "multiselect",
             "clustered": "selectbox", "donor_0": "selectbox", "donor_1": "selectbox", "packages": "text_area"}
    for name, value in given.items():
        getattr(at, kinds.get(name, "text_input"))(key=f"raw_{name}").set_value(value)
    return press(at, "raw_load")


def xenium(d: Path) -> Path:
    """Xenium-like: 100 cells, one gene and one control, and no sample named."""
    (d / "cell_feature_matrix").mkdir(parents=True)
    x, y = grid(100)
    pd.DataFrame({"cell_id": range(1, 101), "x_centroid": x, "y_centroid": y}).to_csv(d / "cells.csv.gz", index=False)
    for name, text in {
        "barcodes.tsv.gz": "".join(f"{i}\n" for i in range(1, 101)),
        "features.tsv.gz": "ENSG1\tCD3E\tGene Expression\nN1\tNegControlProbe_1\tNegative Control Probe\n",
        "matrix.mtx.gz": "%%MatrixMarket matrix coordinate integer general\n2 100 101\n"
                         + "".join(f"1 {i} 3\n" for i in range(1, 101)) + "2 1 1\n"}.items():
        with gzip.open(d / "cell_feature_matrix" / name, "wt") as f:
            f.write(text)
    return d


def test_a_raw_folder_becomes_a_study_that_builds(tmp_path, root, monkeypatch):
    agent = converter([EXPR, META], cosmx_mapping(), ask=["Is S1 one donor?"])
    monkeypatch.setattr(raw_folder, "Models", lambda: models(data_converter=agent))
    at = paste(cosmx(tmp_path / "raw"))
    assert "it is read as raw data" in screen_text(at)
    at = press(at, "raw_propose")
    assert [e.value for e in at.error] == ["Type the platform first."] and not agent.seen

    # What is sent is said first. The model is asked once: a rerun shows the same answer again.
    said = screen_text(at)
    assert "and of whoever annotated or reviewed the cells, are replaced by codes first" in said and "take it out" not in said
    at.text_input(key="raw_platform").input("CosMx")
    at = press(at, "raw_propose")
    asked = len(agent.seen)
    text = screen_text(run(run(at)))
    assert asked and len(agent.seen) == asked
    assert "The platform is stated as CosMx." in nobody_named(agent)
    assert at.number_input(key="raw_genes").label.startswith("4 genes were measured.")
    assert "CD3E, EPCAM, NEGR1, KRT8" in text and "NegPrb01, NegPrb02" in text
    assert "Could not be checked · positions fit the units" in text and "Passed · cell ids match" in text
    assert "outlines left out: no file holds them" in text and "Is Hoang Mai one donor?" in text

    # An answer that is missing is named, and nothing is written.
    at = press(at, "raw_load")
    [said] = [e.value for e in at.error]
    assert said.startswith("Nothing was loaded: ") and "the size of a pixel" in said and "which sample belongs to which donor" in said
    assert left_in(root) == []

    at = answer(at, um_per_pixel=0.12, donor_0="D1", donor_1="D2", tissue="human lung", clustered="joint",
                packages=str(sets(tmp_path / "sets", "lung")), study="lung")
    assert not at.error and "Loaded as lung." in screen_text(at)
    study = Study("lung", root)
    assert pd.read_csv(study.inputs / "samples.csv").to_dict("list") == {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["D1", "D2"]}
    assert (study.manifest["platform"], study.manifest["tissue"], study.manifest["clustering_mode"]) == ("CosMx", "human lung", "joint")
    assert json.loads((study.inputs / "conversion.json").read_text())["confirmed_by"] == "R. Viewer"

    at = press(at, "ob_build")                          # the second half of the intake, as for a results folder
    assert not at.error and at.session_state["_study"] == (str(root), "lung") and at.session_state["ob_corpus"] == "lung"
    assert len(agent.seen) == asked


def test_donors_that_the_files_name_are_shown_as_codes(tmp_path, root, monkeypatch):
    at = look(merfish(tmp_path / "raw"), "MERFISH", monkeypatch, converter(["merfish.h5ad"], merfish_mapping()))
    text = screen_text(at)
    assert "D1: D1_a, D1_b D2: D2_a, D2_b" in text and "raw_donor_0" not in widget_keys(at)
    assert "merfish.h5ad already says which cluster each cell is in." in text
    found, swapped = ("obsm/spatial/0", "obsm/spatial/1"), ("obsm/spatial/1", "obsm/spatial/0")
    assert "x is obsm/spatial/0, y is obsm/spatial/1" in text and at.radio(key="raw_xy").value == found

    # The tissue and the clustering are left open here, so the checklist asks, and names no sample either.
    at = answer(at, xy=swapped)
    after = screen_text(at)
    assert "holds 4 samples (S1, S2, S3, S4) and does not declare how they were clustered" in after
    assert not [w for w in PEOPLE if w in text + after]
    made = Study(at.session_state["raw_folder"]["study"], root)
    assert np.allclose(pd.read_csv(made.viz / "cells.csv")[["y", "x"]].to_numpy(), np.column_stack(grid(200)))

    # Nor does a build that is refused.
    def refuse(_study):
        raise ValueError("there is no table for Mickey_7_b")

    monkeypatch.setattr("panoscope.pipeline.run.run", refuse)
    at.text_input(key="ob_f_tissue").input("mouse brain")
    at.text_input(key="ob_f_clustering_mode").input("joint")
    at = press(press(at, "ob_apply"), "ob_build")
    assert [e.value for e in at.error] == ["there is no table for S2"]


def test_without_a_key_a_known_layout_loads_and_any_other_says_what_is_missing(tmp_path, root):
    other = look(cosmx(tmp_path / "raw"), "CosMx")
    text = screen_text(other)
    assert "These files do not fit yet. Nothing can be loaded from them as they are." in text
    assert "the Data Converter cannot run: no model key is set (your own ANTHROPIC_API_KEY)" in text and "raw_load" not in widget_keys(other)
    text = screen_text(press(other, "raw_again"))
    assert "No model can be used here (no model key" in text and "only Xenium folders, SpatialData stores and layouts loaded before can be read" in text

    folder = xenium(tmp_path / "run")
    at = look(folder, "Xenium")
    assert "a layout that Panoscope knows. No model was used." in screen_text(at) and "raw_clustered" not in widget_keys(at)
    clusters = tmp_path / "clusters.csv"
    pd.DataFrame({"Barcode": range(1, 101), "Cluster": 1}).to_csv(clusters, index=False)
    at = answer(at, tissue="human breast", clusters=str(clusters))
    assert "a sample or donor has no name" in at.error[0].value and left_in(root) == []
    at = answer(at, sample="block 1")
    assert not at.error
    study = Study(at.session_state["raw_folder"]["study"], root)
    assert study.manifest["samples"] == ["block 1"] and study.units == ("c1",)
    assert pd.read_csv(study.inputs / "samples.csv")["donor"].tolist() == ["D1"]

    # The page is opened again before the build: the study is still there to go on with.
    again = paste(folder)
    again = run(again.selectbox(key="raw_open").select(study.id))
    assert f"Loaded as {study.id}." in screen_text(again) and "ob_build" in widget_keys(again)


def test_a_refusal_is_one_sentence_and_nothing_is_written(tmp_path, root, monkeypatch):
    raw = cosmx(tmp_path / "raw")
    at = look(raw, "CosMx", monkeypatch, converter([EXPR, META], cosmx_mapping()))
    good = dict(genes=4, um_per_pixel=0.12, donor_0="D1", donor_1="D1", clustered="joint", clusters=str(clusters_table(tmp_path)),
                packages="", study="")
    no_column = tmp_path / "other.csv"
    no_column.write_text("a,b\n1,2\n")
    for wrong, says in [
        (dict(clusters=str(tmp_path / "none.csv")), "there is no file"),
        (dict(clusters=str(no_column)), "needs a column cell_id (or Barcode) and a column cluster; it has a, b"),
        (dict(clusters="", packages=str(tmp_path / "gone")), "there is no file"),
        (dict(genes=5), "was confirmed as 5, but the files give 4"),
        (dict(donor_0="D2", donor_1="D2"), "number the donors from D1 up"),
        (dict(study="a/b"), "not a usable study id"),
    ]:
        at = answer(at, **good | wrong)
        [said] = [e.value for e in at.error]
        assert said.startswith("Nothing was loaded: ") and says in said, said
        assert left_in(root) == [], wrong
    good["study"] = "lung"
    assert not answer(at, **good).error

    # The same name again: what is there stays, and the person can choose another name.
    before = (root / "studies" / "lung" / "manifest.json").read_bytes()
    at = look(raw, "CosMx")                                             # the layout is known now, so no model is asked
    assert "laid out as in a study that was loaded before. No model was used." in screen_text(at)
    at = answer(at, **good)
    assert "there is already a study at" in at.error[0].value
    assert (root / "studies" / "lung" / "manifest.json").read_bytes() == before
    at = answer(at, study="lung2")
    assert not at.error and "Loaded as lung2." in screen_text(at)
    assert "raw_load" in widget_keys(press(at, "raw_redo"))             # the form again, from the same look at the files


def test_a_person_can_put_the_units_and_the_controls_right(tmp_path, root, monkeypatch):
    """The model takes pixels for micrometres and two controls for genes. Code catches the first only."""
    wrong = cosmx_mapping(units="micrometre", controls=None, omitted={"outlines": "none", "controls": "none seen"})
    at = look(cosmx(tmp_path / "raw", controls=("Spike1", "Spike2")), "CosMx", monkeypatch, converter([EXPR, META], wrong))
    text = screen_text(at)
    assert "They can be loaded only if an answer below puts that right." in text and "Failed · positions fit the units" in text
    at = answer(at, units="pixel", um_per_pixel=0.12, controls=["Spike1", "Spike2"], donor_0="D1", donor_1="D2",
                clusters=str(clusters_table(tmp_path)), clustered="joint")
    assert not at.error
    study = Study(at.session_state["raw_folder"]["study"], root)
    assert list(pd.read_parquet(study.inputs / "panel.parquet")["gene"]) == ["CD3E", "EPCAM", "NEGR1", "KRT8"]
    assert np.allclose(pd.read_csv(study.viz / "cells.csv")[["x", "y"]].to_numpy(), np.column_stack(grid(200)))


def test_results_that_come_weeks_later_are_added_here_or_on_the_more_page(tmp_path, root, monkeypatch):
    at = look(cosmx(tmp_path / "raw"), "CosMx", monkeypatch, converter([EXPR, META], cosmx_mapping()))
    at = answer(at, um_per_pixel=0.12, donor_0="D1", donor_1="D2", tissue="human lung", clustered="joint", study="lung")
    assert not at.error and "It has no clusters yet, and no method result that names one" in screen_text(at)
    assert "It has no clusters yet, and no method result that names one" in press(at, "ob_build").error[0].value

    # Weeks later: the page is opened again, and no folder is typed.
    at = open_app("upload")
    at = run(at.selectbox(key="raw_open").select("lung"))
    at = press(at, "raw_redo")                                          # another study instead, and back
    assert "raw_more_packages" not in widget_keys(at)
    at = run(at.selectbox(key="raw_open").select("lung"))
    assert not at.error and {"raw_more_clusters", "raw_more_packages"} <= widget_keys(at)
    at.text_area(key="raw_more_packages").set_value(str(tmp_path / "gone"))
    assert press(at, "raw_add").error[0].value.startswith("Nothing was added: ")
    at.text_area(key="raw_more_packages").set_value(str(markers(tmp_path / "markers", "lung")))
    at = press(at, "raw_add")
    assert not at.error and "Now build lung" in screen_text(at)
    assert "raw_more_clusters" not in widget_keys(at)                   # the markers say which cluster each cell is in
    assert "not prepared for this study" in raw_markdown(open_app("markers", cluster="1", study=(str(root), "lung")))   # opened before it is built
    at = press(at, "ob_build")
    assert not at.error and at.session_state["_study"] == (str(root), "lung")

    # The markers are one result for both samples. A reader is told that nobody compared the samples.
    at = open_app("markers", cluster="1", markers="CD3E", study=(str(root), "lung"))
    text = screen_text(at)
    # No transcripts are kept, so the gene is shown where the cells lie, in both samples.
    assert len([k for k in figure_values(at) if k.startswith("pano_cells_CD3E_")]) == 2 and "expression of all" in text
    assert "a divergence between samples was not looked for here and has not been ruled out" in text and "CD3E" in text
    assert "This study keeps codes for its donors, such as D1. Do not type a patient’s name" in text       # beside the question box
    assert "agreement between the samples was not assessed" in text and not [w for w in ("concordant", "consistent across samples") if w in text]

    # The report leaves the lab, so it names no sample.
    with cfg.use_study(Study("lung", root)):
        report = "\n".join(line for _, line in _section_lines(build_report_from_sources()))
    assert "2 clusters" in report and not [w for w in PEOPLE if w in report]

    # One more result, on the More page of the open study.
    at = open_app("more", study=(str(root), "lung"))
    at.text_input(key="ar_folder").set_value(str(sets(tmp_path / "sets", "lung")))
    at = press(run(at), "ar_add")
    assert "Now build lung" in screen_text(at) and (Study("lung", root).inputs / "enrichment.csv").is_file()


@pytest.mark.req("PLAN-P1.1-01")
def test_only_a_folder_with_no_panel_and_no_result_is_raw(tmp_path):
    raw = cosmx(tmp_path / "raw")
    (raw / "notes.csv").write_bytes(b"\xff\xfe\x00 not a table")          # a file that cannot be read is no result
    assert raw_folder.is_raw(raw)
    for m in methods.METHODS.values():                                    # the columns are enough to know each method's table
        columns = sys.modules[type(m).__module__].REQUIRED_COLUMNS
        for name in ("result.csv", "samples/one/result.csv"):
            folder = tmp_path / m.name / name.replace("/", "_")
            (folder / name).parent.mkdir(parents=True)
            (folder / name).write_text(",".join(columns) + "\n")
            assert not raw_folder.is_raw(folder), (m.name, name)
    (raw / "panel.parquet").touch()
    assert not raw_folder.is_raw(raw)


def test_a_manifest_that_cannot_be_read_is_named(tmp_path, root):
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "panel.parquet").touch()
    (folder / "manifest.json").write_text("{ half")
    at = paste(folder)
    assert at.error[0].value == f"{(folder / 'manifest.json').resolve()} cannot be read. Repair it, or take it out of the folder"
    assert not left_in(root)
