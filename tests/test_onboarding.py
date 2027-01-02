"""The way in: the start page, a folder that becomes a study, going back to one, and the papers step.

The top bar states numbers, so they have to be derived, and be this study's. A stored count
(``manifest.json``) is a claim about the files, written once at build time: a manifest built
before the control-probe filter says 13 genes on a study whose panel file holds 12.

Every tree this file writes is built under ``tmp_path``; nothing is written under
``data/studies/``.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from panoscope.agent import config as cfg
from panoscope.agent.data import is_control
from panoscope.data.study import Study
from panoscope.ui import onboarding
from tests.test_corpus_build import stubbed  # noqa: F401 - the real build, with no network
from tests.ui.screen import open_app, plain, raw_markdown, run, screen_text, widget_keys

DEMO = "xenium_hbreast_sample1"
FIXTURE = "synthetic_multisample_fixture"


def _top_bar(store: Study) -> str:
    page = open_app("summary", study=(str(store.data_root), store.id))
    return next(plain(m.value) for m in page.markdown if 'pano-ctx-chip"' in m.value)


def _ground_truth(store: Study) -> tuple[int, int]:
    """(clusters, panel genes) read straight off this study's input files.

    Deliberately NOT ``cfg.CLUSTER_ORDER`` / ``da.panel_names()``: asserting the
    implementation against the expression the implementation evaluates would pin
    nothing. These are the files, read here.

    Control probes are dropped through the platform adapter's own list, because a
    panel gene count that counts them is the error ``agent/data.load_panel`` exists
    to fix -- and the fixture's ``panel.parquet`` holds exactly one such row, which
    is what makes a manifest "built before the control filter" reproducible here.
    """
    markers = pd.read_csv(store.inputs / "markers_top.csv")
    clusters = markers.loc[markers["top_cluster"] != "NoSig", "top_cluster"]
    panel = pd.read_parquet(store.inputs / "panel.parquet")["gene"].astype(str)
    return clusters.nunique(), int((~panel.map(is_control)).sum())


@pytest.mark.parametrize("study_id", [DEMO, FIXTURE])
def test_the_top_bar_carries_the_open_studys_own_numbers(study_id: str) -> None:
    store = Study.open(study_id)
    n_clusters, n_panel = _ground_truth(store)
    assert f" {n_panel} genes · {n_clusters} clusters · " in _top_bar(store)


def _study_with_manifest(tmp_path: Path, manifest_patch: dict, *, inputs=True) -> Study:
    """A copy of the fixture under ``tmp_path``, with its manifest edited.

    Copied rather than pointed at, so the edited manifest never touches the repo;
    ``Study(id=..., data_root=tmp_path)`` carries the root explicitly, so no
    environment variable and no ``layout`` cache is involved.
    """
    src = Study.open(FIXTURE)
    dst = tmp_path / "studies" / "edited"
    shutil.copytree(src.dir, dst)
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(manifest_patch)
    (dst / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if not inputs:
        shutil.rmtree(dst / "inputs")
    return Study(id="edited", data_root=tmp_path)


def test_a_stored_count_does_not_get_to_speak(tmp_path: Path) -> None:
    """THE discriminating input: the manifest disagrees with the files. The fixture's ``panel.parquet``
    really does hold 13 rows, one of them a control probe, so a run that counted rows wrote 13."""
    store = _study_with_manifest(tmp_path, {"panel_gene_count": 13, "clusters": ["c1", "c2", "c3", "c4", "c5"]})
    assert _ground_truth(store) == (3, 12)  # the files, and they differ from the claim
    bar = _top_bar(store)
    assert "12 genes · 3 clusters" in bar and "13 genes" not in bar


def test_a_number_that_cannot_be_read_is_left_out_and_never_borrowed(tmp_path: Path) -> None:
    """Without a panel file no panel size is stated, least of all the demo's 280."""
    store = _study_with_manifest(tmp_path, {})
    (store.inputs / "panel.parquet").unlink()
    bar = _top_bar(store)
    assert "genes" not in bar.split("cannot settle")[0] and "3 clusters" in bar


def test_a_study_built_before_is_one_tap_away_and_the_demo_stays_there(tmp_path, monkeypatch, app_tree) -> None:
    """Their own studies live in their home folder and the demo with the app. Either opens while the other one is open."""
    from panoscope.data import layout

    work, home = tmp_path / "work", tmp_path / "home"
    work.mkdir()
    (work / "data").symlink_to(app_tree.parent)                          # where the app is started: the demo and the test studies
    mine = _study_with_manifest(home / ".panoscope" / "data", {"tissue": "human kidney"})
    (mine.interp / "holistic.json").write_text("{}")
    for name in ("unfinished", "named"):                                 # loaded, never built
        (mine.data_root / "studies" / name).mkdir()
        (mine.data_root / "studies" / name / "manifest.json").write_text("{}")
    (mine.data_root / "studies" / "named" / "interp").mkdir()
    (mine.data_root / "studies" / "named" / "interp" / "annotation.json").write_text("{}")      # its clusters came with cell types
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(layout.ENV_DATA_ROOT, raising=False)
    layout.clear_cache()

    at = open_app("welcome")
    assert at.selectbox(key="ob_mine").options == ["edited · human kidney · Xenium"]       # not the demo, nor what the tests use
    at = run(at.button(key="ob_open").click())
    assert at.session_state["active_page"] == "summary" and "human kidney" in screen_text(at)
    at.session_state["active_page"] = "upload"
    at = run(run(at).button(key="ob_analyze").click())
    assert "280 genes" in screen_text(at) and at.session_state["_study"][1] == DEMO


def test_without_the_demo_nothing_offers_to_open_it(tmp_path, monkeypatch) -> None:
    """An installed copy does not hold it."""
    from panoscope.data import layout

    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path / "empty"))
    layout.clear_cache()
    assert "ob_mine" not in widget_keys(open_app("welcome"))
    upload = open_app("upload")
    assert "ob_analyze" not in widget_keys(upload) and "The demo study is not on this computer." in screen_text(upload)


@pytest.mark.req("ARCH-6.3-04", "PLAN-P1.1-01")
def test_a_folder_path_builds_a_study_this_session_opens_not_yet_called(tmp_path, monkeypatch) -> None:
    """Path box -> checklist -> platform and tissue -> build -> the session's study."""
    from streamlit.testing.v1 import AppTest

    import panoscope
    from panoscope.agent import loop as agent_loop
    from panoscope.data import layout
    from panoscope.ui import state

    demo = Study.open(DEMO).inputs
    folder = tmp_path / "mystudy"
    folder.mkdir()
    for name in ("markers_top.csv", "panel.parquet"):  # no labels, no manifest
        shutil.copyfile(demo / name, folder / name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(layout.ENV_DATA_ROOT, raising=False)
    layout.clear_cache()

    def no_model(*_a, **_k):
        raise RuntimeError("no model key")

    monkeypatch.setattr(agent_loop, "chat", no_model)
    monkeypatch.setattr(agent_loop, "has_model_key", lambda: False)
    from panoscope.reference import sources as ref_sources

    monkeypatch.setattr(ref_sources, "uberon_candidates",
                        lambda text: [("UBERON:0000310", "breast")])

    at = AppTest.from_file(str(Path(panoscope.__file__).parent / "app.py"), default_timeout=300)
    at.session_state["active_page"] = "upload"
    at.run()
    at.text_input(key="ob_folder").input(str(folder)).run()
    at.selectbox(key="ob_platform").select("xenium").run()
    assert "tissue" in at.code[0].value.split("BLOCKING")[1].split("Optional")[0]
    at.text_input(key="ob_f_tissue").input("human breast cancer")
    at.button(key="ob_apply").click().run()
    assert "tissue             human breast cancer  (stated" in at.code[0].value
    assert "no proposal: no model key" in "\n".join(c.value for c in at.caption)
    at.button(key="ob_uberon_find").click().run()
    at.selectbox(key="ob_uberon_pick").select(("UBERON:0000310", "breast")).run()
    at.button(key="ob_uberon_use").click().run()
    at.button(key="ob_build").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Next the papers are offered; with no key that is refused, and annotation opens anyway.
    captions = "\n".join(c.value for c in at.caption)
    assert "Papers cannot be collected here yet: no model key" in captions
    assert not [b for b in at.button if b.key == "papers_build"]
    # The primary path needs no key: write a brief for your own AI client, import its file.
    from panoscope.corpus import brief as corpus_brief
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus import exchange as corpus_exchange

    monkeypatch.setattr(corpus_brief, "write", lambda s: tmp_path / "brief")
    monkeypatch.setattr(corpus_exchange, "import_file",
                        lambda s, p, today, replace_held: (None, [f"accepted 2 statement(s) from {p.name}"]))
    monkeypatch.setattr(corpus_build, "refresh_notes", lambda s: None)
    at.button(key="papers_brief").click().run()
    assert f"Brief written to {tmp_path / 'brief'}" in at.success[0].value
    at.text_input(key="papers_file").input(str(tmp_path / "c.jsonl")).run()
    at.button(key="papers_import").click().run()
    assert "accepted 2 statement(s) from c.jsonl" in at.code[-1].value
    at.button(key="ob_corpus_skip").click().run()
    chip = next(m.value for m in at.markdown if "pano-ctx-chip\"" in m.value)
    assert "no papers collected yet, so they cannot settle anything" in chip

    at.run()  # a later rerun starts from a fresh context: only the session names the study
    root = (tmp_path / "home" / ".panoscope" / "data").resolve()
    sid = onboarding._stage(folder).id
    assert sid.startswith("mystudy-")
    assert at.session_state["active_page"] == "summary"
    assert at.session_state[state.K_STUDY] == (str(root), sid)
    built = Study(id=sid, data_root=root)
    assert built.manifest["tissue"] == "human breast cancer" and len(built.units) == 9
    assert built.manifest["stated"] == ["platform", "tissue", "tissue_id", "tissue_label"]
    assert (built.manifest["tissue_id"], built.manifest["tissue_label"]) == ("UBERON:0000310", "breast")
    said = [v if isinstance(v, str) else v[0] for v in (at.query_params["study"], at.query_params["root"])]
    assert said == [sid, str(root)]                     # newer Streamlit returns text, older a list
    assert "not yet called" in "\n".join(m.value for m in at.markdown)
    at.session_state["active_page"] = "markers"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    said = "\n".join(m.value for m in at.markdown)
    assert "Xenium · human breast cancer" in said and "c1 not yet called" in "".join(b.label for b in at.button)  # ours: the demo has calls


def test_a_table_that_the_build_will_not_read_says_so_where_it_is_listed(app_tree, tmp_path) -> None:
    """Seurat's markers were listed as recognised, and the finished study then said that it has no markers."""
    folder = tmp_path / "results"
    folder.mkdir()
    shutil.copyfile(Study.open(DEMO).inputs / "markers_top.csv", folder / "markers_top.csv")
    (folder / "all_markers.csv").write_text("gene,cluster,avg_log2FC,p_val_adj\nKRT8,c1,2.0,1e-4\n")
    said = screen_text(run(open_app("upload").text_input(key="ob_folder").input(str(folder))))
    assert "all_markers.csv: Seurat (marker-interpretation). Not used by the build, which reads jazzPanda’s table for this." in said
    assert said.count("Not used by the build") == 1                      # and never of the table that it does read


def test_a_file_that_cannot_be_read_is_listed_and_never_an_exception(app_tree, tmp_path) -> None:
    demo, folder = Study.open(DEMO).inputs, tmp_path / "results"
    folder.mkdir()
    shutil.copyfile(demo / "panel.parquet", folder / "panel.parquet")
    (folder / "notes.csv").write_bytes(b"\xff\xfe\x00 not text")
    (folder / "empty.csv").write_bytes(b"")
    longer = b"KRT8,c1,1,1,1,1,1,1,1,1\n"            # one line has too many values, far below the header
    (folder / "markers_top.csv").write_bytes((demo / "markers_top.csv").read_bytes() + longer)
    at = run(open_app("upload").text_input(key="ob_folder").input(str(folder)))
    said = screen_text(at)
    assert all(f"{f}: not recognised by any registered method" in said for f in ("notes.csv", "empty.csv"))
    assert "markers_top.csv: jazzPanda" in said
    said = screen_text(run(at.selectbox(key="ob_platform").select("xenium")))
    assert "markers_top.csv is laid out as a jazzPanda result, but it cannot be read to its end" in said


def test_a_damaged_panel_file_is_named_and_can_be_replaced(app_tree, tmp_path) -> None:
    """It used to end in a traceback on the first page that a new person sees."""
    demo, folder = Study.open(DEMO).inputs, tmp_path / "results"
    folder.mkdir()
    shutil.copyfile(demo / "markers_top.csv", folder / "markers_top.csv")
    (folder / "panel.parquet").write_bytes((demo / "panel.parquet").read_bytes()[:900])          # cut off on its way
    at = run(open_app("upload").text_input(key="ob_folder").input(str(folder)))
    [said] = [e.value for e in run(at.selectbox(key="ob_platform").select("xenium")).error]
    assert "panel.parquet could not be read" in said and said.endswith("Replace it in your folder, then open the folder again.")
    shutil.copyfile(demo / "panel.parquet", folder / "panel.parquet")
    assert not run(at).error and "BLOCKING" in at.code[0].value


@pytest.mark.parametrize("name", ["Visium HD", "Xenum"])
def test_a_platform_that_nobody_knows_is_said_and_can_be_chosen(app_tree, tmp_path, name) -> None:
    """The folder names its platform itself, so nobody was asked. The refusal stayed for good, also once the folder said it right."""
    demo, folder = Study.open(DEMO).inputs, tmp_path / "results"
    folder.mkdir()
    for name in ("markers_top.csv", "panel.parquet"):
        shutil.copyfile(demo / name, folder / name)
    (folder / "manifest.json").write_text(json.dumps({"platform": name, "tissue": "human breast"}))
    at = run(open_app("upload").text_input(key="ob_folder").input(str(folder)))
    assert not at.error and [w.value for w in at.warning] == [
        f"This study is said to come from “{name}”. Finished tables are read for RNA that was measured with CosMx, MERFISH, MERSCOPE, "
        "Xenium. If it was one of these, choose it here. If not, load the folder of raw data first, then add this result to that study."]
    run(at.selectbox(key="ob_platform").select("xenium"))
    assert not at.warning and "ob_build" in widget_keys(at)


@pytest.mark.req("ARCH-6.3-05", "ARCH-6.3-02")
def test_the_panel_file_from_10x_is_the_measured_set_once_the_biologist_says_so(app_tree, tmp_path) -> None:
    """The page asked for a panel and could not read the one that 10x supplies, with the columns Name, Ensembl ID and
    Annotation. It stayed blocked, and named a file inside the app that no biologist can make."""
    from panoscope import platforms
    from panoscope.agents.evidence import Book

    demo, folder = Study.open(DEMO).inputs, tmp_path / "results"
    folder.mkdir()
    shutil.copyfile(demo / "markers_top.csv", folder / "markers_top.csv")
    panel, left = pd.read_parquet(demo / "panel.parquet"), pd.read_csv(demo / "left_out.csv").gene[0]
    other = {"ERBB2": "HER2", "KARS": "KARS1"}                       # the list gives two genes another name than the results do
    rows = [*zip(panel.gene.replace(other), panel.ensembl_id, panel.annotation), (left, "", "Custom"), ("BLANK_0001", "", ""),
            ("QC_7", "", "Negative control")]
    (folder / "10x_panel.tsv").write_text("Name\tEnsembl ID\tAnnotation\n" + "".join("\t".join(r) + "\n" for r in rows))
    (folder / "favourites.txt").write_text("EPCAM\nKRT8\n")
    (folder / "notes.txt").write_text("cut twice\n")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    at = run(open_app("upload").text_input(key="ob_folder").input(str(folder)))
    run(at.selectbox(key="ob_platform").select("xenium"))
    said, missing = screen_text(at), at.code[0].value.split("BLOCKING")[1].split("Optional")[0]
    assert "10x_panel.tsv: not recognised by any registered method, but it lists genes" in said
    assert "nobody can tell a gene that is absent from one that was never measured" in missing and "(231)" not in missing
    assert "or the panel file from 10x, and say which file it is" in at.code[0].value and "/inputs" not in at.code[0].value
    # The two controls are no genes, a list that cannot be the panel shows it, and nothing is chosen for the biologist.
    pick = at.selectbox(key="ob_panel")
    assert pick.value is None and pick.options == [
        "10x_panel.tsv: 281 genes", "favourites.txt: 2 genes, but 278 of the genes in markers_top.csv are not among them, such as ABCC11"]
    at.text_input(key="ob_f_tissue").input("human breast cancer")
    assert "ob_build" not in widget_keys(run(at.button(key="ob_apply").click()))

    at.selectbox(key="ob_panel").select(folder / "10x_panel.tsv")
    run(at.button(key="ob_apply").click())
    line = next(x for x in at.code[0].value.splitlines() if "measured_set" in x)
    assert "[x]" in line and "10x_panel.tsv: 281 genes" in line and "(stated by the biologist)" in line
    assert at.selectbox(key="ob_panel").placeholder == "10x_panel.tsv: 281 genes"             # the question shows the answer it has
    study = onboarding._stage(folder)
    frames = {f.name.split(":")[0]: f.members for f in platforms.for_study(study).frames(study)}
    assert frames["panel"] == set(panel.gene) and study.left_out == {left}      # it was measured, and jazzPanda has no row for it
    run(at.button(key="ob_build").click())
    assert not at.error and "was left out of this analysis, although the instrument measured it" in Book(study).gene(left, "c1").text
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_the_welcome_page_gives_no_call_away_and_no_other_page_speaks_for_the_folder(app_tree) -> None:
    """Every supplied call is hidden until it is asked for, and the welcome page once printed the demo's for c2.
    The upload page once named the tissue of the open study as if the folder being added had it."""
    study = Study.open(DEMO)
    page = raw_markdown(open_app("welcome"))
    text = plain(page) + " " + plain(base64.b64decode(re.search(r"svg\+xml;base64,([^\"]+)", page)[1]).decode())
    assert "Invented example" in text and "cluster X" in text and not re.search(r"\d", text)
    calls = {m["cell_type"] for m in study.unit_labels.values()}
    genes = set(pd.read_csv(study.inputs / "markers_top.csv").gene)
    assert calls and not [w for w in (*calls, *study.units) if w in text] and not genes & set(re.findall(r"[\w.-]+", text))
    assert "several methods" in text and "jazzPanda" not in text

    upload = open_app("upload")
    said = screen_text(upload)
    assert study.tissue not in said and "Detected from your dataset" not in said and "never uploaded" not in said
    # What a person types there is kept at once, whichever button they press next.
    run(upload.text_area(key="ob_profile").input("CAF heterogeneity"))
    assert onboarding.agent_profile.load() == "CAF heterogeneity"


def test_the_papers_step_states_the_builds_own_refusal_before_offering_it(monkeypatch) -> None:
    """With a key but no tissue id, the step says why rather than offering a doomed build."""
    from panoscope.agent import loop as agent_loop
    from panoscope.ui import papers

    store = Study.open(FIXTURE)
    monkeypatch.setattr(agent_loop, "has_model_key", lambda: False)
    assert "no model key" in papers.refusal(store)
    monkeypatch.setattr(agent_loop, "has_model_key", lambda: True)
    assert "tissue_id missing" in papers.refusal(store)


@pytest.mark.req("PLAN-P1.4-01")
def test_opening_a_study_drops_the_last_studys_ui_state(monkeypatch) -> None:
    """A cluster, gene or gene set picked in the demo must not follow the biologist into their
    own study. That the conversation does not either is in tests/journeys/test_j11."""
    from types import SimpleNamespace

    from panoscope.ui import state

    ss = {state.K_SELECTED_CLUSTER: "c1", state.K_SELECTED_MARKERS: {"c1": ["KRT8"]},
          state.K_SELECTED_PATHWAYS: {"c1": ["EMT"]}, state.K_INITIALIZED: True}
    monkeypatch.setattr(state, "_ss", lambda: ss)
    monkeypatch.setattr(state, "apply_session_study", lambda: None)
    state.open_study(SimpleNamespace(data_root=Path("/r"), id="mine"))
    assert ss == {state.K_STUDY: ("/r", "mine")}


def test_a_refresh_keeps_the_study_the_url_names_and_a_bad_one_falls_back(tmp_path) -> None:
    """A fresh session reads ?study=&root=; one naming no study opens the demo."""
    from streamlit.testing.v1 import AppTest

    import panoscope
    from panoscope.ui import state

    root = Study.open(FIXTURE).data_root
    for sid, want in ((FIXTURE, (str(root), FIXTURE)), (f"../studies/{FIXTURE}", None), ("nope", None)):
        at = AppTest.from_file(str(Path(panoscope.__file__).parent / "app.py"), default_timeout=300)
        at.query_params.update(page="summary", study=sid, root=str(root))
        at.run()
        assert at.session_state[state.K_STUDY] == want, sid
        assert ("study" in at.query_params) is bool(want)


def test_staging_keeps_two_same_named_folders_apart_and_links_samples(tmp_path, monkeypatch) -> None:
    from panoscope.data import layout

    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path / "root"))
    a, b = tmp_path / "a" / "run", tmp_path / "b" / "run"
    for d in (a, b):
        (d / "samples" / "s1").mkdir(parents=True)
        (d / "samples" / "s2").mkdir()
        (d / "samples" / "s1" / "markers_top.csv").write_text("gene\n")
    (a / "reference").mkdir()
    (a / "reference" / "lab_markers.csv").write_text("cell_type,gene,tissue\nT cell,CD3E,t\n")
    sa, sb = onboarding._stage(a), onboarding._stage(b)
    lab = sa.dir / "inputs" / "reference" / "lab_markers.csv"
    assert lab.is_file() and not lab.is_symlink() and not (sb.dir / "inputs" / "reference").exists()
    assert sa.id != sb.id
    assert (sa.inputs / "samples" / "s1" / "markers_top.csv").is_file()
    assert sa.manifest["samples"] == ["s1", "s2"]


@pytest.fixture
def results_folder(tmp_path, monkeypatch):
    """A team's own folder: the fixture's results, its clusters called by ``names``, and those of the gene sets by ``sets``."""
    from panoscope.data import layout

    inputs = Study.open(FIXTURE).inputs
    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path / "root"))

    def make(name: str, names: dict[str, str], sets: dict[str, str] | None = None) -> Path:
        shutil.copytree(inputs, to := tmp_path / name, ignore=shutil.ignore_patterns("reference"))
        (to / "manifest.json").write_text('{"platform": "Xenium", "tissue": "none", "clustering_mode": "joint", "samples": ["sampleA", "sampleB"]}')
        for f in to.rglob("*.csv"):
            t = pd.read_csv(f, dtype=str, keep_default_na=False)
            col = "top_cluster" if "top_cluster" in t else "cluster"
            t.assign(**{col: t[col].replace(names if sets is None or col == "top_cluster" else sets)}).to_csv(f, index=False)
        return to
    return make


def _named(folder: Path) -> tuple[Study, list[str]]:
    """The study that the upload page makes of a folder, and what it tells the biologist."""
    from panoscope.convert.load import name_clusters

    store = onboarding._stage(folder)
    return store, name_clusters(store)


@pytest.mark.req("ARCH-6.3-06")
def test_a_folder_that_calls_its_clusters_otherwise_gives_the_same_study(results_folder) -> None:
    """jazzPanda run on the clusters of Seurat or Xenium calls one 2 and not c2, and some teams write its cell type there. No
    sentence about "cluster 2" could then be checked, and a cell type in place of the name gave the hidden call away."""
    from panoscope.agents import words as W
    from panoscope.agents.evidence import Book
    from panoscope.cases.view import hidden_now
    from panoscope.pipeline import run as pipeline_run

    def study(at: Path) -> Study:
        before = {f: f.read_bytes() for f in at.rglob("*") if f.is_file()}
        s, _ = _named(at)
        pipeline_run.run(s.id)
        assert {f: f.read_bytes() for f in at.rglob("*") if f.is_file()} == before      # their own files stay as they are
        return s

    def built(s: Study, but: str) -> dict[str, str]:
        return {str(f.relative_to(s.dir)): f.read_text().replace(s.id, "s") for f in s.interp.rglob("*.json") if but not in f.name}

    plain, own = study(results_folder("plain", {})), study(at := results_folder("own", {"c1": "1", "c2": "Cluster 2", "c3": "Tumour core"}))
    assert own.units == plain.units == ("c1", "c2", "c3") and own.cluster_names == {"1": "c1", "Cluster 2": "c2", "Tumour core": "c3"}
    assert (plain.inputs / "markers_top.csv").is_symlink() and (own.inputs / "panel.parquet").is_symlink()
    for name in ("clusters/c1", "clusters/c2", "enrichment/c1"):
        [a], [b] = ([v for k, v in built(s, "annotation").items() if name in k] or [""] for s in (plain, own))
        assert a == b, name
    assert [own.label_for(u) for u in own.units] == ["not yet called", "not yet called", "Tumour core"] and "c3" in hidden_now(own)
    assert W.units_in("What marks cluster 2?", Book(own)) == {"c2"}
    page = open_app("upload", study=(str(own.data_root), own.id))
    page = run(page.text_input(key="ob_folder").input(str(at)))
    assert "Clusters are called c and a number here: c3 is Tumour core. A name in words is kept" in screen_text(page)

    f = at / "markers_top.csv"
    f.write_text(f.read_text() + "SYNG99,c1,1,1,1,1,x\n")                    # beside "1", in one file
    with pytest.raises(ValueError, match="markers_top.csv has a cluster 1 and a cluster c1, which Panoscope cannot tell apart"):
        _named(at)


@pytest.mark.req("ARCH-6.3-08")
@pytest.mark.parametrize("later", [-3600, 9])
def test_a_table_that_was_replaced_is_read_again_whatever_its_date(results_folder, later, capsys) -> None:
    """The right table was often made before the wrong one was noticed, and Finder, mv and unzip keep its date. The page went on
    showing the numbers of the table that is no longer there."""
    from panoscope.pipeline import run as pipeline_run

    at = results_folder("own", {"c1": "1", "c2": "2", "c3": "Tumour core"})
    (at / "panel.parquet").unlink()
    (at / "genes.txt").write_text("\n".join([*pd.read_csv(at / "markers_top.csv").gene, "GENEX"]))
    own, _ = _named(at)
    onboarding._set_panel(own, at / "genes.txt", "genes.txt")
    (own.inputs / "by_hand.csv").write_text("gene\nKIT\n")                     # a person put it there
    for name in ("markers_top.csv", "samples/sampleB/markers_top.csv"):
        f, was = at / name, (at / name).stat().st_mtime
        f.write_text(re.sub(r"(?m)^SYNG01,1,[^,]+", "SYNG01,1,18.5", f.read_text()))
        os.utime(f, (was + later, was + later))
        _named(at)
        assert "SYNG01,c1,18.5" in (own.inputs / name).read_text() and own.cluster_names["1"] == "c1", name
    # What they took away is gone here too, with what an earlier build made of it: the page of the gene sets went on showing them.
    # What Panoscope or a person made in the study's own folder stays.
    pipeline_run.run(own.id)
    assert (own.interp / "enrichment" / "c1.json").is_file() and (own.interp / "records" / "characterisation").is_dir()
    assert "taken away" not in capsys.readouterr().out
    (at / "enrichment.csv").unlink()
    _named(at)
    pipeline_run.run(own.id)
    assert "an earlier build made enrichment from a table that is not here any more, or that no method here can read" in capsys.readouterr().out
    assert not [f for f in own.interp.rglob("*") if "enrichment" in str(f.relative_to(own.interp)) or f.name == "characterisation"]
    assert (own.interp / "records" / "assignment" / "c1.json").is_file() and "characterisation" not in (own.dir / "manifest.json").read_text()
    shutil.rmtree(at / "samples" / "sampleB")
    _named(at)
    assert not (own.inputs / "enrichment.csv").exists() and [d.name for d in (own.inputs / "samples").iterdir()] == ["sampleA"]
    assert all((own.inputs / n).is_file() for n in ("panel.parquet", "left_out.csv", "by_hand.csv"))
    before = {f: f.stat().st_mtime_ns for f in own.dir.rglob("*") if f.is_file()}
    assert _named(at)[1] == [] and {f: f.stat().st_mtime_ns for f in own.dir.rglob("*") if f.is_file()} == before     # nothing changed: nothing is written


@pytest.mark.req("ARCH-6.3-07")
def test_tables_that_have_no_cluster_in_common_are_not_put_together(results_folder) -> None:
    """The markers said Tumour and the gene sets 1. Each got an ID of its own, the gene sets were on no page, and the page of the
    tumour said that every scored set cleared the bar."""
    types, numbers = {"c1": "B cells", "c2": "T cells", "c3": "Tumour"}, {"c1": "1", "c2": "2", "c3": "3"}
    at = results_folder("words", types, numbers)
    (at / "de_edger.csv").unlink()
    with pytest.raises(ValueError, match="enrichment.csv has results for the clusters 1, 2, 3, and the marker table for B cells, T cells, "
                                         "Tumour. They have none in common. Call each cluster by the same name in every file, or leave this one out"):
        _named(at)
    page = open_app("upload")
    page = run(page.text_input(key="ob_folder").input(str(at)))
    assert "They have none in common" in " ".join(e.value for e in page.error) and "ob_build" not in widget_keys(page)
    # The same names in another notation are the same clusters, also when pandas wrote them as 1.0.
    own, said = _named(results_folder("floats", {k: f"{v}.0" for k, v in numbers.items()}, numbers))
    assert said == [] and own.units == ("c1", "c2", "c3") and {f.is_symlink() for f in own.inputs.glob("*.csv")} == {False}
    # Sets for a cluster without a marker are named, because no page shows them.
    at = results_folder("more", {})
    (at / "enrichment.csv").write_text((t := (at / "enrichment.csv").read_text()) + re.sub(r"\bc1\b", "c7", t.splitlines()[1]) + "\n")
    one = at / "samples" / "sampleB" / "markers_top.csv"
    one.write_text((t := one.read_text()) + re.sub(r"\bc1\b", "c8", t.splitlines()[1]) + "\n")
    assert _named(at)[1] == [f"{f} has results for {c}, to which no marker is assigned, so no page shows them."
                             for f, c in (("enrichment.csv", "c7"), ("samples/sampleB/markers_top.csv", "c8"))]


@pytest.mark.req("ARCH-6.3-07")
def test_the_teams_own_c1_is_not_taken_for_the_id_that_a_name_was_given(results_folder) -> None:
    """The files say B cells, T cells and Tumour, which became c1, c2 and c3. Gene sets that came later were about the team's own c1,
    the tumour, and stood at the B cells."""
    at = results_folder("words", {"c1": "Tumour", "c2": "T cells", "c3": "B cells"})
    sets = (at / "enrichment.csv").read_text()
    (at / "enrichment.csv").unlink()
    own, _ = _named(at)
    assert own.cluster_names == {"B cells": "c1", "T cells": "c2", "Tumour": "c3"}
    f = at / "enrichment.csv"
    f.write_text(sets.replace("Tumour", "c1").replace("T cells", "c2").replace("B cells", "c3"))
    with pytest.raises(ValueError, match="enrichment.csv is about clusters that are called c1, c2, c3. In this study these are IDs that Panoscope "
                                         "gave: c1 is B cells, c2 is T cells, c3 is Tumour. Nobody can tell whether the same clusters are meant"):
        _named(at)
    f.write_text(sets)
    assert _named(at)[1] == [] and "Tumour" not in (own.inputs / "enrichment.csv").read_text()
    _named(at)                                                               # its copy has the IDs, and is no file of the team


def test_a_results_folder_may_have_any_name(results_folder) -> None:
    """The files of a study's cases are named after it, and "my results" could not be opened once it was built."""
    from panoscope.cases.store import cases_dir

    ids = {name: _named(results_folder(name, {}))[0].id[:-9] for name in ("results_2.b", "my results", "(final) Brust März", "結果")}
    assert ids == {"results_2.b": "results_2.b", "my results": "my-results", "(final) Brust März": "final-Brust-M-rz", "結果": "study"}
    assert all(cases_dir(f"{i}-0123abcd") for i in ids.values())


def test_the_page_says_that_no_cluster_is_called_only_when_none_is(results_folder, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    for names, says in (({}, True), ({"c1": "Tumour", "c2": "T cells", "c3": "B cells"}, False)):
        page = open_app("upload")
        page = run(page.text_input(key="ob_folder").input(str(results_folder(f"r{len(names)}", names))))
        said = [c.value for c in page.caption if c.value.startswith("no proposal: no model key.")]
        assert ["Every cluster opens not yet called" in c for c in said] == [says], said


def test_user_studies_default_to_the_home_root_unless_the_env_names_one(tmp_path, monkeypatch) -> None:
    from panoscope.data import layout

    (tmp_path / "data").mkdir()  # a ./data in the cwd is not where user studies go
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(layout.ENV_DATA_ROOT, raising=False)
    layout.clear_cache()
    assert layout.user_data_root() == (tmp_path / "home" / ".panoscope" / "data").resolve()
    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path / "elsewhere"))
    assert layout.user_data_root() == (tmp_path / "elsewhere").resolve()


def test_a_conversation_is_kept_with_the_labs_own_files_and_never_in_the_study(app_tree) -> None:
    """The demo ships with the app, so what is said about it must not land in its folder."""
    from panoscope.ui import data_access as da

    for study_id in (DEMO, FIXTURE):
        with cfg.use_study(study_id):
            log = da.session().log
            assert log.rows == []                    # nor does one study start with another's
            log.add(who="biologist", text=f"about {study_id}", unit="")
        assert log.path == Path(os.environ["PANOSCOPE_CONTEXT_DIR"]) / "cases" / study_id / "conversation.jsonl"
        assert f"about {study_id}" in log.path.read_text(encoding="utf-8")
    assert not list(app_tree.rglob("conversation*"))


# --------------------------------------------------------------------------- #
# The literature step
# --------------------------------------------------------------------------- #
@pytest.fixture
def literature(app_tree, stubbed, monkeypatch):  # noqa: F811
    """The step for the demo, with a key and a scripted reader. Returns what each build was asked."""
    from panoscope.corpus import build as B
    from panoscope.ui import papers
    from tests.test_corpus_read import MARK, Stub

    monkeypatch.setattr(papers, "_JOBS", {})
    monkeypatch.setattr(papers.agent_loop, "has_model_key", lambda: True)
    monkeypatch.setattr(B, "model_client", lambda: None)
    monkeypatch.setattr(B, "model_reader", lambda receipt, client: Stub([MARK]))
    asked, real = [], B.build
    monkeypatch.setattr(B, "build", lambda *a, **kw: asked.append(kw) or real(*a, **kw))
    return asked


def _ended(at):
    """Wait until the build's thread has ended, and look at the page again."""
    from panoscope.ui.papers import _JOBS

    until = time.monotonic() + 30
    while not _JOBS[DEMO]["done"]:
        assert time.monotonic() < until, _JOBS[DEMO]
        time.sleep(0.02)
    return run(at)


def _press_build(at):
    return _ended(run(at.button(key="papers_build").click()))


@pytest.mark.req("PLAN-P3.1-01")
def test_a_build_that_stops_at_its_limit_says_so_and_can_be_continued(literature) -> None:
    at = open_app("upload", ob_corpus=DEMO)
    assert "1 genes in full" in screen_text(at) and "US\\$0.00 has been spent so far." in screen_text(at)
    assert at.number_input(key="papers_limit").value == 5.0
    at.number_input(key="papers_limit").set_value(0.0)
    at.selectbox(key="papers_depth").select("full")
    at = _press_build(at)
    assert (literature[0]["limit_usd"], literature[0]["depth"], literature[0]["resume"]) == (0.0, "full", True)
    [said] = [w.value for w in at.warning]
    assert said.startswith("Stopped before the end. version ") and "; stopped at the spending limit: " in said
    assert said.endswith("Raise the limit and resume. What was read is kept.")
    assert "0 call(s) to" in screen_text(at)

    at.number_input(key="papers_limit").set_value(5.0)        # offered again, and it goes on
    at = _press_build(at)
    assert not at.warning and at.success[0].value.startswith("Build finished. version ")
    assert "2 call(s) to" in screen_text(at) and "papers_build" in widget_keys(at)


def test_a_running_build_is_shown_and_a_failed_one_is_offered_again(literature, monkeypatch) -> None:
    from panoscope.corpus import build as B

    go = threading.Event()

    def build(*_a, progress, **_kw):
        progress(1, 3, "KRT8: reading")
        go.wait(30)
        raise RuntimeError("the reader cannot be reached")

    monkeypatch.setattr(B, "build", build)
    at = open_app("upload", ob_corpus=DEMO)
    at = run(at.button(key="papers_build").click())
    assert "[1/3] KRT8: reading" in str(at.get("progress")[0].proto) and "papers_build" not in widget_keys(at)
    go.set()
    at = _ended(at)
    assert at.error[0].value == "the reader cannot be reached" and "papers_build" in widget_keys(at)
