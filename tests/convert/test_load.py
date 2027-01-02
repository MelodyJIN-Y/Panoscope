"""From a folder to a study that opens and builds, with a scripted Data Converter and invented data.

The two folders are made here. Every name in them that could identify somebody is in ``PEOPLE``, and
no request that reaches the model may hold one.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
ad = pytest.importorskip("anndata")
zarr = pytest.importorskip("zarr")
from panoscope import cli, platforms, results  # noqa: E402
from panoscope.agent import config as cfg, data, intake  # noqa: E402
from panoscope.agents.answer import Context, written  # noqa: E402
from panoscope.agents.evidence import Book  # noqa: E402
from panoscope.cases.view import hidden_now  # noqa: E402
from panoscope.agents.guard import Guard  # noqa: E402
from panoscope.agents.outputs import MappingReport, Statement  # noqa: E402
from panoscope.cases.bench import Bench  # noqa: E402
from panoscope.cases.view import hidden_now  # noqa: E402
from panoscope.convert import (  # noqa: E402
    Confirmed, ConversionRefused, inspect as look, inspect_file, list_files, save_mapping,
)
from panoscope.convert.convert import donor_codes, standard_mapping  # noqa: E402
from panoscope.convert.inspect import stand_ins  # noqa: E402
from panoscope.convert.load import Proposal, _boundary, add, answered, load, propose  # noqa: E402
from panoscope.data import layout  # noqa: E402
from panoscope.analyses.spec import read  # noqa: E402
from panoscope.data.study import Study, clear_cache, cluster_ids  # noqa: E402
from panoscope.platforms.base import CLUSTERING_MODES  # noqa: E402
from panoscope.types.subject import EntityKind  # noqa: E402
from tests.agents.fakes import models, scripted, sent, use  # noqa: E402
from tests.analyses.planted import planted  # noqa: E402

PEOPLE = ("Hoang", "Mai", "Okafor", "L12", "R07", "Mickey", "Minnie")
SAID = dict(by="R. Viewer", at="2026-12-24")
EXPR, META = "name1_exprMat_file.csv", "name1_metadata_file.csv"      # as the agent is shown them
WHY = "test"


# ---- the two invented folders ----------------------------------------------------- #
def grid(n):
    """n cells 10 um apart, in rows of 20."""
    return np.arange(n) % 20 * 10 + 105.25, np.arange(n) // 20 * 10 + 1005.75


def cosmx(d: Path, slide="Hoang_L12", patients=("Hoang Mai", "Okafor Ben"), genes=("CD3E", "EPCAM", "NEGR1", "KRT8"),
          controls=("NegPrb01", "NegPrb02")) -> Path:
    """CosMx-like: wide counts, a cell number that repeats in each field of view, positions in pixels
    of 0.12 um with no file that says so, a patient column and no donor for it."""
    d.mkdir(parents=True)
    rng, n = np.random.default_rng(1), 200
    ids = {"fov": np.repeat([1, 2], n // 2), "cell_ID": np.tile(np.arange(1, n // 2 + 1), 2)}
    x, y = grid(n)
    pd.DataFrame({**ids, **{g: rng.poisson(2, n) for g in genes}, **{c: rng.poisson(0.1, n) for c in controls}}
                 ).to_csv(d / f"{slide}_exprMat_file.csv", index=False)
    pd.DataFrame({**ids, "CenterX_global_px": x / 0.12, "CenterY_global_px": y / 0.12,
                  "patient": np.repeat(patients, n // len(patients)), "tissue_piece": np.repeat(["L12", "R07"], n // 2),
                  "remark": np.repeat(["seen by Mai", "ok"], n // 2)}).to_csv(d / f"{slide}_metadata_file.csv", index=False)
    return d


def merfish(d: Path) -> Path:
    """MERFISH-like: one .h5ad with cell types, positions, and two slices from each of two mice."""
    d.mkdir(parents=True)
    n, genes = 200, ["Slc17a7", "Gfap", "Aqp4", "Blank-1", "Blank-2"]
    obs = pd.DataFrame({"cell_type": np.repeat(["Neuron", "Astrocyte"], n // 2),
                        "mouse_id": np.repeat(["Mickey_7", "Minnie_3"], n // 2),
                        "slice": np.repeat(["Mickey_7_a", "Mickey_7_b", "Minnie_3_a", "Minnie_3_b"], n // 4),
                        "mouse_age": np.repeat([8, 12], n // 2)},                     # no news once the mouse is known
                       index=pd.Index([f"{100 + i}1108834-{i % 2}" for i in range(n)], dtype=object)).astype("category")
    a = ad.AnnData(X=np.random.default_rng(2).poisson(2, (n, 5)).astype("float32"), obs=obs,
                   var=pd.DataFrame(index=pd.Index(genes, dtype=object)))
    a.obsm["spatial"] = np.column_stack(grid(n))
    a.write_h5ad(d / "merfish.h5ad")
    return d


def cosmx_mapping(**kw):
    ids = "fov+cell_ID"
    return {**dict(
        layout="wide", units="pixel", cells=dict(file=EXPR, column=ids, why=WHY), genes=dict(file=EXPR, not_genes=["fov"], why=WHY),
        counts=dict(file=EXPR, why=WHY), controls=dict(file=EXPR, starts_with=["NegPrb"], why=WHY),
        positions=dict(file=META, cell_id=ids, x="CenterX_global_px", y="CenterY_global_px", why="px in the name"),
        samples=dict(file=META, cell_id=ids, column="patient", why="one value for each patient"),
        omitted={"outlines": "no file holds them"}), **kw}


def merfish_mapping(**kw):
    f = dict(file="merfish.h5ad", why=WHY)
    return {**dict(
        layout="h5ad", units="micrometre", cells={**f, "column": "obs/_index"}, genes={**f, "column": "var/_index"},
        counts={**f, "column": "X"}, controls={**f, "starts_with": ["Blank-"]},
        positions={**f, "cell_id": "obs/_index", "x": "obsm/spatial/0", "y": "obsm/spatial/1"},
        samples={**f, "cell_id": "obs/_index", "column": "obs/slice", "donor_column": "obs/mouse_id"},
        clusters={**f, "cell_id": "obs/_index", "column": "obs/cell_type"}, omitted={"outlines": "none"}), **kw}


def converter(files, *tries, ask=(), ready=True):
    """An agent that looks at ``files``, then proposes and tries each mapping in turn, and reports."""
    steps = [use(("list_files", {})), use(*(("inspect_file", {"file": f}) for f in files))]
    for m in tries:
        steps += [use(("propose_mapping", {"mapping": m})), use(("try_conversion", {}))]
    return scripted(*steps, MappingReport(ask_a_person=list(ask), ready=ready))


def signed(d: Path, study, method, table, genes, groups, dropped=()) -> Path:
    """A results package a person signed. ``genes``: name -> "tested", "not tested", "control" or "tested control"."""
    d.mkdir(parents=True)
    pd.DataFrame(table).to_csv(d / "results.csv", index=False)
    pd.DataFrame([(g, s.endswith("control"), s.startswith("tested")) for g, s in genes.items()],
                 columns=["gene", "is_control", "tested"]).to_csv(d / "genes.csv", index=False)
    pd.DataFrame(groups).assign(condition="").to_csv(d / "groups.csv", index=False)
    (d / "script.R").write_text("run()")
    spec = results.package.analyses.SPECS[method]
    (d / "package.json").write_text(json.dumps(dict(
        study=study, analysis=spec.analysis, method=method, contrast="", package_versions={"jazzPanda": "0"},
        settings=dict.fromkeys(spec.settings_to_record, "invented"), random_seed=1, script="script.R",
        inputs=[{"name": "counts", "sha256": "0" * 64}], genes_dropped=[{"gene": g, "reason": w} for g, w in dropped],
        replicate_unit="none", published_comparison="none", team_checks=["none"], known_problems=[])))
    results.sign(d, by="R", role="tester", at="2026-12-24", answers=dict.fromkeys(results.CHECKLIST, True))
    return d


CELLS = [f"{fov}_{cell}" for fov in (1, 2) for cell in range(1, 101)]         # of the cosmx folder, half in each cluster


def markers(d: Path, study, people=("Hoang Mai", "Okafor Ben"), donors=("P1", "P2"), clusters=("1", "2"), **kw) -> Path:
    """jazzPanda's markers for the cosmx folder: one result for all its samples together."""
    return signed(d, study, "markers_jazzpanda",
                  {"gene": ["CD3E", "EPCAM", "NEGR1"], "top_cluster": [*clusters, "NoSig"], "glm_coef": [3.1, 2.2, 0],
                   "pearson": [.8, .7, 0], "max_gg_corr": [.5, .5, 0], "max_gc_corr": [.8, .7, 0]},
                  {"CD3E": "tested", "EPCAM": "tested", "NEGR1": "tested", "KRT8": "not tested", "NegPrb01": "control", "NegPrb02": "control"},
                  {"cell_id": CELLS, "sample": np.repeat(people, 200 // len(people)),
                   "donor": np.repeat(donors[:len(people)], 200 // len(people)), "cluster": np.tile(clusters, 100)}, **kw)


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    """The biologist's own data root."""
    r = tmp_path / "root"
    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(r))
    return r


def clusters_table(d: Path) -> Path:
    pd.DataFrame({"cell_id": CELLS, "cluster": [1, 2] * 100}).to_csv(d / "clusters.csv", index=False)
    return d / "clusters.csv"


def build(study_id: str) -> None:
    """What a person types, and nothing else."""
    assert cli.main(["build", "--study", study_id]) == 0


def tree(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def left_in(root: Path) -> list[str]:
    return [p.name for p in root.iterdir()] if root.exists() else []


def ask(p: Proposal) -> dict[str, object]:
    return {q.key: q for q in p.questions}


def nobody_named(model) -> str:
    """Everything the model was sent, once it is certain that no name is in it, and that nothing was
    taken out on the way."""
    everything = str(model.seen)
    assert not [w for w in PEOPLE if w in everything]
    assert "left out:" not in everything and "never sent" not in everything
    return "\n".join(map(sent, model.seen))


# ---- end to end -------------------------------------------------------------------- #
def test_cosmx_csv_files_become_a_study_that_builds(tmp_path, root):
    raw = cosmx(tmp_path / "raw", patients=("Hoang Mai",))
    before, agent = tree(raw), converter([EXPR, META], cosmx_mapping(), ask=["Is S1 one donor?"])
    p = propose(raw, models=models(data_converter=agent), platform="CosMx")

    # Nothing is written before a person confirms, and they see the real names.
    assert (p.came_from, p.problems, root.exists(), tree(raw)) == ("the data converter", (), False, before)
    assert "Is Hoang Mai one donor?" in p.notes
    got = ask(p)
    assert (got["genes"].found, got["controls"].found, got["units"].found) == (4, 2, "pixel")
    assert got["controls"].names == ("NegPrb01", "NegPrb02") and got["um_per_pixel"].found is None
    assert got["donors"].names == ("Hoang Mai",) and got["donors"].file == "Hoang_L12_metadata_file.csv"
    assert "xy" not in got                                             # the column names say which is which

    # The model saw columns and patterns, under stand-ins.
    text = nobody_named(agent)
    assert "The platform is stated as CosMx." in text and '"values": {"S1": 200}' in text and EXPR in text

    package = markers(tmp_path / "markers", "lung", ("Hoang Mai",), dropped=[("KRT8", "custom gene")])
    kept = Proposal.model_validate_json(p.model_dump_json())           # a proposal can wait, and be finished later
    assert kept == p
    study, notes = load(kept, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1"}, um_per_pixel=0.12),
                        stated={"tissue": "human lung"}, study_id="lung", packages=[package], **SAID)
    assert tree(raw) == before and study == Study("lung", root) and any("left_out.csv" in n for n in notes)
    assert study.manifest == {"dataset_id": "lung", "platform": "CosMx", "tissue": "human lung", "samples": ["Hoang Mai"],
                              "stated": ["platform", "tissue"], "inferred": ["samples"], "clusters": ["c1", "c2"],
                              "cluster_names": {"1": "c1", "2": "c2"}, "views_available": {"umap": False}}
    record = json.loads((study.inputs / "conversion.json").read_text())
    assert record["came_from"] == "the data converter" and record["run"]["ended"] == "finished"
    assert record["confirmed_by"] == "R. Viewer" and record["confirmed"]["um_per_pixel"] == 0.12

    # The readers Panoscope already has open it. KRT8 was measured and not tested, so it is no absence.
    # The names stay protected from every other agent too, because the manifest lists them.
    assert layout.available_studies() == ("lung",) and "name" in Guard.for_study(study).finds("a cell of Hoang Mai")
    draft = intake.derive(platforms.for_study(study), study)
    assert (draft.missing, draft.problems) == ((), ())
    reader = platforms.for_study(study)
    assert {f.name: len(f.members) for f in reader.frames(study)} == {"panel:lung": 3, "detect:lung": 2, "clusters:lung": 2}
    assert reader.coordinate_system(study) == ("cosmx_microns", 1.0)
    assert (study.inputs / "left_out.csv").read_text() == "gene,why,ensembl_id,annotation\nKRT8,was left out before the run: custom gene,,\n"
    with cfg.use_study(study):
        cells = data.load_cells()
        assert len(cells) == 200 and np.allclose(cells[["x", "y"]].to_numpy(), np.column_stack(grid(200)))
    build("lung")
    dots = pd.read_parquet(study.viz / "aggregates" / "dotplot.parquet")
    assert set(dots.cluster) == {"c1", "c2"} and set(dots.n_cells) == {100}
    built = json.loads((study.dir / "manifest.json").read_text())
    assert built["inferred"] == ["samples"] and built["n_cells"] == 200 and (study.interp / "clusters" / "c1.json").is_file()
    assert built["cluster_names"] == {"1": "c1", "2": "c2"}


def test_merfish_h5ad_becomes_a_study_that_builds(tmp_path):
    raw, agent = merfish(tmp_path / "raw"), converter(["merfish.h5ad"], merfish_mapping())
    p = propose(raw, models=models(data_converter=agent), platform="MERFISH")
    nobody_named(agent)
    got, xy = ask(p), ("obsm/spatial/0", "obsm/spatial/1")
    assert not p.problems and got["xy"].found == xy                     # nothing in the file shows which is x
    donors = got["donors"].found
    assert donors == {"Mickey_7_a": "Mickey_7", "Mickey_7_b": "Mickey_7", "Minnie_3_a": "Minnie_3", "Minnie_3_b": "Minnie_3"}

    package = signed(
        tmp_path / "sets", "colitis", "genesets_jazzpanda",
        {"gene_set": ["HALLMARK_X", "HALLMARK_Y"], "cluster": ["Neuron", "Astrocyte"], "test_statistic": [4.1, 3.2],
         "p_value": [.0001, .005], "p_adj_bh": [.001, .01], "n_overlap": [2, 2], "geneset_size": [100, 90],
         "genes_tested": [2, 2], "genes_selected": ["Gfap,Aqp4", "Slc17a7"]},
        {"Slc17a7": "tested", "Gfap": "tested", "Aqp4": "tested", "Blank-1": "tested control", "Blank-2": "control"},
        {"cell_id": ["1001108834-0", "1501108834-0", "2001108834-0", "2501108834-0"], "sample": list(donors), "donor": list(donors.values()),
         "cluster": ""})
    study, notes = load(p, Confirmed(3, 2, "micrometre", donors, xy=xy), study_id="colitis", packages=[package],
                        stated={"tissue": "mouse colon", "clustering_mode": "joint"}, **SAID)
    # The team called its clusters by their cell types: each is the supplied call of a cluster with a number, hidden until asked for.
    assert "Clusters are called c and a number here: c1 is Astrocyte, c2 is Neuron. A name in words is kept as the cell type" in " ".join(notes)
    assert study.units == ("c1", "c2") and study.label_for("c2") == "Neuron" and hidden_now(study) == {"c1", "c2"}
    assert (study.unit_labels["c2"]["category"], study.unit_labels["c2"]["lineage"]) == ("", "")      # no file says
    # The study has codes and the package has names. Who shares a donor is the same in both.
    assert pd.read_csv(study.inputs / "samples.csv").to_dict("list") == {"sample": list(donors), "donor": ["D1", "D1", "D2", "D2"]}
    assert platforms.for_study(study).for_sample("Mickey_7_a").name == "merfish"
    with cfg.use_study(study):
        assert len(data.load_cells()) == 200
    build("colitis")
    assert (study.interp / "enrichment" / "c2.json").is_file() and study.label_for("c2") == "Neuron"
    assert set(pd.read_parquet(study.viz / "aggregates" / "dotplot.parquet").cluster) <= {"c1", "c2"}
    # The case tests read samples.csv and conversion.json too: four slices are two donors, and the values are counts.
    bench = Bench(study, Book(study))
    levels = bench.context("c2").by_sample
    assert len(set(levels["sample"])) == 2 and not set(levels["sample"]) & set(donors.values())


@pytest.mark.req("ARCH-5.1-02")
def test_a_spatialdata_store_loads_as_the_study_it_was_written_from(tmp_path, root):
    """The store a study was given, loaded as if it came from another lab: no AI, and the same cells, counts, genes,
    samples and clusters as the tidy files it was written beside."""
    pytest.importorskip("spatialdata")
    p = propose(merfish(tmp_path / "raw"), models=models(data_converter=converter(["merfish.h5ad"], merfish_mapping())), platform="MERFISH")
    said, xy = {"stated": {"tissue": "mouse colon", "clustering_mode": "joint"}, **SAID}, ("obsm/spatial/0", "obsm/spatial/1")
    first, _ = load(p, Confirmed(3, 2, "micrometre", ask(p)["donors"].found, xy=xy), study_id="colitis", **said)
    store = shutil.copytree(first.dir / "spatial.zarr", tmp_path / "elsewhere" / "theirs.zarr")
    before, p = tree(store), propose(store, platform="MERFISH")
    got = ask(p)
    assert (p.came_from, p.problems, got["units"].found, got["xy"].found) == ("a standard reader", (), "micrometre", xy)
    assert "does not say whether its positions are in micrometres" in " ".join(p.notes)
    right = Confirmed(3, 0, "micrometre", got["donors"].found, xy=xy)
    with pytest.raises(ConversionRefused, match="the platform is not stated"):        # a store can come from any platform
        load(propose(store), right, study_id="again", **said)
    second, _ = load(p, right, study_id="again", **said)
    assert tree(store) == before and set(got["donors"].found.values()) == {"D1", "D2"}
    for name in ("inputs/counts.parquet", "inputs/samples.csv", "inputs/panel.parquet", "viz/cells.parquet", "viz/expr.parquet"):
        read = pd.read_parquet if name.endswith("parquet") else pd.read_csv
        pd.testing.assert_frame_equal(read(first.dir / name), read(second.dir / name))
    assert propose(store / "tables" / "table").problems == (f"{store / 'tables' / 'table'} is one table. Give the folder that it lies in",)


@pytest.fixture(params=[2, 3])
def stored(request, tmp_path) -> Path:
    """A store of another lab, in both forms of zarr: a table with a patient column, and an image that nobody should list."""
    a = ad.AnnData(np.random.default_rng(1).poisson(3, (60, 3)).astype("float32"), var=pd.DataFrame(index=["CD3E", "EPCAM", "KRT8"]),
                   obs=pd.DataFrame({"patient": ["Hoang Mai", "Okafor Ben"] * 30, "leiden": ["0", "1", "2"] * 20,
                                     "cell_id": [f"cell{i}" for i in range(60)]}, index=[str(i) for i in range(60)]),
                   obsm={"spatial": np.column_stack(grid(60))},
                   uns={"spatialdata_attrs": {"region": "cells", "region_key": "region", "instance_key": "cell_id"}})
    store = tmp_path / "theirs.zarr"
    ad.io.write_elem(zarr.open_group(store / "tables" / "table", mode="w", zarr_format=request.param), "/", a)      # any anndata can
    top = {2: (".zgroup", {"zarr_format": 2}), 3: ("zarr.json", {"zarr_format": 3, "node_type": "group", "attributes": {}})}[request.param]
    for d in (store, store / "tables", store / "images", store / "images" / "slide"):
        d.mkdir(exist_ok=True)
        (d / top[0]).write_text(json.dumps(top[1]))
    (store / "images" / "slide" / "0.0.0").write_bytes(b"pixels")
    return store


def test_a_table_kept_as_a_folder_is_shown_as_one_file_and_names_nobody(stored):
    [table] = list_files(stored)
    assert table["name"] == "tables/table" and table["kind"] == "h5ad" and table["bytes"] > 100
    shown = json.dumps(inspect_file(stored, "tables/table"))
    assert '"S1": 30' in shown and '"name": "obsm/spatial/1"' in shown and not [w for w in PEOPLE if w in shown]
    assert standard_mapping(stored).cells.column == "obs/cell_id"             # the store says so: its index is only a row number
    # Two patients that no sample column names: this is not ours to guess.
    [no, *_] = propose(stored).problems
    assert "a standard reader does not fit" in no and "'obs/patient' with several values" in no


@pytest.mark.parametrize("harm, says", [
    (lambda t: (t / "X" / "more").symlink_to(t), "holds a link"),
    (lambda t: next(t.rglob(".zarray"), t / "X" / "zarr.json").write_text('{"filters": [{"id": "pickle"}]}'), "would run code of its own"),
])
def test_a_store_that_could_do_harm_is_not_opened(stored, monkeypatch, harm, says):
    harm(stored / "tables" / "table")
    monkeypatch.setattr(ad, "read_zarr", lambda *a, **k: pytest.fail("the table was opened"))
    look._stand_ins.cache_clear()
    with pytest.raises(look.CannotInspect, match=says):
        inspect_file(stored, "tables/table")
    assert says in " ".join(propose(stored).problems)


def test_a_person_loads_a_folder_at_the_terminal(tmp_path, monkeypatch, capsys):
    """Enter keeps what was found, and what the files cannot say is typed. The model took pixels for micrometres, so a
    check failed: the person is asked all the same, and puts it right. The study then builds."""
    raw, asked = cosmx(tmp_path / "raw"), []
    p, _ = proposed(raw, cosmx_mapping(units="micrometre"))
    assert p.problems
    monkeypatch.setattr("panoscope.convert.load.propose", lambda *a, **k: p)
    typed = {"genes were measured": "", "rows are controls": "", "micrometres or in pixels": "pixels", "one pixel": "0.12",
             "Hoang Mai:": "P1", "Okafor Ben:": "P2", "samples clustered": "joint"}
    monkeypatch.setattr("builtins.input", lambda ask: asked.append(ask) or next(v for k, v in typed.items() if k in ask))
    table = clusters_table(tmp_path)
    assert cli.main(["load", str(raw), "--platform", "CosMx", "--tissue", "human lung", "--study", "lung", "--clusters", str(table)]) == 0
    said = capsys.readouterr().out
    assert "only if an answer below puts that right" in said and "loaded as lung. Next: panoscope build --study lung" in said
    assert len(CLUSTERING_MODES) == 3 and all(f"{word} (" in asked[-1] for word in CLUSTERING_MODES)     # the words the code takes
    study = Study.open("lung")
    assert study.manifest["clustering_mode"] == "joint" and pd.read_csv(study.viz / "cells.csv").x.max() == pytest.approx(295.25)
    build("lung")

    # When nothing could be read there is nothing to ask.
    monkeypatch.setattr("panoscope.convert.load.propose", lambda *a, **k: Proposal(folder="x", problems=("no file fits",)))
    with pytest.raises(SystemExit, match="these files do not fit yet, so nothing was loaded"):
        cli.main(["load", str(raw)])


@pytest.mark.parametrize("stop, says", [(KeyboardInterrupt, "stopped"), (EOFError, "nothing was done: this asks a person")])
def test_who_stops_at_a_question_reads_a_sentence_and_nothing_is_loaded(tmp_path, monkeypatch, capsys, stop, says):
    """Ctrl-C, which is also how the app is closed, or a command that runs where nobody can answer."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    monkeypatch.setattr("panoscope.convert.load.propose", lambda *a, **k: p)

    def leaves(ask):
        if "micrometres or in pixels" in ask:
            raise stop
        return ""

    monkeypatch.setattr("builtins.input", leaves)
    try:
        code = cli.main(["load", str(tmp_path / "raw"), "--tissue", "human lung", "--study", "lung"])
    except (SystemExit, KeyboardInterrupt) as end:
        code = getattr(end, "code", "a traceback")
    assert says in f"{code} {capsys.readouterr().err}" and code != 0 and not Study.open("lung").exists


def test_the_commands_find_a_study_of_ones_own_without_any_setting(tmp_path, monkeypatch, capsys):
    """It is written to ~/.panoscope, and the demo lives in the project. Every command finds both."""
    monkeypatch.delenv("PANOSCOPE_DATA_ROOT")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PANOSCOPE_CONTEXT_DIR", str(tmp_path / "context"))
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, clusters=clusters_table(tmp_path))
    assert study.dir == (tmp_path / "home" / ".panoscope" / "data" / "studies" / "s").resolve()
    layout.set_session_root(None)                                       # each command starts afresh
    assert cli.main(["results", "import", str(markers(tmp_path / "m", "s")), "--study", "s"]) == 0
    build("s")
    assert cli.main(["explain", "1", "--study", "s"]) == 0 and "CD3E" in capsys.readouterr().out
    assert cli.main(["explain", "c1", "--study", "xenium_hbreast_sample1"]) == 0


def test_replies_become_what_the_files_are_compared_with(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    donors = {"Hoang Mai": "P1", "Okafor Ben": " P2 "}
    ok = answered(p, {"um_per_pixel": "0.12", "donors": donors})
    assert ok == Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12)
    more = answered(p, {"controls": "KRT8", "donors": donors})          # a control the files did not show leaves the genes
    assert (more.genes, more.controls) == (3, ("NegPrb01", "NegPrb02", "KRT8"))
    assert answered(p, {"genes": "1,000", "donors": donors}).genes == 1000                 # their own count, to be refused
    with pytest.raises(ConversionRefused, match="'lots' is not a number"):
        answered(p, {"genes": "lots"})
    with pytest.raises(ConversionRefused, match="XYZ is not among the genes found"):
        answered(p, {"controls": "XYZ"})


def test_the_next_slide_needs_no_ai(tmp_path):
    first = propose(cosmx(tmp_path / "one"), platform="CosMx",
                    models=models(data_converter=converter([EXPR, META], cosmx_mapping(doubts=["S1 has few cells"]))))
    assert "Hoang Mai has few cells" in first.notes
    donors = {"Hoang Mai": "P1", "Okafor Ben": "P2"}
    load(first, Confirmed(4, 2, "pixel", donors, um_per_pixel=0.12), stated={}, **SAID)
    saved = (tmp_path / "root" / "mappings" / "cosmx.json").read_text()
    assert not [w for w in (*PEOPLE, "S1") if w in saved]

    # Another slide and patient, another panel, another control: the same format.
    two = cosmx(tmp_path / "two", "Silva_B4", ("Silva Rui", "Silva Ana"), ("MS4A1", "CD79A", "ACTA2"), ("NegPrb77",))
    p = propose(two)                                                    # and no model is given
    assert (p.came_from, p.problems) == ("a saved mapping", ())
    got = ask(p)
    assert got["genes"].names == ("MS4A1", "CD79A", "ACTA2") and got["controls"].names == ("NegPrb77",)
    assert got["donors"].names == ("Silva Ana", "Silva Rui")
    assert (got["um_per_pixel"].found, got["um_per_pixel"].why) == (0.12, "confirmed for an earlier study in this format")
    study, _ = load(p, Confirmed(3, 1, "pixel", {"Silva Rui": "a", "Silva Ana": "b"}, um_per_pixel=0.12),
                    stated={"assay": "CosMx"}, **SAID)
    assert study.manifest["inferred"] == [] and "samples" not in study.manifest["stated"]       # read, this time

    # A saved mapping that does not pass is not used, and the reason is given.
    counts = tmp_path / "two" / "Silva_B4_exprMat_file.csv"
    pd.read_csv(counts).rename(columns={"NegPrb77": "Blank1"}).to_csv(counts, index=False)
    assert any("a saved mapping does not fit" in x and "NegPrb" in x for x in propose(two).problems)


def test_a_xenium_folder_needs_no_ai(tmp_path):
    d = tmp_path / "run"
    (d / "cell_feature_matrix").mkdir(parents=True)
    x, y = grid(100)
    pd.DataFrame({"cell_id": range(1, 101), "x_centroid": x, "y_centroid": y}).to_csv(d / "cells.csv.gz", index=False)

    def put(name, text):
        with gzip.open(d / "cell_feature_matrix" / name, "wt") as f:
            f.write(text)
    put("barcodes.tsv.gz", "".join(f"{i}\n" for i in range(1, 101)))
    put("features.tsv.gz", "ENSG1\tCD3E\tGene Expression\nN1\tNegControlProbe_1\tNegative Control Probe\n")
    put("matrix.mtx.gz", "%%MatrixMarket matrix coordinate integer general\n2 100 101\n"
        + "".join(f"1 {i} 3\n" for i in range(1, 101)) + "2 1 1\n")
    p = propose(d)
    assert (p.came_from, p.problems, ask(p)["donors"].names) == ("a standard reader", (), ())
    study, _ = load(p, Confirmed(1, 1, "micrometre", {"left breast": "donor 1"}), stated={"tissue": "breast"}, **SAID)
    # The layout gives the platform; the sample's name is the person's, because no file has one.
    assert study.manifest["platform"] == "Xenium" and study.manifest["stated"] == ["samples", "tissue"]
    assert not (tmp_path / "root" / "mappings").exists()                 # the reader is already known

    save_mapping("mine", d, p.mapping)                                   # but one a person saved comes first
    assert propose(d).came_from == "a saved mapping"
    for name in ("cells.csv.gz", "cell_feature_matrix/matrix.mtx.gz"):   # a download that broke off is named
        whole = (d / name).read_bytes()
        (d / name).write_bytes(whole[:len(whole) // 2])
        assert any("a standard reader does not fit" in x and f"{name} cannot be read" in x for x in propose(d).problems)
        (d / name).write_bytes(whole)

    (d / "cell_feature_matrix").rename(tmp_path / "unpacked")            # 10x's website gives the counts packed
    (d / "cell_feature_matrix.tar.gz").write_bytes(b"packed")
    [said] = propose(d).problems                                         # a person can unpack them: no model is asked, and no key
    assert "still packed. Unpack cell_feature_matrix.tar.gz" in said


# ---- a refusal says where, and leaves nothing ---------------------------------------- #
@pytest.mark.parametrize("answer, says", [
    ({"genes": None}, "Hoang_L12_exprMat_file.csv; the files give 4"),
    ({"genes": 5}, "genes was confirmed as 5, but the files give 4 (Hoang_L12_exprMat_file.csv)"),
    ({"controls": None}, "number of controls is not confirmed"),
    ({"units": None}, "Hoang_L12_metadata_file.csv: CenterX_global_px, CenterY_global_px; the files give pixel"),
    ({"um_per_pixel": None}, "size of a pixel in micrometres is not confirmed (Hoang_L12_metadata_file.csv: CenterX_global_px, CenterY_global_px; no file"),
    ({"um_per_pixel": 0}, "um_per_pixel: Input should be greater than 0"),
    ({"donors": None}, "which sample belongs to which donor is not confirmed (Hoang_L12_metadata_file.csv: patient)"),
    ({"donors": {"Hoang Mai": "P1"}}, "Hoang_L12_metadata_file.csv: patient, and for no other; none given for Okafor Ben"),
])
def test_a_missing_or_wrong_answer_names_the_file_and_column(tmp_path, root, answer, says):
    raw = cosmx(tmp_path / "raw")
    p = propose(raw, models=models(data_converter=converter([EXPR, META], cosmx_mapping())), platform="CosMx")
    answers = dict(genes=4, controls=2, units="pixel", um_per_pixel=0.12, donors={"Hoang Mai": "P1", "Okafor Ben": "P2"})
    with pytest.raises(ConversionRefused) as e:
        load(p, Confirmed(**answers | answer), stated={}, **SAID)
    assert says in str(e.value) and left_in(root) == []


@pytest.mark.parametrize("kw, says", [
    (dict(stated={"assay": "CosMx", "clustering_mode": "both"}), "clustering_mode: "),
    (dict(stated={"assay": "CosMx", "tisue": "lung"}), "tisue: "),
    (dict(stated={"assay": "CosMx, 64-plex protein"}), "can mean a run that measured proteins, and only RNA is read here"),
    (dict(stated={}), "the platform is not stated"),
    (dict(stated={"assay": "CosMx"}, study_id="../x"), "not a usable study id"),
    (dict(stated={"assay": "CosMx"}, by=" "), "a person has to confirm"),
    (dict(stated={"assay": "CosMx"}, at="soon"), "is not a date"),
])
def test_what_a_person_says_is_checked_too(tmp_path, root, kw, says):
    p = propose(cosmx(tmp_path / "raw"), models=models(data_converter=converter([EXPR, META], cosmx_mapping())))
    ok = Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12)
    with pytest.raises(ConversionRefused, match=says):
        load(p, ok, **{**SAID, **kw})
    assert left_in(root) == []
    load(p, ok, stated={"assay": "CosMx"}, study_id="s", **SAID)
    with pytest.raises(ConversionRefused, match="already a study"):
        load(p, ok, stated={"assay": "CosMx"}, study_id="s", **SAID)


def test_no_model_and_a_model_that_fails(tmp_path):
    raw = cosmx(tmp_path / "raw")
    p = propose(raw)
    assert "cannot run: no model was given" in p.problems[0] and p.mapping is None
    with pytest.raises(ConversionRefused, match="no mapping to load"):
        load(p, Confirmed(), stated={}, **SAID)
    assert "is not a folder with files in it" in propose(tmp_path / "nowhere").problems[0]
    broken = propose(raw, models=models(data_converter=scripted(TimeoutError())))
    assert "the Data Converter proposed no mapping" in broken.problems and "TimeoutError" in broken.problems[-1]


@pytest.mark.parametrize("ready, says", [(True, "try it before you say that it is ready"), (False, "Say which file or column stops you")])
def test_a_report_with_nothing_behind_it_is_sent_back(tmp_path, ready, says):
    agent = converter([EXPR, META], cosmx_mapping())
    agent.script.insert(0, MappingReport(ask_a_person=[], ready=ready))
    p = propose(cosmx(tmp_path / "raw"), models=models(data_converter=agent), platform="CosMx, Hoang Mai")
    text = nobody_named(agent)                                           # nor a name typed beside the platform
    assert says in text and "stated as CosMx, S1." in text and p.mapping and not p.problems


# ---- planted mistakes (agent-specs.md §12) --------------------------------------------- #
def proposed(raw, *tries, **kw):
    agent = converter([EXPR, META], *tries, **kw)
    return propose(raw, models=models(data_converter=agent), platform="CosMx"), agent


def test_swapped_x_and_y_are_caught_or_asked(tmp_path):
    raw, at = cosmx(tmp_path / "raw"), cosmx_mapping()["positions"]
    swapped = cosmx_mapping(positions={**at, "x": at["y"], "y": at["x"]})
    p, agent = proposed(raw, swapped, cosmx_mapping())                   # code tells the agent, which mends it
    assert "they look swapped" in nobody_named(agent) and not p.problems and p.mapping.positions.x == at["x"]

    # With names that say nothing, code cannot know. The person decides, and their word is what is written.
    meta = raw / "Hoang_L12_metadata_file.csv"
    pd.read_csv(meta).rename(columns={at["x"]: "p1", at["y"]: "p2"}).to_csv(meta, index=False)
    p, _ = proposed(raw, cosmx_mapping(positions={**at, "x": "p2", "y": "p1"}))
    assert not p.problems and ask(p)["xy"].found == ("p2", "p1")
    ok = dict(genes=4, controls=2, units="pixel", um_per_pixel=0.12, donors={"Hoang Mai": "P1", "Okafor Ben": "P2"})
    with pytest.raises(ConversionRefused, match="which column is x and which is y is not confirmed"):
        load(p, Confirmed(**ok), stated={}, **SAID)
    study, _ = load(p, Confirmed(**ok, xy=("p1", "p2")), stated={}, **SAID)
    assert np.allclose(pd.read_csv(study.viz / "cells.csv")[["x", "y"]].to_numpy(), np.column_stack(grid(200)))


def test_pixels_called_microns_are_caught_and_a_person_can_say_so(tmp_path):
    # The agent insists. It is told no when it says "ready", and what it says does not count.
    p, agent = proposed(cosmx(tmp_path / "raw"), cosmx_mapping(units="micrometre"))
    said = "Are CenterX_global_px and CenterY_global_px of Hoang_L12_metadata_file.csv really in micrometres?"
    assert len(p.problems) == 1 and said in p.problems[0]
    assert p.run["sent_back"] and "positions fit the units still fails" in p.run["sent_back"][0][0]
    donors = {"Hoang Mai": "P1", "Okafor Ben": "P2"}
    with pytest.raises(ConversionRefused, match="really in micrometres"):
        load(p, Confirmed(4, 2, "micrometre", donors), stated={}, **SAID)
    study, _ = load(p, Confirmed(4, 2, "pixel", donors, um_per_pixel=0.12), stated={}, **SAID)
    assert pd.read_csv(study.viz / "cells.csv").x.max() == pytest.approx(295.25)


def test_controls_among_the_genes_are_caught_or_shown(tmp_path):
    none = cosmx_mapping(controls=None, omitted={"outlines": "x", "controls": "none seen"})
    p, _ = proposed(cosmx(tmp_path / "raw"), none)
    assert "2 in Hoang_L12_exprMat_file.csv look like controls: NegPrb01, NegPrb02" in p.problems[0]

    # A name nobody has met cannot be caught by code. It is shown as a gene, and a person can name it.
    raw = cosmx(tmp_path / "odd", controls=("Spike1", "Spike2"))
    p, _ = proposed(raw, none)
    assert not p.problems and ask(p)["genes"].names[-2:] == ("Spike1", "Spike2") and ask(p)["controls"].found == 0
    donors = {"Hoang Mai": "P1", "Okafor Ben": "P2"}
    study, _ = load(p, Confirmed(4, ("Spike1", "Spike2"), "pixel", donors, um_per_pixel=0.12), stated={}, **SAID)
    assert list(pd.read_parquet(study.inputs / "panel.parquet").gene) == ["CD3E", "EPCAM", "NEGR1", "KRT8"]
    assert platforms.for_study(study).is_control(study, "Spike1")


def test_two_samples_from_one_donor_are_caught_or_asked(tmp_path):
    f = dict(file="merfish.h5ad", why=WHY)
    for samples, column in (({"column": "obs/slice"}, "obs/mouse_id"), ({"column": "obs/mouse_id"}, "obs/slice")):
        d = tmp_path / column.replace("/", "_")
        agent = converter(["merfish.h5ad"], merfish_mapping(samples={**f, "cell_id": "obs/_index", **samples}))
        p = propose(merfish(d), models=models(data_converter=agent))
        assert f"a column '{column}' with several values that the mapping does not mention" in p.problems[0]

    # When no file says it, only a person can. What they say is what later tests count as replicates.
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    assert ask(p)["donors"].found is None and "a person has to say" in next(c.detail for c in p.checks if "donors" in c.name)
    study, _ = load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "same", "Okafor Ben": "same"}, um_per_pixel=0.12), stated={}, **SAID)
    assert set(pd.read_csv(study.inputs / "samples.csv").donor) == {"D1"}


def test_a_missing_file_is_named(tmp_path):
    raw = cosmx(tmp_path / "raw")
    (raw / "Hoang_L12_metadata_file.csv").unlink()
    agent = converter([EXPR], ask=["No file holds the positions."], ready=False)
    p = propose(raw, models=models(data_converter=agent))
    assert p.problems == ("the Data Converter proposed no mapping", "No file holds the positions.")
    p, _ = proposed(raw, cosmx_mapping())                                # and a mapping that names it does not pass
    assert "there is no file 'name1_metadata_file.csv'" in p.problems[0]


def test_cells_that_are_left_out_need_a_reason_and_are_counted(tmp_path):
    raw = cosmx(tmp_path / "raw")
    meta = raw / "Hoang_L12_metadata_file.csv"
    pd.read_csv(meta).iloc[:190].to_csv(meta, index=False)
    p, _ = proposed(raw, cosmx_mapping())
    assert "10 counted cells are not in the positions of Hoang_L12_metadata_file.csv" in p.problems[0]
    p, _ = proposed(raw, cosmx_mapping(omitted={"outlines": "none", "unmatched_cells": "the vendor dropped them"}))
    assert not p.problems and any("10 counted cells" in n and "the vendor dropped them" in n for n in p.notes)


# ---- what the model may be sent ----------------------------------------------------------- #
def test_names_are_hidden_wherever_they_stand(tmp_path, monkeypatch):
    raw = cosmx(tmp_path / "raw")
    (raw / "Okafor").mkdir()
    pd.DataFrame({"cell_type": ["Mai Hoang cells"] * 6 + ["T cells"] * 6, "Okafor Ben": 1}).to_csv(raw / "Okafor" / "types.csv", index=False)
    listed = [f["name"] for f in list_files(raw)]
    everything = json.dumps([listed, *(inspect_file(raw, f) for f in listed)])
    assert not [w for w in PEOPLE if w in everything]
    assert '"T cells": 6' in everything and '"values_not_shown": 1' in everything and '"name": "S2"' in everything
    # A file that cannot be searched for names to its end is not shown, although its first rows read well.
    # Here the last patient's name is not UTF-8. The refusal names nobody either.
    monkeypatch.setattr(look, "HEAD", 10)
    (raw / "Mai_cells.csv").write_bytes(b"cell,patient,cell_type\n" + b"1,Mai,by Mai\n" * 20 + b"2,Zo\xeb,ok\n")
    with pytest.raises(ValueError, match=r"name\d_cells.csv cannot be read as a table .* not shown") as e:
        inspect_file(raw, next(f["name"] for f in list_files(raw) if f["name"].endswith("_cells.csv")))
    assert not [w for w in PEOPLE if w in str(e.value)]


def test_who_did_something_goes_by_a_code_and_what_a_cell_is_called_does_not(tmp_path):
    raw, half = cosmx(tmp_path / "raw"), lambda a, b: np.repeat([a, b], 100)
    who = ["annotator", "annotator_2", "annotatedBy", "labelled_by", "cell_type_by", "reviewer", "operator"]
    odd = ["annotated_by ", "annotator_x", "Annotated by:", "annotation_author", "annotator_full_name", "label_checker"]
    what = ["cell_annotation", "annotation", "label", "annotator_celltype"]
    pd.DataFrame({"cell": range(200), **{c: half("Silva Rui", "leiden") for c in who}, **{c: half("Costa Ana", "leiden") for c in odd},
                  **{c: half("T cells", "B cells") for c in what},
                  "leiden": half(1, 2)}).to_csv(raw / "annotation.csv", index=False)
    shown = inspect_file(raw, "annotation.csv")
    columns = {c["name"]: c.get("values") for c in shown["columns"]}
    assert all(set(columns[c].values()) == {100} and "leiden" not in columns[c] for c in who), columns
    assert not [c for c in odd if columns[c]] and "Costa" not in json.dumps(shown)      # no code for these: only their shape is shown
    assert all(columns[c] == {"T cells": 100, "B cells": 100} for c in what)
    assert "leiden" in columns                          # a tool that annotated the cells: its own column keeps its name
    guard = _boundary(stand_ins(raw))
    assert "Silva" not in json.dumps(shown) and "name" in guard.finds("by Silva") and guard.without(json.dumps(shown)) == json.dumps(shown)


def test_a_sample_that_is_really_called_S1_is_not_mistaken_for_a_stand_in(tmp_path):
    p, agent = proposed(cosmx(tmp_path / "raw", patients=("S1", "Okafor Ben")), cosmx_mapping(), ask=["Is S2 one donor?"])
    assert not p.problems and ask(p)["donors"].names == ("Okafor Ben", "S1") and "Is Okafor Ben one donor?" in p.notes
    assert '"values": {"S2": 100, "S3": 100}' in nobody_named(agent)


def test_a_second_lock_refuses_a_real_name(tmp_path, monkeypatch):
    raw = cosmx(tmp_path / "raw", slide="Silva_B4", patients=("Hoang Mai", "control"))
    guard = _boundary(stand_ins(raw))
    for bad in ("the patient Hoang Mai", "about hoang", "in Silva_B4_exprMat_file.csv"):
        assert "name" in (guard.finds(bad) or ""), bad
    assert guard.finds("Control probes are set apart.") is None          # a sample called control names nobody
    assert guard.finds("read cell_feature_matrix/features.tsv.gz") is None       # a file by its place in this folder is its work
    assert guard.finds("read /Users/ana/raw/features.tsv.gz") == "a file path"

    # In a run, with the first lock broken: a check names the real file, and the agent never sees it.
    monkeypatch.setattr(look.StandIns, "hide", lambda self, x: x)
    agent = converter([EXPR, META], cosmx_mapping())
    propose(raw, models=models(data_converter=agent))
    assert "left out: a study, sample or patient name" in str(agent.seen)
    assert not [w for w in ("Hoang", "Silva") if w in str(agent.seen)]


def test_what_the_tools_say_reaches_the_agent_whole(tmp_path):
    """The agents' guard drops a text that looks like cells, and says so only in its place: the agent would
    work blind. So here are the columns and id styles of real vendors, with invented values."""
    n, big = 40, 7_132_915_601_442_719_251
    x = np.linspace(100.123, 9000.456, n)
    pd.DataFrame({"cell_id": ["aaaadnje-1"] * n, "x_centroid": x, "y_centroid": x}).to_csv(tmp_path / "cells.csv", index=False)
    pd.DataFrame({"EntityID": np.arange(n) + big, "fov": 1, "center_x": x, "center_y": x, "min_x": x, "max_x": x}
                 ).to_csv(tmp_path / "cell_metadata.csv", index=False)
    pd.DataFrame({"cell": [f"{big}{big + i}" for i in range(n)], "global_x": x, "x": x, "y": x, "transcript_id": "ENSMUST00000067444.9"}
                 ).to_csv(tmp_path / "transcripts.csv", index=False)
    pd.DataFrame({"cell_ID": range(n), "CenterX_local_px": x, "CenterY_global_px": x}).to_csv(tmp_path / "metadata.csv", index=False)
    (tmp_path / "barcodes.tsv").write_text("AAACCTGAGAAACCAT-1\n" * n)
    a = ad.AnnData(X=np.ones((n, 2), "float32"), obs=pd.DataFrame({"center_x": x}, index=[f"{big}{big + i}" for i in range(n)]))
    a.obsm["spatial"] = np.column_stack([x, x])
    a.write_h5ad(tmp_path / "cells.h5ad")
    listed = list_files(tmp_path)
    assert len(listed) == 6
    for text in [json.dumps(listed), *(json.dumps(inspect_file(tmp_path, f["name"])) for f in listed)]:
        assert Guard().without(text) == text


# ---- clusters and results from outside the folder -------------------------------------------- #
def test_a_clusters_file_is_joined_to_the_cells(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    ok = Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12)
    ids, table = [f"{f}_{c}" for f in (1, 2) for c in range(1, 101)], tmp_path / "clusters.csv"
    said = dict(stated={"tissue": "human lung", "clustering_mode": "joint"}, clusters=table, **SAID)

    pd.DataFrame({"cell_id": ["9_9", *ids[:3]], "cluster": 1}).to_csv(table, index=False)
    with pytest.raises(ConversionRefused, match="1 of 4 clustered cells are not among the counted cells"):
        load(p, ok, **said)
    pd.DataFrame({"cell": ids, "group": 1}).to_csv(table, index=False)
    with pytest.raises(ConversionRefused, match="clusters.csv needs a column cell_id .* it has cell, group"):
        load(p, ok, **said)

    with pytest.raises(ConversionRefused, match="clusters.xlsx is not a table"):
        table.rename(tmp_path / "clusters.xlsx")
        load(p, ok, **{**said, "clusters": tmp_path / "clusters.xlsx"})

    pd.DataFrame({"Barcode": ids, "Cluster": [10, 2] * 75 + [None] * 50}).to_csv(table, index=False)
    assert "1_1,10.0\n" in table.read_text()                            # a gap makes pandas write 10 as 10.0
    study, notes = load(p, ok, study_id="s", **said)
    assert "50 of 200 cells have no cluster" in notes[0] and study.units == ("c2", "c10")
    assert len(pd.read_parquet(study.inputs / "counts.parquet")) == 200
    with cfg.use_study(study):
        assert len(data.load_cells()) == 150 and len(data.get_cluster_cells("c10")) == 75
    assert intake.derive(platforms.for_study(study), study).problems == ()
    build("s")
    assert set(pd.read_parquet(study.viz / "aggregates" / "dotplot.parquet").n_cells) == {75}


@pytest.mark.parametrize("study, gene, cluster, donors, says", [
    ("s", "CD3E", "c7", "ab", "clusters that no cell belongs to: c7. The cells have c1"),
    ("s", "CD3E", "Tumor", "ab", "clusters that no cell belongs to: Tumor. The cells have c1"),
    ("s", "XYZ", "1", "ab", "not among the genes measured in s: XYZ"),
    ("s", "CD3E", "1", "aa", "groups.csv says that Hoang Mai and Okafor Ben are from one donor, and the opposite was confirmed"),
    ("other", "CD3E", "1", "ab", "markers: this package is for study 'other'")])
def test_results_from_other_data_are_refused(tmp_path, root, study, gene, cluster, donors, says):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    table = tmp_path / "clusters.csv"
    pd.DataFrame({"cell_id": [f"{f}_{c}" for f in (1, 2) for c in range(1, 101)], "cluster": 1}).to_csv(table, index=False)
    package = signed(tmp_path / "markers", study, "markers_jazzpanda",
                     {"gene": [gene], "top_cluster": [cluster], "glm_coef": [1.0], "pearson": [.5], "max_gg_corr": [.5], "max_gc_corr": [.5]},
                     {gene: "tested"}, {"sample": ["Hoang Mai", "Okafor Ben"], "donor": list(donors)})
    with pytest.raises(ConversionRefused, match=says):
        load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12), stated={},
             study_id="s", clusters=table, packages=[package], **SAID)
    assert left_in(root) == []


def test_a_gene_is_left_out_only_when_no_result_tested_it(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    who = {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["a", "b"]}
    markers = signed(tmp_path / "markers", "s", "markers_jazzpanda",
                     {"gene": ["CD3E"], "top_cluster": ["1"], "glm_coef": [1.0], "pearson": [.5], "max_gg_corr": [.5], "max_gc_corr": [.5]},
                     {"CD3E": "tested", "NEGR1": "not tested"}, who)
    sets = signed(tmp_path / "sets", "s", "genesets_jazzpanda",
                  {"gene_set": ["X"], "cluster": ["1"], "test_statistic": [4.1], "p_value": [.0001], "p_adj_bh": [.001],
                   "n_overlap": [1], "geneset_size": [100], "genes_tested": [1], "genes_selected": ["EPCAM"]},
                  {"EPCAM": "tested", "CD3E": "not tested"}, who)
    ok = Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12)
    for i, packages in enumerate(([markers, sets], [sets, markers])):     # whichever comes last
        if i:
            (tmp_path / "root" / "studies" / "s").rename(tmp_path / "first")
        study, _ = load(p, ok, stated={}, study_id="s", packages=packages, **SAID)
        assert list(pd.read_parquet(study.inputs / "panel.parquet").gene) == ["CD3E", "EPCAM"]
        assert pd.read_csv(study.inputs / "left_out.csv").set_index("gene").why.to_dict() == {
            "NEGR1": "was measured, but not tested", "KRT8": "was measured, but is in no result of this study"}


def test_a_result_the_build_cannot_read_is_kept_and_said(tmp_path, monkeypatch):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    package = signed(tmp_path / "markers", "s", "markers_jazzpanda",
                     {"gene": ["CD3E"], "top_cluster": ["1"], "glm_coef": [1.0], "pearson": [.5], "max_gg_corr": [.5], "max_gc_corr": [.5]},
                     {"CD3E": "tested"}, {"sample": ["one", "two"], "donor": ["P1", "P2"]})
    monkeypatch.setattr("panoscope.methods.recognise", lambda table: None)
    study, notes = load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12), stated={},
                        study_id="s", packages=[package], **SAID)
    said = "\n".join(notes)
    assert "are kept with the study and shown as they are. Only jazzPanda's markers get a confidence band" in said
    assert "No file says which cluster each cell is in" in said
    assert "groups.csv names samples that the files do not: one, two" in said
    assert (study.inputs / "packages/marker-analysis__markers_jazzpanda/results.csv").is_file()
    assert not (study.inputs / "markers_top.csv").exists()


def test_a_second_marker_method_is_kept_beside_the_marker_table_never_over_it(tmp_path):
    """The build reads one marker table. Seurat's, copied over jazzPanda's, would leave a study that cannot open."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    who = {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]}
    jazz = signed(tmp_path / "jazz", "s", "markers_jazzpanda",
                  {"gene": ["CD3E"], "top_cluster": ["1"], "glm_coef": [1.0], "pearson": [.5], "max_gg_corr": [.5], "max_gc_corr": [.5]},
                  {"CD3E": "tested"}, who)
    seurat = signed(tmp_path / "seurat", "s", "markers_findmarkers",
                    {"gene": ["CD3E"], "cluster": ["1"], "avg_log2FC": [1.0], "pct.1": [.5], "pct.2": [.1], "p_val": [.01], "p_val_adj": [.01]},
                    {"CD3E": "tested"}, who)
    study, notes = load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12), stated={},
                        study_id="s", packages=[jazz, seurat], **SAID)
    assert (study.inputs / "markers_top.csv").read_text() == (jazz / "results.csv").read_text().replace("CD3E,1,", "CD3E,c1,")
    assert any(n.startswith("The markers_findmarkers results are kept with the study") for n in notes)
    assert (study.inputs / "packages/marker-analysis__markers_findmarkers/results.csv").is_file()


def limma_only(tmp_path, cluster="1"):
    """A new study whose only result is another method's markers."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    table = tmp_path / "clusters.csv"
    pd.DataFrame({"cell_id": [f"{f}_{c}" for f in (1, 2) for c in range(1, 101)], "cluster": [1] * 100 + [2] * 100}).to_csv(table, index=False)
    package = signed(tmp_path / "markers", "s", "markers_limma",
                     {"gene": ["CD3E", "EPCAM"], "cluster": [cluster, "2"], "logFC": [1.0, 2.0], "AveExpr": [1.0, 1.0], "t": [3.0, 9.0],
                      "P.Value": [.01, .001], "adj.P.Val": [.01, .002]},
                     {"CD3E": "tested", "EPCAM": "tested"}, {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]})
    return load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12),
                stated={"tissue": "human lung"}, study_id="s", clusters=table, packages=[package], **SAID)


def test_a_study_with_only_another_methods_markers_still_knows_its_clusters(tmp_path):
    from panoscope.agents.evidence import Book

    study, _ = limma_only(tmp_path)
    book = Book(study)
    assert study.units == book.units == ("c1", "c2")
    assert [book.row(i).names[0] for i in book.row_ids("marker-analysis", "c2")] == ["EPCAM"]


def test_a_result_about_clusters_that_no_cell_belongs_to_is_refused(tmp_path, root):
    with pytest.raises(ConversionRefused, match="clusters that no cell belongs to: 0. The cells have c1, c2"):
        limma_only(tmp_path, cluster="0")                  # counted from 0 in one file, and from 1 in the other
    assert left_in(root) == []


# ---- results that come weeks later ----------------------------------------------------------- #
def sets(d: Path, study, **kw) -> Path:
    """jazzPanda's gene sets for the cosmx folder. They tested KRT8, which the markers did not."""
    return signed(d, study, "genesets_jazzpanda",
                  {"gene_set": ["HALLMARK_X", "HALLMARK_Y"], "cluster": ["1", "2"], "test_statistic": [4.1, 3.2], "p_value": [.0001, .005],
                   "p_adj_bh": [.001, .01], "n_overlap": [2, 2], "geneset_size": [100, 90], "genes_tested": [2, 2],
                   "genes_selected": ["CD3E,NEGR1", "EPCAM,KRT8"]},
                  dict.fromkeys(["CD3E", "EPCAM", "NEGR1", "KRT8"], "tested") | dict.fromkeys(["NegPrb01", "NegPrb02"], "control"),
                  {"cell_id": CELLS, "sample": np.repeat(["Hoang Mai", "Okafor Ben"], 100), "donor": np.repeat(["P1", "P2"], 100),
                   "cluster": np.tile(["1", "2"], 100)}, **kw)


def limma(d: Path, study) -> Path:
    """Another method's markers, which say of no cell which cluster it is in."""
    return signed(d, study, "markers_limma",
                  {"gene": ["CD3E"], "cluster": ["1"], "logFC": [1.0], "AveExpr": [1.0], "t": [3.0], "P.Value": [.01], "adj.P.Val": [.01]},
                  {"CD3E": "tested"}, {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]})


def lung(p: Proposal, clustered="joint", **kw):
    """The study "s", from a look at the cosmx folder."""
    return load(p, Confirmed(4, 2, "pixel", {"Hoang Mai": "P1", "Okafor Ben": "P2"}, um_per_pixel=0.12),
                stated={"tissue": "human lung", "clustering_mode": clustered}, study_id="s", **kw, **SAID)


def test_results_added_later_make_the_study_that_all_at_once_makes(tmp_path):
    def content(study):
        """All but the record of the checks and spatial.zarr, which keeps no cluster that came later."""
        return {n: pd.read_parquet(study.dir / n).to_dict() if n.endswith(".parquet") else b for n, b in tree(study.dir).items()
                if not n.startswith("spatial.zarr") and n != "inputs/conversion.json"}

    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    one, two = markers(tmp_path / "markers", "s"), sets(tmp_path / "sets", "s")
    study, _ = lung(p, packages=[one, two])
    at_once = content(study)
    study.dir.rename(tmp_path / "at once")

    study, _ = lung(p)
    assert study.units == ()
    said = add(study, packages=[one])
    assert study.units == ("c1", "c2") and any("whether the samples agree was not assessed" in n for n in said)
    assert said[-1].startswith("Now build s") and list(pd.read_csv(study.inputs / "left_out.csv").gene) == ["KRT8"]
    add(study, packages=[two])                                          # it tested KRT8, so KRT8 is on the panel again
    later = content(study)
    assert pd.read_csv(study.inputs / "left_out.csv").empty and later.pop("inputs/left_out.csv") and later == at_once
    before = tree(study.dir)
    assert not any(n.startswith("Now build") for n in add(study, packages=[one, two])) and tree(study.dir) == before      # a second time
    build("s")
    assert (study.interp / "clusters" / "c1.json").is_file() and (study.interp / "enrichment" / "c1.json").is_file()
    # A result that the build does not read leaves what was built as it is, the manifest included.
    built, said = tree(study.dir), add(study, packages=[limma(tmp_path / "limma", "s")])
    assert not any(n.startswith("Now build") for n in said) and built.items() <= tree(study.dir).items()


def test_nothing_that_a_study_has_is_replaced_and_a_refusal_leaves_it_as_it_was(tmp_path, root):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, clusters=clusters_table(tmp_path))
    good, swapped = markers(tmp_path / "good", "s"), markers(tmp_path / "swapped", "s", clusters=("2", "1"))

    def refused(says, **given):
        before = tree(study.dir)
        with pytest.raises(ConversionRefused, match=says) as e:
            add(study, **given)
        assert tree(study.dir) == before and sorted(left_in(root)) == ["mappings", "studies"] and ".loading-" not in str(e.value)

    refused("give the folder of a signed result")
    refused("already have clusters, and they are not replaced", clusters=tmp_path / "clusters.csv")
    refused("puts 200 of 200 cells in another cluster than s does", packages=[swapped])
    refused("puts 200 of 200 cells in another cluster than s does", packages=[sets(tmp_path / "sets", "s"), swapped])  # nor the first
    refused("this package is for study 'other'", packages=[markers(tmp_path / "other", "other")])
    (study.inputs / "markers_top.csv").write_text("gene,top_cluster,glm_coef,pearson,max_gg_corr,max_gc_corr\nCD3E,2,9,1,1,1\n")
    refused("s already has a table markers_top.csv, and it does not come from", packages=[good])
    (study.inputs / "markers_top.csv").unlink()
    add(study, packages=[good])
    refused("s already has a different markers_jazzpanda result at .*root/studies/s/inputs",
            packages=[markers(tmp_path / "again", "s", dropped=[("KRT8", "too few counts")])])


def test_clusters_can_come_after_the_results(tmp_path, root):
    """A result need not say which cluster each cell is in. The table has to fit the cells and the results."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, packages=[limma(tmp_path / "limma", "s")])
    before, table = tree(study.dir), tmp_path / "clusters.csv"
    assert study.units == ("c1",)                                       # all that is known of them, until the table comes
    for ids, cluster, says in [(CELLS, 0, "clusters that no cell belongs to: c1. The cells have c0"), (["9_9"], 1, "1 of 1 clustered cells are not"),
                               ([*CELLS, "9_9"], 1, "1 of 201 clustered cells are not among the counted cells"), (CELLS + CELLS, 1, "cell ids repeat")]:
        pd.DataFrame({"cell_id": ids, "cluster": cluster}).to_csv(table, index=False)
        with pytest.raises(ConversionRefused, match=says):
            add(study, clusters=table)
        assert tree(study.dir) == before
    pd.DataFrame({"cell_id": CELLS[:150], "cluster": [1, 2, 10] * 50}).to_csv(table, index=False)
    [script] = study.inputs.glob("packages/*/script.R")
    signed = script.read_bytes()
    script.write_text("changed()")
    with pytest.raises(ConversionRefused, match="is not what R signed: script.R was changed"):
        add(study, clusters=table)
    script.write_bytes(signed)
    said = add(study, clusters=table)
    assert "50 of 200 cells have no cluster" in said[0] and study.units == ("c1", "c2", "c10")
    assert json.loads((study.inputs / "conversion.json").read_text())["clusters_from"]["file"] == "clusters.csv"
    build("s")
    assert len(pd.read_parquet(study.viz / "aggregates" / "dotplot.parquet").cluster.unique()) == 3


def test_a_result_for_one_sample_does_not_drop_the_cells_of_the_other(tmp_path):
    """A cell without a cluster is left out for good. So a result that names the clusters of one sample is refused as the
    source of all clusters, and beside one that names more it is not asked."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    half = signed(tmp_path / "half", "s", "markers_limma",
                  {"gene": ["CD3E"], "cluster": ["1"], "logFC": [1.0], "AveExpr": [1.0], "t": [3.0], "P.Value": [.01], "adj.P.Val": [.01]},
                  {"CD3E": "tested"}, {"cell_id": CELLS[:100], "sample": "Hoang Mai", "donor": "P1", "cluster": ["1", "2"] * 50})
    study, _ = lung(p)
    with pytest.raises(ConversionRefused, match="gives no cluster to any cell of Okafor Ben, and those cells would be left out for good"):
        add(study, packages=[half])
    add(study, packages=[half, markers(tmp_path / "all", "s")])
    assert len(pd.read_parquet(study.viz / "cells.parquet")) == 200 and study.units == ("c1", "c2")


def test_a_cluster_with_no_marker_of_its_own_is_named(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    pd.DataFrame({"cell_id": CELLS, "cluster": [1, 2, 3, 3] * 50}).to_csv(tmp_path / "clusters.csv", index=False)
    study, _ = lung(p, clusters=tmp_path / "clusters.csv")
    pack = signed(tmp_path / "m", "s", "markers_jazzpanda",                   # numbers, and no gene without a cluster
                  {"gene": ["CD3E", "EPCAM"], "top_cluster": [1, 2], "glm_coef": [3.1, 2.2], "pearson": [.8, .7], "max_gg_corr": [.5, .5],
                   "max_gc_corr": [.8, .7]}, {"CD3E": "tested", "EPCAM": "tested", "NEGR1": "not tested", "KRT8": "not tested"},
                  {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]})
    assert any(n.startswith("No marker is assigned to c3, so the pages do not list") for n in add(study, packages=[pack]))
    build("s")
    assert sorted(f.name for f in (study.interp / "clusters").iterdir()) == ["c1.json", "c2.json"]
    book = Book(study)                                                       # it is in the data, and nobody may read that it is not
    assert list(book.unmarked) == ["c3"] and "c3 has 100 cells" in book.unmarked["c3"]
    said = [x.text for x in written(Context(book, unit="c1"), "what is c3?", "c1")]
    assert said == [book.unmarked["c3"]]                                     # and nothing about the cluster on screen
    assert not hidden_now(study)                                             # no label came with it, so none is being kept back


def test_a_cluster_name_of_one_sample_does_not_stand_for_another_samples(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, "independent", packages=[markers(tmp_path / "m", "s")])
    [why] = platforms.for_study(study).validate(study)
    assert why.startswith("each sample was clustered by itself, so cluster c1, c2 of one sample is not the same cluster in another")
    with pytest.raises(SystemExit, match="each sample was clustered by itself"):
        build("s")
    study.dir.rename(tmp_path / "shared")
    pd.DataFrame({"cell_id": CELLS, "cluster": ["a1"] * 100 + ["b1"] * 100}).to_csv(tmp_path / "clusters.csv", index=False)
    study, _ = lung(p, "independent", clusters=tmp_path / "clusters.csv")      # names of their own: nothing is mixed up
    assert platforms.for_study(study).validate(study) == []


def test_a_table_the_build_reads_by_name_is_on_the_checklist_when_it_cannot_be_read(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, packages=[markers(tmp_path / "m", "s")])
    (study.inputs / "enrichment.csv").write_bytes(b"\xff\xfe\x00")
    assert platforms.for_study(study).validate(study) == [
        "enrichment.csv cannot be read as a table. Replace it, or take it out of the folder"]


def test_twelve_donors_keep_the_numbers_they_were_given():
    given = {f"sample {i}": f"D{i}" for i in range(12, 0, -1)}
    assert donor_codes(given) == {f"D{i}": f"D{i:02}" for i in range(1, 13)}


@pytest.mark.req("ARCH-6.3-06")
def test_a_cluster_keeps_the_id_that_its_name_was_given():
    ids = cluster_ids(["10", "2", "C3", "Cluster 4", "leiden_5", "06", "T cells", "3_1", "B cells"], {})
    assert ids == {"2": "c2", "C3": "c3", "Cluster 4": "c4", "leiden_5": "c5", "06": "c6", "10": "c10", "3_1": "c1", "B cells": "c7", "T cells": "c8"}
    assert cluster_ids(["11", "Mast cells", "c2", "c10"], ids) == ids | {"11": "c11", "Mast cells": "c9"}
    assert cluster_ids(["1"], {"Tumor": "c1"}) == {"Tumor": "c1", "1": "c2"}
    assert cluster_ids(["K562", "HEK293"], {}) == {"HEK293": "c1", "K562": "c2"}                 # cell lines, not numbers
    assert cluster_ids(["1.0", "3.0", "3.1"], {}) == {"1.0": "c1", "3.0": "c3", "3.1": "c2"}     # 1.0 is how pandas writes 1 beside an empty field


@pytest.mark.req("ARCH-6.3-06")
def test_every_column_of_a_result_that_names_a_cluster_names_it_as_the_study_does(root):
    """1 is not c1 where the files call c1 Tumor: that result is about other clusters, and nobody would be told."""
    study = Study("s", root)
    study.dir.mkdir(parents=True)
    (study.dir / "manifest.json").write_text(json.dumps({"clusters": ["c1", "c2", "c3"], "cluster_names": {"Tumor": "c1", "T cells": "c2", "3": "c3"}}))
    assert [study.cluster(n) for n in ("Tumor", "3", "c3", "C3", "c1", "1", "Stroma", "NoSig")] == ["c1", "c3", "c3", "c3", "c1", "1", "Stroma", "NoSig"]
    for method, row, says in (
            ("markers_limma", {"gene": "KIT", "cluster": "Tumor", "logFC": "1"}, {"c1"}),
            ("domains_banksy", {"banksy_domain": "1", "composition": "T cells;Tumor;Stroma", "n_cells": "9"}, {"c2", "c1", "Stroma"})):
        p = results.in_study(planted(method, [row], genes=["KIT"], groups={"cell_id": ["a"], "sample": ["x"], "cluster": ["T cells"]}), study)
        [r] = read(p.spec, p.results)
        assert {r.unit, *(e.id for e in r.subject.entities() if e.kind is EntityKind.CELL_TYPE)} - {""} == says, method
        assert list(p.groups.cluster) == ["c2"]


@pytest.mark.req("ARCH-6.3-06")
@pytest.mark.parametrize("names", [("1", "2"), ("T cells", "Tumor")])
def test_a_conversation_is_checked_whatever_the_files_call_a_cluster(tmp_path, monkeypatch, names):
    """In a study with the clusters 1 to 9, "MS4A1 marks this cluster" was shown on the cluster that it does not mark, "cluster 8"
    was no cluster to any check, and the guard let a row of cells through."""
    from panoscope.cases.session import Session
    from tests.cases.test_session import say, yes

    monkeypatch.setenv("PANOSCOPE_CONTEXT_DIR", str(tmp_path / "context"))
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, packages=[markers(tmp_path / "m", "s", clusters=names)])
    build("s")

    def turn(asked, text, unit="c1", evidence="CD3E@c1"):
        """What was shown, and what the model read. It sends the same answer again when the first one is refused."""
        reply = say(Statement(kind="inference", text=text, direction="neutral", about=[unit], evidence=[evidence], premises=[]))
        lead = scripted(reply, reply)
        s = Session(study, models(case_lead=lead, claim_checker=yes()), by="Ana")
        with cfg.use_study(study):
            row = s.say(asked, unit=unit)
        return " ".join(i["text"] for i in row["shown"]), str(lead.seen)

    # What is true is shown, by any way of naming the cluster. What is false goes back, and is not shown.
    for true, at in (("CD3E marks cluster 1, which fits these cells.", ()), ("EPCAM marks this cluster, so look at it first.", ("c2", "EPCAM@c2"))):
        assert true in turn("What do the markers say?", true, *at)[0]
    for false in ("EPCAM marks cluster 1, which fits these cells.", "EPCAM marks this cluster, which fits these cells."):
        assert "EPCAM marks" not in turn("What do the markers say?", false)[0]
    # A name in words is the supplied call: hidden from the model and from the reader until somebody asks for it.
    if names[0] == "T cells":
        shown, read = turn("Is the call of this cluster right?", "Its supplied call is T cells.")
        assert "stays hidden until you ask to see it" in shown and "T cells" not in shown and "Tumor" not in shown + read
    assert [study.label_for(u) for u in study.units] == (list(names) if names[0] == "T cells" else ["not yet called"] * 2)
    # The guard knows a row of the table of cells by its cluster.
    assert Guard.for_study(study).finds("1_7,105.25,1005.75,c1\n1_8,115.25,1005.75,c2")


@pytest.mark.req("ARCH-6.3-07")
def test_a_teams_own_c1_is_not_read_as_the_id_that_a_name_was_given_here(tmp_path, root):
    """The table of cells says T cells and Tumor, which became c1 and c2. The team's result said c1 and c2 too, and its c1 was the
    tumour: its markers stood at the T cells, and nobody was told."""
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    words, ids = tmp_path / "words.csv", tmp_path / "ids.csv"
    pd.DataFrame({"cell_id": CELLS, "cluster": ["Tumor", "T cells"] * 100}).to_csv(words, index=False)
    pd.DataFrame({"cell_id": CELLS, "cluster": ["c1", "c2"] * 100}).to_csv(ids, index=False)
    own = signed(tmp_path / "own", "s", "markers_limma",
                 {"gene": ["CD3E"], "cluster": ["c2"], "logFC": [1.0], "AveExpr": [1.0], "t": [3.0], "P.Value": [.01], "adj.P.Val": [.01]},
                 {"CD3E": "tested"}, {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]})
    named = markers(tmp_path / "named", "s", clusters=("T cells", "Tumor"))
    no_cells = signed(tmp_path / "no cells", "s", "markers_jazzpanda",
                      {"gene": ["CD3E", "EPCAM"], "top_cluster": ["T cells", "Tumor"], "glm_coef": [3.1, 2.2], "pearson": [.8, .7],
                       "max_gg_corr": [.5, .5], "max_gc_corr": [.8, .7]}, {"CD3E": "tested", "EPCAM": "tested"},
                      {"sample": ["Hoang Mai", "Okafor Ben"], "donor": ["P1", "P2"]})
    given = "In this study these are IDs that Panoscope gave: "
    with pytest.raises(ConversionRefused, match=f"the markers_limma results are about clusters that are called c2. {given}c2 is Tumor. Nobody can tell"):
        lung(p, clusters=words, packages=[own])
    with pytest.raises(ConversionRefused, match=f"the markers_limma results are about clusters that are called c2. {given}c2 is Tumor"):
        lung(p, packages=[named, own])
    # Where no file says which cluster a cell is in, the packages are compared with each other.
    with pytest.raises(ConversionRefused, match="the markers_limma package has results for the clusters 1, and the marker table for T cells, Tumor. "
                                                "They have none in common"):
        lung(p, packages=[no_cells, limma(tmp_path / "counted", "s")])
    assert left_in(root) == []

    study, said = lung(p, packages=[no_cells])
    assert study.cluster_names == {"T cells": "c1", "Tumor": "c2"} and not any("read as" in n for n in said)
    before = tree(study.dir)
    with pytest.raises(ConversionRefused, match=f"ids.csv is about clusters that are called c1, c2. {given}c1 is T cells, c2 is Tumor"):
        add(study, clusters=ids)
    assert tree(study.dir) == before
    # A result that comes later may have been made from this study, whose pages show these IDs. It is read by them, and says so.
    said = add(study, packages=[own])
    mind = "c2 was read as the cluster that this study calls so. If the team counted its clusters itself, these results stand at the wrong ones."
    assert f"In {own}, {mind}" in said
    assert [c for c in Book(study).cautions("marker-analysis") if "read as" in c] == [f"In the limma result, {mind}"]


@pytest.mark.parametrize("clusters, calls", [(("B", "NK"), ["B", "NK"]), (("T", "Mono"), ["Mono", "T"]), (("A", "B"), ["not yet called"] * 2)])
def test_b_and_t_are_cell_types_beside_others_and_letters_beside_a(tmp_path, clusters, calls):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, packages=[markers(tmp_path / "m", "s", clusters=clusters)])
    assert [study.label_for(u) for u in study.units] == calls


def test_two_clusters_of_one_file_are_never_taken_together(tmp_path):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    pd.DataFrame({"cell_id": CELLS, "cluster": ["1", "c1"] * 100}).to_csv(tmp_path / "clusters.csv", index=False)
    with pytest.raises(ConversionRefused, match="the table of cells has a cluster 1 and a cluster c1, which Panoscope cannot tell apart"):
        lung(p, clusters=tmp_path / "clusters.csv")


def test_a_study_made_by_hand_is_not_built_while_its_clusters_have_other_names(study_builder):
    study_builder("s")
    study = Study("s", study_builder.root)
    table = study.inputs / "markers_top.csv"
    table.write_text(re.sub(r",c(\d+),", r",\1,", table.read_text()))
    man = study.dir / "manifest.json"
    man.write_text(json.dumps(json.loads(man.read_text()) | {"clusters": [u[1:] for u in study.units]}))
    clear_cache()
    with pytest.raises(SystemExit, match="this study calls its clusters 1, 2.* so each has to be called c and a number, as in c1"):
        build("s")


@pytest.mark.parametrize("name", ["T/NK cells", "../../../../escaped"])
def test_the_name_of_a_cluster_is_never_a_path(tmp_path, monkeypatch, name):
    from panoscope.cases.session import Session

    monkeypatch.setenv("PANOSCOPE_CONTEXT_DIR", str(tmp_path / "context"))
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p, packages=[markers(tmp_path / "m", "s", clusters=(name, "B cells"))])
    build("s")
    [unit] = [u for u in study.units if study.label_for(u) == name]
    Session(study).decide(unit, "override", label="T cell", basis="our own stain")
    assert not [f for f in tmp_path.rglob("*") if re.search("escaped|cells.*json", f.name)]


def test_an_addition_that_broke_off_is_finished_by_adding_the_same_again(tmp_path, monkeypatch):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p)
    move, moved = Path.replace, []

    def until(n):
        def replace(self, to):
            moved.append(self)
            if len(moved) > n:
                raise OSError("no space left")
            return move(self, to)
        moved.clear()
        monkeypatch.setattr(Path, "replace", replace)

    # First KRT8 leaves the panel, because the markers did not test it. Then the gene sets bring it back.
    for i, given in enumerate((dict(packages=[markers(tmp_path / "markers", "s")], clusters=clusters_table(tmp_path)),
                               dict(packages=[sets(tmp_path / "sets", "s")]))):
        shutil.copytree(study.dir, before := tmp_path / f"before {i}")
        until(99)
        add(study, **given)
        whole, steps = tree(study.dir), len(moved)
        assert steps == (7, 3)[i]
        for n in range(steps):
            shutil.rmtree(study.dir)
            shutil.copytree(before, study.dir)
            until(n)
            with pytest.raises(OSError):
                add(study, **given)
            until(99)
            add(study, **given)
            assert tree(study.dir) == whole, n


def test_an_unfinished_study_says_what_is_missing_and_a_command_adds_it(tmp_path, capsys):
    p, _ = proposed(cosmx(tmp_path / "raw"), cosmx_mapping())
    study, _ = lung(p)
    [missing] = platforms.for_study(study).validate(study)              # as the checklist says it, and as the build does
    assert missing.startswith("s was loaded from raw data. It has no clusters yet, and no method result that names one")
    assert "panoscope results import <package> --clusters <table> --study s, or the upload page" in missing
    with pytest.raises(SystemExit) as e:
        build("s")
    assert str(e.value) == f"[panoscope] s was not built: {missing}"
    with pytest.raises(SystemExit, match="nothing was added: give the folder of a signed result, a table of clusters, or both"):
        cli.main(["results", "import", "--study", "s"])
    package, table = limma(tmp_path / "limma", "s"), clusters_table(tmp_path)
    capsys.readouterr()
    assert cli.main(["results", "import", str(package), "--clusters", str(table), "--study", "s"]) == 0
    said = capsys.readouterr().out
    assert "added to s" in said and "panoscope build --study s" in said
    build("s")


def test_a_study_with_its_own_tables_keeps_a_result_beside_them(tmp_path, root, capsys):
    """Such a study was not made from raw data. What `results import` does to it is what it always did."""
    study = Study("own", root)
    study.inputs.mkdir(parents=True)
    pd.DataFrame({"gene": ["CD3E", "EPCAM", "NEGR1", "KRT8"]}).to_parquet(study.inputs / "panel.parquet")
    (study.inputs / "markers_top.csv").write_text("gene,top_cluster,glm_coef,pearson,max_gg_corr,max_gc_corr\nCD3E,1,9,1,1,1\nEPCAM,2,8,1,1,1\n")
    (study.dir / "manifest.json").write_text('{"dataset_id": "own", "platform": "Xenium", "clusters": ["1", "2"]}')
    before, package = tree(study.dir), str(markers(tmp_path / "markers", "own"))
    with pytest.raises(SystemExit, match="own was not made from raw data. It came with its own clusters, and they are not replaced"):
        cli.main(["results", "import", package, "--clusters", str(clusters_table(tmp_path)), "--study", "own"])
    assert tree(study.dir) == before
    assert cli.main(["results", "import", package, "--study", "own"]) == 0
    after = tree(study.dir)
    assert capsys.readouterr().out.strip() == f"imported to {study.inputs / 'packages' / 'marker-analysis__markers_jazzpanda'}"
    assert before.items() <= after.items() and all(n.startswith("inputs/packages/") for n in after.keys() - before.keys())


# ---- the real demo folder ----------------------------------------------------------------------- #
REPO = Path(__file__).resolve().parents[2]
RAW = next((d for d in (REPO / "Raw_data_Xenium_hbreast_sample1",
                        REPO / "data/xenium_human_breast_cancer/Xenium_human_breast_samples/Xenium_hbreast_sample1") if d.is_dir()),
           REPO / "no raw demo folder")


@pytest.mark.skipif(not RAW.is_dir(), reason="the raw demo folder is not on this machine")
def test_the_real_demo_folder_agrees_with_the_existing_study(tmp_path):
    known = REPO / "data" / "studies" / "xenium_hbreast_sample1"
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in RAW.rglob("*")}
    p = propose(RAW)
    assert p.came_from == "a standard reader" and not p.problems
    study, notes = load(p, Confirmed(313, 228, "micrometre", {"sample1": "donor1"}), clusters=known / "viz" / "cells.csv",
                        stated={"tissue": "human breast cancer"}, **SAID)
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in RAW.rglob("*")} == before

    # The instrument measured 313 genes: the study's 280, and the 33 the vendor's panel file marks
    # Custom. The study holds what was analysed, so it is a subset here and never an equal set.
    mine, theirs = (pd.read_parquet(d / "inputs/panel.parquet").set_index("gene") for d in (study.dir, known))
    assert len(theirs) == 280 and set(mine.index) - set(theirs.index) == set(mine.index[mine.annotation == "Custom"])
    pd.testing.assert_frame_equal(mine.loc[theirs.index], theirs, check_dtype=False)

    # 167,780 cells were segmented and 158,379 of them have a cluster, as in the study.
    assert "9,401 of 167,780 cells have no cluster" in notes[0]
    cells, old = (pd.read_csv(d / "viz/cells.csv").set_index("cell_id") for d in (study.dir, known))
    pd.testing.assert_frame_equal(cells.loc[old.index, ["cluster", "x", "y"]], old[["cluster", "x", "y"]], atol=1e-6)
    assert len(cells) == len(old) == 158_379
    log, was = (pd.read_parquet(d / "viz/expr.parquet").astype({"cell_id": int}).set_index("cell_id") for d in (study.dir, known))
    assert np.allclose(log.loc[was.index, was.columns], was, atol=1e-4)


def test_one_h5ad_as_scanpy_keeps_it_needs_no_ai(tmp_path):
    import anndata

    n, rng = 60, np.random.default_rng(1)
    obs = pd.DataFrame({"library_id": ["a", "b"] * 30, "patient_id": ["P1", "P2"] * 30, "leiden": pd.Categorical([str(i % 3) for i in range(n)])},
                       index=[f"cell{i}" for i in range(n)])
    a = anndata.AnnData(np.log1p(rng.poisson(2, (n, 4))).astype("float32"), obs=obs, var=pd.DataFrame(index=["KRT7", "LUM", "CD3E", "NegControlProbe_1"]),
                        obsm={"spatial": rng.uniform(0, 500, (n, 2))})
    a.layers["counts"] = rng.poisson(2, (n, 4)).astype("float32")
    (tmp_path / "raw").mkdir()
    a.write_h5ad(tmp_path / "raw" / "my.h5ad")
    m = standard_mapping(tmp_path / "raw")
    assert (m.samples.column, m.samples.donor_column, m.clusters.column) == ("obs/library_id", "obs/patient_id", "obs/leiden")
    assert m.counts.column == "layers/counts" and m.controls.names == ("NegControlProbe_1",)      # never the normalised values
    del a.obsm["spatial"]
    a.write_h5ad(tmp_path / "raw" / "my.h5ad")
    assert standard_mapping(tmp_path / "raw") is None                                       # no place, so a person or the AI has to say
