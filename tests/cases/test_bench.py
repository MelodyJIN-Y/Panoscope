"""The bench: what may run, what a test is handed, and what a later re-check notices.

Two things matter most. A donor is the replicate, whatever the tables call a sample. And a
finished case can be repeated without a model, with every difference named.
"""
import json
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import pytest

from evals.test_library.cases import GENERATORS
from panoscope import tests_library
from panoscope.agent import config as cfg, data
from panoscope.agents.evidence import Book
from panoscope.cases import bench as benches
from panoscope.cases.bench import Bench, cells_read, freeze, recheck, said_of_cells, verdict_of
from panoscope.cases import store
from panoscope.cases.store import Case, CaseError
from panoscope.data.study import Study
from panoscope.pipeline.stages import aggregates
from panoscope.pipeline.stages.validate import validate
from panoscope.platforms.base import as_text
from panoscope.tests_library.base import CannotRun, Outcome
from panoscope.ui import data_access as da
from tests.analyses.planted import holding, planted
from tests.conftest import clear_all_caches, own_viz

DEMO = "xenium_hbreast_sample1"
AT = "2026-01-01T00:00:00+00:00"
RIVAL = {"unit": "c8", "rival": "B_Cells"}
DE, ABUNDANCE, REGIONS = "differential-expression", "differential-abundance", "spatial-domains"
#: sample -> (donor, condition). Ada gave two samples and is still one person.
PEOPLE = {"Ada_1": ("Ada", "treated"), "Ada_2": ("Ada", "treated"), "Ben_1": ("Ben", "treated"),
          "Cat_1": ("Cat", "treated"), "Dan_1": ("Dan", "control"), "Eve_1": ("Eve", "control"),
          "Fay_1": ("Fay", "control")}


@pytest.fixture(scope="module")
def demo():
    study = Study.open(DEMO)
    return study, Book(study)


@pytest.fixture(scope="module")
def tables(demo):
    """The demo's own cells and expression, read once."""
    return Bench(*demo)._tables


@pytest.fixture
def bench(demo, tables, tmp_path, monkeypatch):
    monkeypatch.setattr("panoscope.cases.store.context_dir", lambda: tmp_path)
    study, book = demo
    b = Bench(study, holding(book))
    b.__dict__["_tables"] = tables
    return b


def opened(bench, subject="c8", analysis="marker-analysis"):
    case = Case.open_new(bench.study.id, subject, analysis, evidence=bench.book.fingerprint, at=AT)
    case.explain("B cells", False, "They carry TCL1A.", ["TCL1A@c8"], "investigator", AT)
    return case


def ran(bench, case, test="rival_markers", params=RIVAL):
    case.predict("e1", test, params, "supports", "investigator", AT)
    return bench.run(case, test, params, "investigator")


# ---- running --------------------------------------------------------------------
def test_nothing_runs_before_a_prediction_is_stored(bench, monkeypatch):
    """Refusing to file it is not enough: its answer would already be known, and citable."""
    monkeypatch.setattr(tests_library, "run", lambda *a, **k: pytest.fail("it ran"))
    case = opened(bench)
    with pytest.raises(CaseError, match="state what each explanation predicts"):
        bench.run(case, "rival_markers", RIVAL, "investigator")
    assert not case.of("test")


def test_the_same_request_returns_the_stored_result(bench, monkeypatch):
    case = opened(bench)
    first, again = ran(bench, case)
    assert not again
    monkeypatch.setattr(tests_library, "run", lambda *a, **k: pytest.fail("it ran twice"))
    assert bench.run(case, "rival_markers", dict(reversed(RIVAL.items())), "challenger") == (first, True)
    assert len(case.of("test")) == 1


@pytest.mark.parametrize("test, ways", [
    ("rival_markers", [{"unit": "c8", "rival": "B_Cells"}, {"unit": " c8 ", "rival": "b cells"}, {"unit": "C8", "rival": "B  Cells"}]),
    ("neighbour_bleed", [{"unit": "c8", "gene": "ERBB2"}, {"unit": "c8", "gene": "HER2"}, {"unit": "c8", "gene": "erbb2", "other": ""}]),
    ("same_cell", [{"genes": "TCL1A,LILRA4"}, {"genes": ["LILRA4", "TCL1A"]}, {"genes": "lilra4 tcl1a", "unit": None}]),
    ("few_genes_drive_it", [{"unit": "c1", "gene_set": "HALLMARK_HYPOXIA"}, {"unit": "c1", "gene_set": "hallmark hypoxia"},
                            {"unit": "c1", "gene_set": "Hypoxia"}]),
    ("chance_adjacency", [{"unit": "c1", "other": "c2"}, {"unit": "c1", "other": "c2", "distance_um": "20"}])])
def test_one_question_has_one_key_however_it_is_asked(bench, test, ways):
    """Or a prediction could be made after its result was seen, by asking in other words."""
    assert len({store.test_key(test, bench.clean(test, w)) for w in ways}) == 1, [bench.clean(test, w) for w in ways]
    with pytest.raises(CannotRun):
        bench.clean("chance_adjacency", {"unit": "c1", "other": "c2", "distance_um": "near"})


def test_what_a_cluster_is_called_reaches_a_test_as_a_code_and_a_repeat_uses_the_calls_of_that_day(app_tree, tmp_path, monkeypatch):
    monkeypatch.setattr("panoscope.cases.store.context_dir", lambda: tmp_path / "context")
    study = Study.open(DEMO)
    b = Bench(study, Book(study))
    before = b.calls()
    assert before["doubtful"] == ["c9"] and len(set(before["alike"].values())) == 9
    assert not {t["cell_type"] for t in study.unit_labels.values()} & set(before["alike"].values())       # no label is named
    monkeypatch.setattr("panoscope.pipeline.decisions.current", lambda *_: {
        "c9": {"state": "ACCEPTED", "label": "Mast_Cells"}, "c4": {"state": "OVERRIDDEN", "label": "Tumor"}, "c5": {"state": "DEFERRED"}})
    after = b.calls()
    assert after["doubtful"] == ["c5"] and after["alike"]["c4"] == after["alike"]["c1"]        # the biologist's word counts
    assert b.context("c8").labels["c4"] == after["alike"]["c4"] and "c4" not in b.context("c4").labels
    assert b.context("c8", calls=before).labels["c4"] == before["alike"]["c4"]


def test_the_order_of_rows_in_a_file_changes_nothing(app_tree, tmp_path):
    study = Study.open(DEMO)
    cells = pd.read_csv(study.viz / "cells.csv", dtype=str)
    other = replace(study, data_root=tmp_path) if hasattr(study, "__dataclass_fields__") else study
    other.viz.mkdir(parents=True)
    cells.sample(frac=1, random_state=3).to_csv(other.viz / "cells.csv", index=False)
    one, two = (Bench(s, Book(study))._tables["cells"] for s in (study, other))
    assert one["cell_id"].tolist() == two["cell_id"].tolist()


def test_the_tests_read_a_fair_and_fixed_share_of_a_table_that_is_too_large(app_tree, monkeypatch):
    """All cells of a 5,000-gene panel do not fit in memory. A rare cluster keeps every cell it has, the others give the same
    number, and the values are those of the whole table."""
    study = Study.open(DEMO)
    own_viz(study)
    whole = Bench(study, Book(study))._tables["expression"]
    assert cells_read(study) == (len(whole), len(whole))
    assert said_of_cells(study) == ("A test that needs the genes of single cells reads at most 40,946 of the 158,379 cells: "
                                    "those with exported genes.")                   # at most: 5,000 of them are in no cluster

    monkeypatch.setattr(benches, "MOST_VALUES", 9_000 * whole.shape[1])
    monkeypatch.setattr(benches, "in_pieces", partial(data.in_pieces, values=2_000_000))                  # about 7,000 cells at a time
    b = Bench(study, Book(study))
    some, cluster = b._tables["expression"], b.cells.set_index("cell_id")["cluster"]
    assert len(some) == 9_000 == cells_read(study)[1]
    assert said_of_cells(study).endswith("reads at most 9,000 of the 158,379 cells: an even share of every cluster in every sample.")
    _even(some, whole, cluster)
    pd.testing.assert_frame_equal(some, whole[whole["cell_id"].isin(set(some["cell_id"]))].reset_index(drop=True))
    assert tests_library.run("mixture", b.context("c8"), unit="c8").outcome is not None

    cores = Bench(study, b.book)                                           # each core of an array has a row and a column
    cores.__dict__["cells"] = b.cells.assign(row="3", col="4")
    pd.testing.assert_frame_equal(cores._tables["expression"], some)

    table = study.viz / "expr.parquet"                                     # saved in another order, by another program
    pd.read_parquet(table).sample(frac=1, random_state=1).to_parquet(table, index=False, row_group_size=7_000)
    pd.testing.assert_frame_equal(Bench(study, b.book)._tables["expression"], some)

    told, named = Bench(study, b.book), b.cells[["cell_id", "cluster"]].assign(sample="", donor="")     # only a package names the clusters
    told.__dict__["cells"] = b.cells.assign(cluster="")
    monkeypatch.setattr(Bench, "_groups", lambda *_: [named])
    pd.testing.assert_frame_equal(told._tables["expression"], some)

    named = named.assign(sample=["small" if int(i) % 10 == 0 else "large" for i in named["cell_id"]], donor="D1")       # and the samples
    lots = named.set_index("cell_id")
    _even(Bench(study, b.book)._tables["expression"], whole, lots["sample"] + lots["cluster"])


def _even(some, whole, lots):
    """Each lot keeps all the cells it had, or as many as the one that keeps the most."""
    held, had = (t["cell_id"].map(lots).value_counts() for t in (some, whole))
    share = held.max()
    assert all(held[u] == had[u] if had[u] < share - 1 else share - 1 <= held[u] <= share for u in had.index), (held, had)
    assert (had < share).any() and (had > share).any()


@pytest.mark.parametrize("kept", ["reversed", "shuffled", "by cell", "by cell, which stays", "by sample and cell", "by barcode", "saved again",
                                  "IDs as decimals", "IDs as decimals in text", "IDs as R writes them", "IDs as categories",
                                  "a sample beside the genes"])
def test_how_a_table_was_saved_changes_nothing(app_tree, monkeypatch, kept):
    """The label that pandas keeps beside a row was read as a gene, or said which cell the row was about, and the picture then drew the
    values of others. An ID that R had kept as 1.0 was found in no other table, and every cell was drawn as without the gene."""
    study = Study.open(DEMO)
    table, cells = own_viz(study) / "expr.parquet", study.viz / "cells.parquet"
    genes, whole = data.expr_genes(), Bench(study, Book(study))._tables
    dots = study.viz / "aggregates" / "dotplot.parquet"
    before, t, c = pd.read_parquet(dots), pd.read_parquet(table), pd.read_csv(study.viz / "cells.csv")
    again = {"reversed": lambda x: x[::-1], "shuffled": lambda x: x.sample(frac=1, random_state=1),
             "by cell": lambda x: x.set_index("cell_id"), "by cell, which stays": lambda x: x.set_index("cell_id", drop=False),
             "by sample and cell": lambda x: x.assign(sample="A").set_index(["sample", "cell_id"]),
             "by barcode": lambda x: x.set_index(x["cell_id"].astype(str).rename("barcode")),
             "saved again": lambda x: x[::-1].reset_index(),
             # in one table only: the other one has whole numbers
             "IDs as decimals": lambda x: x if "x" in x else x.assign(cell_id=x["cell_id"].astype(float)),
             "IDs as decimals in text": lambda x: x if "x" in x else x.assign(cell_id=x["cell_id"].astype(float).astype(str)),
             "IDs as R writes them": lambda x: x.assign(cell_id=x["cell_id"].astype(str).replace("100000", "1e+05")) if "x" in x else x,
             "IDs as categories": lambda x: x.assign(cell_id=x["cell_id"].astype(str).astype("category"),
                                                     cluster=x["cluster"].astype("category")) if "x" in x else x,
             "a sample beside the genes": lambda x: x if "x" in x else x.assign(sample="A", cluster="c1")}[kept]
    again(t).to_parquet(table)
    again(c).to_parquet(cells)
    clear_all_caches()
    monkeypatch.setattr(aggregates, "_sets", lambda: [])
    with cfg.use_study(study):
        assert data.expr_genes() == genes and aggregates.run_aggregates(DEMO) == [dots]
    pd.testing.assert_frame_equal(pd.read_parquet(dots), before)
    got = Bench(study, Book(study))._tables
    assert ("sample" in got["cells"]) == (kept == "by sample and cell") and "sample" not in got["expression"]
    for name, was in whole.items():
        pd.testing.assert_frame_equal(got[name][list(was)], was, check_dtype=False)
    monkeypatch.setattr(benches, "MOST_VALUES", 9_000 * whole["expression"].shape[1])
    b = Bench(study, Book(study))
    _even(b._tables["expression"], whole["expression"], b.cells.set_index("cell_id")["cluster"])


@pytest.mark.parametrize("held, names", [
    ([1.0, None, 100000.0], ["1", "100000"]), (["1", "1e+05", "1.2e+07", "007"], ["1", "100000", "12000000", "007"]),
    (["1.0", "1.1", "1.10"], ["1.0", "1.1", "1.10"]), (["1.000e+00", "1.100e+00"], ["1.000e+00", "1.100e+00"]),
    (["123456789012345678.0", " 2"], ["123456789012345678", "2"]), (["", "7.0"], ["", "7"]), (["c1", "7.0"], ["c1", "7.0"]), ([], [])])
def test_a_whole_number_is_one_name_and_any_other_name_stays(held, names):
    assert as_text(pd.Series(held, dtype=None if held else float)).tolist() == names


def test_an_id_that_looks_like_a_number_is_a_name_in_every_table(app_tree):
    """1.1 and 1.10 are cells 1 and 10 of sample 1. Read as numbers they are one cell, and each got the genes of both."""
    study = Study.open(DEMO)
    viz = own_viz(study)
    cells = pd.DataFrame({"cell_id": ["1.1", "1.10", "2.1"], "cluster": ["c1", "c2", "c2"], "x": [0.0, 1.0, 2.0], "y": 0.0})
    genes = pd.DataFrame({"cell_id": ["1.10", "1.1", "2.1"], "EPCAM": [0.0, 4.0, 2.0], "LYZ": [1.0, 0.0, 1.0]})
    (viz / "expr.parquet").unlink()
    cells.to_csv(viz / "cells.csv")                                              # with the labels that pandas writes by itself
    genes.to_csv(viz / "expr.csv")
    clear_all_caches()
    with cfg.use_study(study):
        validate()
        assert data.expr_genes() == ("EPCAM", "LYZ")
        [dots] = aggregates.run_aggregates(DEMO)
        assert da.expr_by_cluster("EPCAM")[["value", "cluster"]].values.tolist() == [[0.0, "c2"], [4.0, "c1"], [2.0, "c2"]]
    held = pd.read_parquet(dots).set_index(["gene", "cluster"])
    assert held["n_cells"].to_dict() == {("EPCAM", "c1"): 1, ("EPCAM", "c2"): 2, ("LYZ", "c1"): 1, ("LYZ", "c2"): 2}
    assert held["mean"].to_dict() == {("EPCAM", "c1"): 4.0, ("EPCAM", "c2"): 1.0, ("LYZ", "c1"): 0.0, ("LYZ", "c2"): 1.0}


def test_a_study_without_expression_says_nothing_of_the_cells_a_test_read(app_tree):
    study = Study.open(DEMO)
    (own_viz(study) / "expr.parquet").unlink()
    assert cells_read(study) == (0, 0) and said_of_cells(study) == "" and Bench(study, Book(study))._tables["expression"] is None


def test_the_evaluation_may_leave_out_predictions_before_tests(bench):
    case = Case.open_new(bench.study.id, "c8", "marker-analysis", evidence=bench.book.fingerprint, at=AT, without=["predictions"])
    case.explain("B cells", False, "They carry TCL1A.", ["TCL1A@c8"], "investigator", AT)
    case.explain("dendritic cells", False, "They carry TCL1A.", ["TCL1A@c8"], "investigator", AT)
    e, _ = bench.run(case, "rival_markers", RIVAL, "investigator")
    assert case.standing()[0]["status"] == "untested" and case.opened["without"] == ["predictions"]
    for x, expects in (("e1", "supports"), ("e2", "argues_against")):
        case.predict(x, "rival_markers", RIVAL, expects, "investigator", AT)
    assert [x["status"] for x in case.standing()] == ["argued against", "survived testing"]


def test_a_test_not_approved_for_the_analysis_does_not_run(bench):
    case = opened(bench)
    with pytest.raises(CannotRun, match="not approved for marker-analysis"):
        ran(bench, case, "shared_total", {"unit": "c8"})


@pytest.mark.parametrize("subject", ["c8", "c8+c6"])
def test_a_test_is_never_handed_the_label_in_question(bench, subject):
    labels = bench.context(subject).labels
    assert set(labels) == set(bench.book.units) - set(subject.split("+"))


# ---- re-checking ----------------------------------------------------------------
@pytest.fixture
def finished(app_tree, tmp_path, monkeypatch):
    """A signed case on its own copy of the study, so a file in it can be changed."""
    monkeypatch.setattr("panoscope.cases.store.context_dir", lambda: tmp_path)
    study = Study.open(DEMO)
    bench = Bench(study, Book(study))
    case = opened(bench)
    ran(bench, case)
    case.append("quote", "literature", dict(
        id="quote:1", quote="Made-up words.", paper="a made-up paper", tissue="breast", species="human", assay="unknown",
        read="abstract", stance="supports", evidence=["LILRA4@c8"]), AT)
    facts = freeze(case, bench)
    case.sign(person="A Person", action="accept", label="Dendritic", basis="", at=AT, facts=facts, verdict=verdict_of(bench.book, "c8"))
    return study, case, facts


def test_freezing_keeps_the_wording_of_everything_cited(finished):
    study, case, facts = finished
    book = Book(study)
    ran_id = case.of("test")[0].data["id"]
    assert set(facts) == {"TCL1A@c8", "LILRA4@c8", ran_id, "quote:1"}
    assert facts["TCL1A@c8"] == book.get("TCL1A@c8").text
    assert facts[ran_id] == case.of("test")[0].data["result"]["summary"]
    assert "Made-up words." in facts["quote:1"] and "abstract only" in facts["quote:1"]


def test_an_untouched_case_comes_out_the_same(finished):
    study, case, _ = finished
    assert recheck(case, study) == []


def test_an_edited_line_is_named(finished):
    study, case, _ = finished
    case.path.write_text(case.path.read_text("utf-8").replace("They carry TCL1A.", "They carry MS4A1."), "utf-8")
    assert recheck(Case(case.path), study) == [
        f"Entry 1 of case {case.id} was changed or taken out after it was written, so nothing in that case can be relied on"]


def test_a_new_version_of_a_test_is_named_and_nothing_else(finished, monkeypatch):
    study, case, _ = finished
    m = tests_library.get("rival_markers")
    monkeypatch.setattr(m, "CARD", replace(m.CARD, version="99"))
    was = case.of("test")[0].data["result"]["version"]
    assert recheck(case, study) == [f"rival_markers(rival=B_Cells, unit=c8): version was {was!r}, now '99'"]


def test_repeating_a_case_does_not_name_a_test_that_would_tell(bench, monkeypatch):
    """The Challenger was told the call, so what it had tried tells it: when that test comes out differently, and when it cannot run."""
    study, asked = bench.study, {"unit": "c8", "rival": "Dendritic"}
    case = Case.open_new(study.id, "c8", "marker-analysis", evidence=bench.book.fingerprint, at=AT)
    case.append("objection", "challenger", dict(kind="rival", text="x", evidence=["TCL1A@c8"], settled_by="rival_markers", withdraw_if="x",
                                                matters="most", id="o1", state="open", tests=[]), AT)
    case.predict("o1", "rival_markers", asked, "supports", "challenger", AT)
    bench.run(case, "rival_markers", asked, "code")
    held = "a test that is held back, because it may give away the supplied call of c8,"
    monkeypatch.setattr(tests_library.get("rival_markers"), "CARD", replace(tests_library.get("rival_markers").CARD, version="99"))
    assert recheck(case, study) == [f"{held} has changed: its version"]
    monkeypatch.setattr(tests_library, "run", lambda *a, **k: (_ for _ in ()).throw(CannotRun("there is no Dendritic list")))
    assert recheck(case, study) == [f"{held} can no longer run"]
    case.reveal(AT, "test")
    assert recheck(case, study) == ["rival_markers(rival=Dendritic, unit=c8) can no longer run: there is no Dendritic list"]


def test_a_changed_number_in_the_study_is_named(finished):
    study, case, facts = finished
    path = study.inputs / "markers_top.csv"
    t = pd.read_csv(path)
    t.loc[t["gene"] == "TCL1A", "glm_coef"] += 1
    t.to_csv(path, index=False)
    out = recheck(case, study)
    assert out[0] == "the study's results have changed since this case was opened"
    assert [x for x in out if x.startswith("TCL1A@c8 read ")] == [
        f"TCL1A@c8 read {facts['TCL1A@c8']!r}, now {Book(study).get('TCL1A@c8').text!r}"]
    assert not any("LILRA4" in x or "quote:1" in x for x in out)


def test_a_changed_confidence_is_named(finished):
    study, case, _ = finished
    path = study.inputs / "markers_top.csv"
    t = pd.read_csv(path)
    t.loc[t["top_cluster"] == "c8", "glm_coef"] /= 100
    t.to_csv(path, index=False)
    was, now = case.decision["verdict"]["band"], verdict_of(Book(study), "c8")["band"]
    assert was != now and f"the confidence rules gave {was}, for Dendritic; now {now}, for Dendritic" in recheck(case, study)


# ---- what a test is handed: a study with no marker result -------------------------
def test_without_a_marker_result_no_probe_is_called_silent_and_no_label_is_called_safe(app_tree):
    """Nobody looked, which is not the same as looking and finding nothing."""
    study = Study.open(DEMO)
    (study.inputs / "markers_top.csv").unlink()
    b = Bench(study, Book(study))
    assert not b.book.builds and set(b.context("c8").labels) == set(b.book.units) - {"c8"}
    assert answer(b, "marker-analysis", "panel_capability", gene="ERBB2").outcome is Outcome.ARGUES_AGAINST
    r = answer(b, ABUNDANCE, "label_sensitivity", unit="c5")
    assert r.outcome is Outcome.SUPPORTS and "c5, whose own label is still in doubt" in r.summary
    assert b._units(opened(b, "c5"), {"rival": "c8"}) == ("c5", "c8")


# ---- what a test says of a cell type or a gene set ---------------------------------
def test_a_test_writes_names_as_people_do_and_its_fact_can_be_cited_for_them(app_tree):
    b = Bench(Study.open(DEMO), Book(Study.open(DEMO)))
    r = answer(b, "marker-analysis", "rival_markers", unit="c8", rival="b cells")
    assert "belong only to B Cells are present in c8" in r.summary and "_" not in r.summary
    assert "B_Cells" in b._names(r)
    assert "for Mast Cells can be used here" in answer(b, "marker-analysis", "panel_capability", cell_type="Mast_Cells").summary


@pytest.mark.req("ARCH-9.5-04")
@pytest.mark.parametrize("analysis, test, settings", [
    ("marker-analysis", "panel_capability", {"gene": "PPARG"}),
    ("marker-analysis", "neighbour_bleed", {"gene": "PPARG", "unit": "c7", "other": "c1"}),
    ("marker-analysis", "same_cell", {"genes": "PPARG,ADIPOQ", "unit": "c7"}),
    ("spatially-variable-genes", "pattern_within_type", {"gene": "PPARG", "unit": "c7"})])
def test_a_test_says_that_a_gene_given_to_no_cluster_was_measured(app_tree, analysis, test, settings):
    b = Bench(Study.open(DEMO), Book(Study.open(DEMO)))
    r = answer(b, analysis, test, **settings)
    assert "PPARG was measured, but jazzPanda gave it to no cluster" in r.summary and "signal" not in r.summary


def test_what_a_panel_could_see_of_a_gene_set_is_counted_by_the_result(app_tree):
    """The result names only the genes that led a score, so a count of those names would say "2 of 2" of a set of 200."""
    b = Bench(Study.open(DEMO), Book(Study.open(DEMO)))
    few = answer(b, "gene-set-analysis", "panel_capability", gene_set="oxidative phosphorylation")
    assert few.outcome is Outcome.SUPPORTS and few.summary == (
        "Only 2 of the 200 genes of Oxidative phosphorylation can be used here; at least 3 are needed. "
        "Oxidative phosphorylation could be present and go unseen.")
    enough = answer(b, "gene-set-analysis", "panel_capability", gene_set="HALLMARK_ALLOGRAFT_REJECTION")
    assert enough.outcome is Outcome.ARGUES_AGAINST
    assert enough.summary == ("17 of the 200 genes of Allograft rejection can be used here, so it could have been seen. "
                              "Not counted: CD80, IL2RA, PRF1, which jazzPanda gave to no cluster.")


# ---- what a test is handed: donors ------------------------------------------------
def cells(people=PEOPLE, grown=()):
    """Fifty cells of each of five clusters in every sample; three times the c5 cells in ``grown``."""
    rng, out = np.random.default_rng(0), []
    for s in people:
        for u in ("c1", "c2", "c3", "c4", "c5"):
            n = 150 if u == "c5" and s in grown else 50
            out.append(pd.DataFrame({"cluster": u, "x": rng.uniform(0, 300, n), "y": rng.uniform(0, 300, n), "sample": s}))
    c = pd.concat(out, ignore_index=True)
    return c.assign(cell_id=[f"cell-{i}" for i in range(len(c))])


def by_sample(people=PEOPLE):
    return [{"sample": s, "donor": d, "condition": k} for s, (d, k) in people.items()]


def by_cell(c, people=PEOPLE, **more):
    return pd.DataFrame({"cell_id": c["cell_id"], "sample": c["sample"], "donor": [people[s][0] for s in c["sample"]],
                         "condition": [people[s][1] for s in c["sample"]], **more})


def with_groups(bench, c, groups, expression=None, method="de_edger"):
    b = Bench(bench.study, holding(bench.book, planted(method, [], groups=groups)))
    b.__dict__["_tables"] = {"cells": c, "expression": expression}
    return b


def answer(bench, analysis, test, **params):
    params = bench.clean(test, params)
    return tests_library.run(test, bench.context("c9", analysis, test, params), **params)


@pytest.mark.req("ARCH-9.7.3-01")
@pytest.mark.parametrize("analysis, test, params", [
    (DE, "replicate_driven", {"unit": "c5", "gene": "CD3E"}), (DE, "composition_shift", {"unit": "c5", "gene": "CD3E"}),
    (DE, "label_sensitivity", {"unit": "c5", "gene": "CD3E"}),
    (ABUNDANCE, "replicate_driven", {"unit": "c5"}), (ABUNDANCE, "shared_total", {"unit": "c5"}),
    (ABUNDANCE, "label_sensitivity", {"unit": "c5"})])
def test_a_planted_change_seen_in_every_person_is_not_doubted(bench, analysis, test, params):
    """c5 grows, and its CD3E rises, in each treated person. Without these tables no test could say so."""
    c = cells(grown=[s for s, (_, k) in PEOPLE.items() if k == "treated"])
    treated = c["sample"].map(lambda s: PEOPLE[s][1] == "treated")
    e = pd.DataFrame({"cell_id": c["cell_id"], "CD3E": np.log1p(np.where(c["cluster"] != "c5", 0.2, np.where(treated, 20, 8)))})
    r = answer(with_groups(bench, c, by_sample(), e), analysis, test, **params)
    assert r.outcome is Outcome.ARGUES_AGAINST, r.summary


@pytest.mark.parametrize("analysis, params", [(DE, {"unit": "c5", "gene": "CD3E"}), (ABUNDANCE, {"unit": "c5"})])
def test_a_change_between_conditions_is_never_asked_to_hold_in_every_person(bench, analysis, params):
    """The untreated would count as failures to agree. A rise in every treated person then "fails", and a rise in one passes."""
    with pytest.raises(CannotRun, match=f"not approved for {analysis}"):
        ran(bench, opened(bench, "c5", analysis), "replicate_agreement", params)


def test_two_samples_of_one_person_are_one_replicate(bench):
    ctx = with_groups(bench, cells(), by_sample()).context("c9", ABUNDANCE)
    assert ctx.samples == ("D1", "D2", "D3", "D4", "D5", "D6")
    n = ctx.abundance.set_index(["sample", "unit"])["n_cells"]
    assert n["D1", "c1"] == 100 and n["D2", "c1"] == 50
    assert ctx.abundance.groupby("condition")["sample"].nunique().to_dict() == {"control": 3, "treated": 3}


@pytest.mark.req("ARCH-9.6-01")
def test_one_person_can_drive_a_change_and_is_named_by_code_only(bench):
    b = with_groups(bench, cells(grown=("Ben_1",)), by_sample())
    r = answer(b, ABUNDANCE, "replicate_driven", unit="c5")
    assert r.outcome is Outcome.SUPPORTS and f"sample {b.donors['Ben']} " in r.summary
    assert not any(name in str(r) + str(b.context("c9", ABUNDANCE).cells.head()) for pair in PEOPLE.items()
                   for name in (pair[0], pair[1][0]))


@pytest.mark.req("ARCH-9.6-01")
def test_no_one_says_who_the_donors_are_so_samples_are_not_used_instead(bench):
    b = Bench(bench.study, bench.book)
    b.__dict__["_tables"] = {"cells": cells(), "expression": None}
    ctx = b.context("c9", ABUNDANCE)
    assert ctx.abundance is None and ctx.by_sample is None and "sample" not in ctx.cells
    r = answer(b, ABUNDANCE, "shared_total", unit="c5")
    assert r.outcome is Outcome.CANNOT_TELL and r.missing == ("cell counts per sample",)


@pytest.mark.parametrize("called, there", [("{}", "{}"), ("{:.1f}", "{}"), ("{}", "{:.1f}"), ("{:.1f}", "{:.1f}")])
def test_what_the_study_was_loaded_with_can_say_who_the_donors_are(bench, tmp_path, called, there):
    """Samples may have numbers, which one table writes as 1 and another as 1.0."""
    study, number = Study(DEMO, tmp_path), {s: i for i, s in enumerate(PEOPLE, 1)}
    study.inputs.mkdir(parents=True)
    pd.DataFrame([(called.format(number[s]), d) for s, (d, _) in PEOPLE.items()], columns=["sample", "donor"]).to_csv(
        study.inputs / "samples.csv", index=False)
    b, held = Bench(study, bench.book), cells()
    b.__dict__["_tables"] = {"cells": data.by_name(held.assign(sample=[there.format(number[s]) for s in held["sample"]])), "expression": None}
    assert answer(b, "marker-analysis", "replicate_agreement", unit="c5").outcome is Outcome.ARGUES_AGAINST
    r = answer(b, ABUNDANCE, "replicate_driven", unit="c5")            # donors, but nobody gave a condition
    assert r.outcome is Outcome.CANNOT_TELL and r.missing == ("the two conditions to compare",)


def test_a_donor_keeps_one_code_whatever_a_package_calls_them(bench, tmp_path):
    """The loader writes D1, D2 for donors. A package made elsewhere may name the same people, and add one more."""
    given = {n: f"D{i}" for i, n in enumerate(sorted({d for d, _ in PEOPLE.values()} - {"Ada"}, reverse=True), 1)}
    study = Study(DEMO, tmp_path)
    study.inputs.mkdir(parents=True)
    pd.DataFrame([(s, given[d]) for s, (d, _) in PEOPLE.items() if d in given], columns=["sample", "donor"]).to_csv(
        study.inputs / "samples.csv", index=False)
    b = Bench(study, holding(bench.book, planted("de_edger", [], groups=by_sample())))
    b.__dict__["_tables"] = {"cells": cells(grown=("Ben_1",)), "expression": None}
    assert b.donors == {"Ada": "D6"} | {c: c for c in given.values()}
    r = answer(b, ABUNDANCE, "replicate_driven", unit="c5")
    assert r.outcome is Outcome.SUPPORTS and f"sample {given['Ben']} " in r.summary


def test_a_person_sampled_under_both_conditions_counts_once_in_each(bench):
    both = {f"{d}_{k}": (d, k) for d in ("Ada", "Ben", "Cat") for k in ("before", "after")}
    b = with_groups(bench, cells(both), by_sample(both))
    ctx = b.context("c9", ABUNDANCE, "replicate_driven")
    assert ctx.abundance.groupby("condition")["sample"].nunique().to_dict() == {"after": 3, "before": 3}
    alone = b.context("c9", "marker-analysis", "replicate_agreement")  # it compares nothing: three people, not six
    assert alone.samples == ("D1", "D2", "D3") and alone.abundance["condition"].isna().all()


def test_two_sections_of_one_person_do_not_lie_on_each_other(bench):
    """Their positions both start at zero. Once both are called D1, they must already be apart."""
    c = cells({"Ada_1": PEOPLE["Ada_1"], "Ada_2": PEOPLE["Ada_2"]})
    c = c[(c["sample"] == "Ada_1") == (c["cluster"] == "c1")]           # c1 in one section, the rest in the other
    r = answer(with_groups(bench, c, by_sample()), "cell-communication", "within_reach", source="c1", target="c2")
    assert dict(r.numbers)["targets_in_reach_pct"] == 0


# ---- what a test is handed: which cells -------------------------------------------
@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_the_cell_table_may_be_either_file_and_its_names_stay_text(bench, tmp_path, kind):
    """Cell 007 and cluster 1 are names: read as numbers, they would match nothing. The session
    also takes from here the names that no model may see."""
    study = Study(DEMO, tmp_path)
    study.viz.mkdir(parents=True)
    t = pd.DataFrame({"cell_id": ["007", "008"], "cluster": ["1", None], "x": [0.0, 1.0], "y": [0.0, 1.0], "sample": [12, 12]})
    getattr(t, f"to_{kind}")(study.viz / f"cells.{kind}", index=False)
    got = Bench(study, bench.book)._tables["cells"]
    assert got["cell_id"].tolist() == ["007", "008"] and got["sample"].tolist() == ["12", "12"]
    assert got["cluster"].iloc[0] == "1" and pd.isna(got["cluster"].iloc[1])


def test_cells_a_team_left_out_still_count_when_the_study_names_their_sample(bench):
    c = cells()
    only_c5 = by_cell(c)[c["cluster"] == "c5"]
    renamed = c.assign(sample=c["sample"].map({s: f"section {i}" for i, s in enumerate(PEOPLE)}))
    n = with_groups(bench, renamed, only_c5).context("c9", DE).abundance
    assert n["n_cells"].sum() == len(c)
    # With no sample in the study's own table, nothing can place them, and a short count is worse than none.
    assert with_groups(bench, c.drop(columns="sample"), only_c5).context("c9", DE).abundance is None


def test_levels_are_means_per_person_with_the_log_undone(bench, tmp_path):
    c = cells()
    e = pd.DataFrame({"cell_id": c["cell_id"], "CD3E": np.log1p(np.where(c["sample"] == "Ada_1", 3.0, 1.0))})
    b = with_groups(bench, c, by_sample(), e)
    v = b.context("c9", DE).by_sample.set_index(["sample", "unit", "gene"])["value"]
    assert v["D1", "c1", "CD3E"] == pytest.approx(2.0) and v["D2", "c1", "CD3E"] == pytest.approx(1.0)
    # Values that came already normalised have a scale nobody stated, so there is no log to undo.
    b.study, b._made = Study(DEMO, tmp_path), {}
    b.study.inputs.mkdir(parents=True)
    (b.study.inputs / "conversion.json").write_text('{"mapping": {"values": "normalised"}}')
    assert b.context("c9", DE).by_sample is None
    assert "per-sample" in answer(b, DE, "replicate_driven", unit="c5", gene="CD3E").missing[0]


@pytest.mark.parametrize("values, scaled, said", [("counts", lambda v: v, Outcome.SUPPORTS), ("normalised", lambda v: v, Outcome.CANNOT_TELL),
                                                  ("normalised", np.sqrt, Outcome.CANNOT_TELL)])
def test_bleed_is_not_judged_on_values_of_an_unknown_scale(bench, tmp_path, values, scaled, said):
    """The amounts of planted bleed. The test undoes a log, so on any other scale it would compare numbers that mean nothing."""
    ctx, asked = GENERATORS["neighbour_bleed"](np.random.default_rng(101), True, 0)
    e = ctx.expression.rename(columns={asked["gene"]: "CD3E"})
    b = with_groups(bench, ctx.cells, by_sample(), e.assign(CD3E=scaled(e["CD3E"])))
    b.study = Study(DEMO, tmp_path)
    b.study.inputs.mkdir(parents=True)
    (b.study.inputs / "conversion.json").write_text(json.dumps({"mapping": {"values": values}}))
    r = answer(b, "marker-analysis", "neighbour_bleed", gene="CD3E", unit="c1")
    assert r.outcome is said, r.summary
    assert said is Outcome.SUPPORTS or "on what scale" in r.summary


def test_a_cell_without_a_cluster_is_kept_but_no_test_sees_it(bench):
    c = cells()
    c.loc[:9, "cluster"] = np.nan
    b = with_groups(bench, c, by_sample())
    assert len(b._tables["cells"]) == len(c)                           # the guard still knows its ID
    ctx = b.context("c9", ABUNDANCE)
    assert len(ctx.cells) == len(c) - 10 and ctx.abundance["n_cells"].sum() == len(c) - 10
    assert with_groups(bench, c.assign(cluster=np.nan), by_sample()).context("c9").cells is None


def test_a_study_loaded_without_clusters_takes_them_from_a_package(bench):
    c = cells()
    bare = c.assign(cluster=np.nan)
    assert with_groups(bench, bare, by_cell(c, cluster=c["cluster"])).context("c9").cells["cluster"].tolist() == c["cluster"].tolist()
    for ours in (bare, None):                                          # nor may another study's names stand in
        ctx = with_groups(bench, ours, by_cell(c, cluster="T cell")).context("c9", ABUNDANCE)
        assert ctx.cells is None and ctx.abundance is None
    assert len(with_groups(bench, None, by_cell(c, cluster=c["cluster"])).context("c9", ABUNDANCE).abundance)


# ---- regions and other results ----------------------------------------------------
def test_a_region_belongs_to_the_method_that_drew_it(bench):
    c = cells()
    side = np.where(c["x"] < 150, "1", "2")
    banksy = planted("domains_banksy", [], groups=by_cell(c, domain=side))
    graphst = planted("domains_graphst", [], groups=by_cell(c, domain=np.where(c["cluster"] == "c1", "1", "3")))
    b = Bench(bench.study, holding(bench.book, banksy, graphst))
    b.__dict__["_tables"] = {"cells": c, "expression": None}
    with pytest.raises(CannotRun, match="BANKSY region 1, BANKSY region 2, GraphST region 1, GraphST region 3"):
        b.clean("domain_or_cell_type", {"domain": "1"})
    assert b.clean("domain_or_cell_type", {"domain": "3"}) == {"domain": "GraphST region 3"}
    assert answer(b, REGIONS, "domain_or_cell_type", domain="GraphST region 1").outcome is Outcome.SUPPORTS
    assert answer(b, REGIONS, "domain_or_cell_type", domain="BANKSY region 1").outcome is Outcome.ARGUES_AGAINST
    assert answer(b, REGIONS, "replicate_agreement", domain="BANKSY region 1").outcome is Outcome.ARGUES_AGAINST


def test_other_results_come_as_one_table_for_each_analysis(bench):
    p = planted("de_edger", [{"gene": "CD3E", "cell_type": "T cell", "contrast": "a vs b", "logFC": -2, "FDR": 0.01}])
    rows = Bench(bench.study, holding(bench.book, p)).context("c8").rows
    assert list(rows) == [DE]
    assert rows[DE].iloc[0][["g", "ct", "statistic", "direction"]].tolist() == ["CD3E", "T cell", -2.0, "down"]
