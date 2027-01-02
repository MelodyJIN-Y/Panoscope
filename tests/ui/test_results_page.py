"""One page for every analysis. What must hold: any declared method can be shown, silence is explained and never a
result, a hidden call is not given away, and an imported result is read only after a person signed it."""
from __future__ import annotations

import pytest

from panoscope import results
from panoscope.agents.evidence import Book
from panoscope.analyses import SPECS
from panoscope.analyses.compare import compare
from panoscope.data.study import Study
from panoscope.ui import results_page as page
from tests.analyses.planted import holding, planted, written
from tests.conftest import clear_all_caches
from tests.journeys.flow import go
from tests.test_ui_cache_keys import CHANGED, built_again
from tests.ui.screen import late, looked, open_app, plain, run, screen_text

DE, DEMO, INVENTED = "differential-expression", "xenium_hbreast_sample1", "synthetic_multisample_fixture"
#: What an invented row names, by role.
NAMES = {"g": "EPCAM", "set": "HALLMARK_HYPOXIA", "member": "EPCAM", "ct": "Dendritic", "contrast": "treated vs control",
         "centre": "Dendritic", "neighbour": "Stromal", "image": "biopsy of A. Person", "ligand": "CXCL12", "receptor": "CXCR4",
         "source": "Dendritic", "target": "Stromal", "hub": "EPCAM", "niche": "1", "component": "Dendritic"}
SIX = {"sample": [f"s{i}" for i in range(6)], "donor": [f"d{i}" for i in range(6)], "condition": ["control"] * 3 + ["treated"] * 3}


@pytest.fixture(scope="module")
def demo():
    return Book(Study.open(DEMO))


def edger(*rows, genes=("EPCAM", "ERBB2", "CD3E", "TCL1A"), kind="Dendritic", **info):
    table = [{"gene": g, "cell_type": kind, "contrast": "treated vs control", "logFC": fold, "FDR": p} for g, fold, p in rows]
    return planted("de_edger", table, genes=genes, groups=SIX, **{"contrast": "treated vs control", **info})


def table(book, analysis, about="", *names):
    return plain(page.table_html(book, analysis, about, book.row_ids(analysis, about, names), list(names)))


@pytest.mark.parametrize("name", SPECS)
def test_any_declared_method_can_be_shown(demo, name):
    spec = SPECS[name]
    row = {col: NAMES[role] for role, col in spec.roles.items()} | {spec.statistic: 2.5}
    row |= {c: v for c, v in ((spec.unit, "c8"), (spec.adjusted_p, 0.01), (spec.direction, "Up")) if c}
    book = holding(demo, planted(name, [row], genes=["EPCAM", "CXCL12", "CXCR4"]))
    shown = plain(page.header_html(book, spec.analysis, "") + page.checks_html(book, spec.analysis, "", None)) + table(book, spec.analysis)
    assert spec.package in shown and "2.5" in shown and "what could mislead" in shown
    assert "A. Person" not in shown                      # an image or a donor goes by a code


@pytest.mark.req("ARCH-9.6-01")
def test_an_explanation_without_a_test_says_who_could_settle_it(demo):
    said = plain(page.checks_html(demo, "cell-communication", "", None))
    assert "for papers the pair is not known to signal in this tissue Only papers can answer this, not the data." in said
    assert "Nothing here can settle it. It depends on how the samples were taken and processed." in plain(page.checks_html(demo, DE, "", None))


def test_each_row_stands_where_its_own_method_puts_it(demo):
    said = table(holding(demo, edger(("EPCAM", 2.1, 1e-6), ("ERBB2", 0.2, 0.7), ("CD3E", 3.0, ""))), DE, "c8")
    clear, unclear, unknown = (said.index(page.BLOCKS[k] + ": 1") for k in ("clear", "unclear", "unknown"))
    assert clear < said.index("EPCAM in Dendritic") < unclear < said.index("ERBB2 in Dendritic") < unknown < said.index("CD3E in Dendritic")


def test_an_effect_against_a_reference_type_is_not_called_more_common(demo):
    """scCODA's effect can be positive while the type's share falls, because other types rose more."""
    rise = {"Covariate": "Condition[T.treated]", "Cell Type": "Dendritic", "Final Parameter": 0.5, "log2-fold change": -0.3}
    fall = {"cell_type": "Dendritic", "contrast": "treated vs control", "Tstatistic": -4, "FDR": 0.004}
    book = holding(demo, planted("abundance_sccoda", [rise], groups=SIX, contrast="treated vs control"),
                   planted("abundance_propeller", [fall], groups=SIX, contrast="treated vs control"))
    said = table(book, "differential-abundance", "c8")
    assert "Final Parameter 0.5 ▲ up against the reference type" in said and "Final Parameter 0.5, log2-fold change -0.3" in said
    compared = compare(book, "differential-abundance", "c8")
    assert "scCODA: up against the reference type" in compared and "propeller: less common" in compared
    assert "more common" not in said + compared


@pytest.mark.parametrize("name, why", [
    ("CLEC4C", "was not among the genes measured"), ("TCL1A", "was left out before the run: too few counts"),
    ("ERBB2", SPECS["de_edger"].missing_row_means), ("NOTAGENE1", "Nothing in this study is called “NOTAGENE1”")])
def test_a_name_without_a_row_gets_a_reason_and_never_a_result(demo, name, why):
    book = holding(demo, edger(("EPCAM", 2.1, 1e-6), genes_dropped=[{"gene": "TCL1A", "reason": "too few counts"}]))
    said = table(book, DE, "c8", name)
    assert why in said and "logFC" not in said


def test_a_cluster_nobody_called_is_not_matched_to_its_cell_type(demo):
    book = holding(demo, edger(("EPCAM", 2.1, 1e-6))).for_reader({"c8"})
    said = table(book, DE, "c8")
    assert "c8 has not been called yet" in said and "Dendritic" not in said


def test_a_result_says_which_calls_it_rests_on_are_still_open(app_tree):
    from panoscope.pipeline import decisions

    study = Study(id=DEMO, data_root=app_tree.parent)
    assert "Nobody has decided any of the 9 clusters yet." in page.header_html(Book(study), "neighbourhood-analysis", "")
    for u in study.units[1:]:
        decisions.accept(u, "Tumor", by="A", at="2026-12-24T08:00:00+00:00", dataset_id=DEMO, root=app_tree)
    decisions.defer("c9", by="A", at="2026-12-24T09:00:00+00:00", dataset_id=DEMO, root=app_tree)
    assert "Not decided yet: c1, c9." in page.header_html(Book(study), "neighbourhood-analysis", "")


@pytest.mark.req("UI-2.7-03")
def test_the_plot_names_what_its_axes_cannot_hold(demo):
    p = edger(("EPCAM", 2.1, 0.0), ("ERBB2", -1.2, 1e-4), ("CD3E", 3.0, ""), genes_dropped=[{"gene": "TCL1A", "reason": "too few counts"}])
    book = holding(demo, p)
    [place] = page.places(book, DE, "c8", p)
    fig, record = page.volcano(book, p, place, [])
    beside = plain(fig.layout.annotations[0].text)
    assert "1 tested, with no adjusted p CD3E" in beside and "1 measured, with no result TCL1A" in beside
    assert "never measured, or left out of this analysis every gene that is not on the panel of 280" in beside      # CD3D, say: the instrument read it
    assert sum(len(t.x) for t in fig.data) == 2 and min(y for t in fig.data for y in t.y) == pytest.approx(1e-5)
    assert "a p of 0 at the top edge" in record.transform and "2 of the 280 genes" in record.denominator
    assert labels(fig) == {"EPCAM", "ERBB2"} and labels(page.volcano(book, p, place, ["erbb2"])[0]) == {"ERBB2"}
    sides = {(x > 0, side) for t in fig.data for x, side in zip(t.x, t.textposition)}
    assert sides == {(True, "middle left"), (False, "middle right")}, "the edge of the plot cuts a name that points outwards"


@pytest.mark.req("UI-2.7-03")
def test_the_contrasts_page_draws_the_volcano_with_its_margin(app_tree):
    at = open_app("contrasts", cluster="c1", study=(str(app_tree.parent), INVENTED))
    [plot] = [c.proto.spec for c in at.get("plotly_chart") if c.key == "res_volcano_de_edger"]
    assert "Not on these axes" in plot and "never measured" in plot


def test_two_cell_types_get_two_plots_and_each_holds_only_its_own_genes(demo):
    p = edger(("EPCAM", 2.1, 1e-6), ("ERBB2", 1.0, 1e-3), ("CD3E", 1.5, 1e-4), ("TCL1A", -2.0, 1e-5))
    p.results.loc[2:, "cell_type"] = "Stromal"
    book = holding(demo, p)
    places = page.places(book, DE, "", p)
    assert [x[0] for x in places] == ["Dendritic", "Stromal"]
    all_four = ["EPCAM", "ERBB2", "CD3E", "TCL1A"]
    assert [labels(page.volcano(book, p, x, all_four)[0]) for x in places] == [{"EPCAM", "ERBB2"}, {"CD3E", "TCL1A"}]


def labels(fig):
    return {t for trace in fig.data for t in trace.text if t}


# ------------------------------------------------------------------------------------ in the app
@pytest.mark.req("UI-2.7-01")
@pytest.mark.req("UI-2.7-02")
def test_an_unsigned_table_opens_with_its_doubts_and_its_blocks(app_tree):
    said = screen_text(open_app("contrasts", cluster="c1", study=(str(app_tree.parent), INVENTED)))
    assert "nobody signed it" in said and "how many donors it rests on is not recorded" in said
    for doubt in ("one sample drives the change", "the mixture of cells changed, not the gene",
                  "the signal comes from neighbouring cells of another type", "condition and batch cannot be told apart"):
        assert doubt in said
    for block in ("clear results: 2", "tested, nothing clear: 1", "measured, with no result from edgeR: 3", "never measured"):
        assert block in said


@pytest.mark.req("ARCH-13.1-02")
def test_a_result_of_a_method_this_install_does_not_know_does_not_close_the_study(app_tree, tmp_path, monkeypatch):
    """A lab that declared a method of its own shares its study. The markers still open, and the More page names the
    result it cannot read."""
    theirs = list(SPECS)[-1]                             # the last one, so that putting it back keeps the order
    add(app_tree, tmp_path / "theirs", planted(theirs, [{"gene": "EPCAM", "cell_type": "Dendritic", SPECS[theirs].statistic: 0.001}],
                                               genes=["EPCAM"], groups=SIX))
    monkeypatch.delitem(SPECS, theirs)
    clear_all_caches()
    assert "cannot be reviewed" not in screen_text(open_app("markers", cluster="c1"))
    assert theirs in screen_text(open_app("more"))


def test_a_person_checks_signs_and_adds_a_result(app_tree, tmp_path, monkeypatch):
    monkeypatch.setenv("PANOSCOPE_USER", "R. Viewer")
    genes = ["EPCAM", "ERBB2"]
    folder = written(tmp_path / "result", planted("spatialgenes_nnsvg", [
        {"gene_name": g, "prop_sv": 0.4, "padj": 0.001} for g in genes], genes=genes, groups=SIX), DEMO)
    at = open_app("more")
    assert "Which genes are patterned in space?" in screen_text(at)                     # said to be missing
    at.text_input(key="ar_folder").set_value(str(folder))
    run(at)
    press(at, "Sign this result")
    assert "not answered yes or no" in screen_text(at) and not (folder / results.SIGNOFF).exists()
    for q in at.radio:
        q.set_value("Yes")
    press(at, "Sign this result")
    assert "R. Viewer checked and signed this" in screen_text(at)
    at.button(key="ar_add").click()
    said = screen_text(run(at))
    assert "nnSVG tested 2 of the 280 genes" in said and "clear results: 2" in said
    assert CHANGED not in said                                                          # they did that themselves


def test_adding_a_result_does_not_stand_for_a_look_at_a_build_that_ended_before(app_tree, tmp_path):
    """It took the notice away, so the call could be accepted beside numbers that this window had never shown."""
    folder = written(tmp_path / "result", planted("spatialgenes_nnsvg", [
        {"gene_name": g, "prop_sv": 0.4, "padj": 0.001} for g in ("EPCAM", "ERBB2")], genes=["EPCAM", "ERBB2"], groups=SIX), DEMO)
    results.sign(folder, by="R. Viewer", role="x", at="2026-12-26", answers=dict.fromkeys(results.CHECKLIST, True), notes={})
    at = open_app("markers", cluster="c8")
    at = go(run(at.toggle(key="rv_reveal_c8").set_value(True)), "more")
    run(at.text_input(key="ar_folder").set_value(str(folder)))
    built_again(Study.open(DEMO), 1.5)
    at = late(run(at).button(key="ar_add"))
    assert CHANGED in screen_text(at) and not (Study.open(DEMO).inputs / "packages").exists()
    at = go(at, "markers", "c8")
    assert CHANGED in screen_text(at) and at.button(key="rv_accept_c8").disabled
    at = run(go(looked(at), "more").text_input(key="ar_folder").set_value(str(folder)))
    at = run(at.button(key="ar_add").click())
    assert "nnSVG tested 2 of the 280 genes" in screen_text(at) and CHANGED not in screen_text(at)


@pytest.mark.req("ARCH-9.11-02")
def test_other_methods_stand_beside_the_studys_own_markers(app_tree, tmp_path):
    assert "what each method says" not in screen_text(open_app("markers", cluster="c1"))
    add_limma(app_tree, tmp_path, "EPCAM", "c1")
    said = screen_text(open_app("markers", cluster="c1"))
    assert "what each method says" in said and "EPCAM in c1" in said


def add(app_tree, folder, package):
    """One more result in the demo, which a person has signed."""
    written(folder, package, DEMO)
    results.sign(folder, by="R. Viewer", at="2026-12-24", answers=dict.fromkeys(results.CHECKLIST, True))
    results.import_into(Study(id=DEMO, data_root=app_tree.parent), folder)


def add_limma(app_tree, tmp_path, gene, cluster):
    add(app_tree, tmp_path / "limma", planted("markers_limma", [
        {"gene": gene, "cluster": cluster, "logFC": 3.1, "adj.P.Val": 1e-7}], genes=[gene], groups=SIX))


def add_edger(app_tree, tmp_path):
    add(app_tree, tmp_path / "edger", edger(("EPCAM", 2.1, 1e-6)))


def test_a_signed_jazzpanda_result_beside_a_study_without_markers_is_shown_and_says_how_to_get_calls(app_tree, tmp_path):
    (app_tree / DEMO / "inputs" / "markers_top.csv").unlink()
    add(app_tree, tmp_path / "jazz", planted("markers_jazzpanda", [
        {"gene": "TCL1A", "top_cluster": "c8", "glm_coef": 9.0, "pearson": 0.8, "max_gg_corr": 0.5, "max_gc_corr": 0.8}],
        genes=["TCL1A"], groups=SIX))
    shown = screen_text(open_app("markers", cluster="c8", study=(str(app_tree.parent), DEMO)))
    assert "TCL1A in c8" in shown and "No markers result" not in shown
    assert "load the raw folder together with this result" in shown and "this study has none" not in shown


@pytest.mark.req("ARCH-9.4-01")
def test_a_study_with_only_another_methods_markers_shows_them_and_says_why_nothing_is_called(app_tree, tmp_path):
    (app_tree / DEMO / "inputs" / "markers_top.csv").unlink()
    add_limma(app_tree, tmp_path, "TCL1A", "c8")
    shown = screen_text(open_app("markers", cluster="c8", study=(str(app_tree.parent), DEMO)))
    assert "limma markers" in shown and "jazzPanda markers" not in shown
    assert "TCL1A in c8 logFC 3.1" in shown and "No cell type is proposed or signed from this result" in shown


def test_gene_sets_scored_by_another_package_show_under_pathways(app_tree, tmp_path, monkeypatch):
    from panoscope.ui import data_access as da, enrichment_table

    add(app_tree, tmp_path / "camera", planted("genesets_camera", [
        {"gene_set": "HALLMARK_HYPOXIA", "cluster": "c8", "NGenes": 9, "Direction": "Up", "PValue": 1e-6, "FDR": 1e-5}], genes=["TCL1A"], groups=SIX))
    monkeypatch.setattr(da, "enrichment_available", lambda: False)                       # no jazzPanda gene sets in this study
    assert "Call this cluster first" in screen_text(open_app("pathways", cluster="c8"))   # the same lock as for the study's own
    monkeypatch.setattr(enrichment_table, "locked", lambda _c: "")
    shown = screen_text(open_app("pathways", cluster="c8"))
    assert "limma camera" in shown and "No pathways result" not in shown


def press(at, label):
    next(b for b in at.button if b.label == label).click()
    run(at)
