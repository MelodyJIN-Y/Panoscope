"""Several methods on one question. What must hold: silence is never a result, a disagreement is
explained by what the methods declare, and no number appears outside its own evidence."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from panoscope.agents.evidence import Book, UnknownEvidence
from panoscope.agents.tools import reading
from panoscope.analyses import SPECS
from panoscope.analyses.compare import AGREE, CANNOT, CONFLICT, EXPECTED, compare, comparisons
from panoscope.data.study import Study
from tests.analyses.planted import holding, planted

MARKERS, DE = "marker-analysis", "differential-expression"
ABUNDANCE, SPATIAL = "differential-abundance", "spatially-variable-genes"
GENES = ("EPCAM", "ERBB2", "CD3E", "TCL1A")


@pytest.fixture(scope="module")
def demo():
    return Book(Study.open("xenium_hbreast_sample1"))


def limma(gene, unit, fold, p, genes=GENES, **info):
    return planted("markers_limma", [{"gene": gene, "cluster": unit, "logFC": fold, "adj.P.Val": p}], genes=genes, **info)


def seurat(gene, unit, fold, p):
    return planted("markers_findmarkers", [{"gene": gene, "cluster": unit, "avg_log2FC": fold, "p_val_adj": p}], genes=GENES)


def edger(fold, p, contrast="treated vs control", kind="Dendritic", method="de_edger", **more):
    column = {"de_edger": "FDR", "de_limma": "adj.P.Val"}[method]
    return planted(method, [{"gene": "CD3E", "cell_type": kind, "contrast": contrast, "logFC": fold, column: p}],
                   genes=GENES, **more)


def only(found):
    assert len(found) == 1, [c.about for c in found]
    return found[0]


def of(record, package):
    return next(r for r in record.readings if r.package == package)


# ---- the four outcomes ----------------------------------------------------------
@pytest.mark.req("ARCH-9.11-02")
@pytest.mark.req("ARCH-4.1-01")
def test_methods_that_point_the_same_way_agree_and_that_is_not_extra_proof(demo):
    b = holding(demo, limma("EPCAM", "c1", 1.9, 1e-7))
    assert only(comparisons(b, MARKERS, "EPCAM in c1")).outcome == AGREE
    assert "read the same cells, so where they agree it is not extra proof" in compare(b, MARKERS, "EPCAM in c1")


@pytest.mark.req("ARCH-9.4-01", "ARCH-9.11-02")
def test_a_disagreement_between_different_measures_is_expected_and_the_declarations_say_why(demo, monkeypatch):
    b = holding(demo, limma("ERBB2", "c8", 1.2, 1e-7))
    c = only(comparisons(b, MARKERS, "ERBB2 c8"))
    assert c.outcome == EXPECTED
    assert SPECS["markers_jazzpanda"].looks_at in c.why and SPECS["markers_limma"].looks_at in c.why
    # Nothing here knows the two packages by name: with the same declared words it needs explaining.
    monkeypatch.setitem(SPECS, "markers_limma", replace(SPECS["markers_limma"], looks_at=SPECS["markers_jazzpanda"].looks_at))
    assert only(comparisons(b, MARKERS, "ERBB2 c8")).outcome == CONFLICT


@pytest.mark.req("ARCH-9.11-02")
def test_opposite_answers_from_the_same_measure_conflict_and_come_first(demo):
    stronger = {"gene": "EPCAM", "cluster": "c1", "logFC": 3, "adj.P.Val": 1e-30}
    both = planted("markers_limma", [stronger, {"gene": "ERBB2", "cluster": "c1", "logFC": 1.2, "adj.P.Val": 1e-7}], genes=GENES)
    b = holding(demo, both, seurat("ERBB2", "c1", -1.2, 1e-7))
    first = comparisons(b, MARKERS, "c1")[0]
    assert (first.about, first.outcome) == ("ERBB2 in c1", CONFLICT)
    assert "limma and Seurat both look at" in first.why


@pytest.mark.parametrize("fold, p, outcome", [
    (1.1, 0.04, AGREE), (1.1, 0.4, AGREE),           # a weaker result in the same direction
    (-0.1, 0.9, CONFLICT), (0, 1, CONFLICT)])        # a row is not a result just because it is there
def test_a_row_counts_as_a_result_only_when_its_own_method_calls_it_one(demo, fold, p, outcome):
    b = holding(demo, edger(2, 1e-6), edger(fold, p, method="de_limma"))
    assert only(comparisons(b, DE, "CD3E")).outcome == outcome


# ---- silence --------------------------------------------------------------------
@pytest.mark.req("ARCH-9.11-02")
@pytest.mark.parametrize("genes, info, why", [
    (["ERBB2"], {}, "CD3E was not among the genes measured"),
    (["ERBB2", "CD3E"], {"genes_dropped": [{"gene": "CD3E", "reason": "too few counts"}]},
     "CD3E was left out before the run: too few counts"),
    (["ERBB2", "CD3E"], {}, SPECS["markers_limma"].missing_row_means)])
def test_a_missing_row_is_never_a_result(demo, genes, info, why):
    c = only(comparisons(holding(demo, limma("ERBB2", "c1", 1, 0.01, genes, **info)), MARKERS, "CD3E in c5"))
    assert c.outcome == CANNOT and c.why == "Only jazzPanda could speak to it."
    assert of(c, "limma").stopped.endswith(why) and not of(c, "limma").fits


def test_a_gene_that_was_measured_but_not_tested_says_so(demo):
    p = limma("ERBB2", "c1", 1, 0.01)
    p.genes.loc[p.genes["gene"] == "CD3E", "tested"] = "false"
    assert of(only(comparisons(holding(demo, p), MARKERS, "CD3E in c5")), "limma").stopped == "CD3E was measured, but not tested"


@pytest.mark.parametrize("gene, why", [("FOXP3", "jazzPanda gave it to no cluster"), ("CLEC4C", "not on this panel")])
def test_a_gene_that_jazzpanda_gave_to_no_cluster_is_no_answer_from_it(demo, gene, why):
    c = only(comparisons(holding(demo, limma(gene, "c8", 2, 1e-9, [gene])), MARKERS, gene))
    assert c.outcome == CANNOT and why in of(c, "jazzPanda").stopped and of(c, "jazzPanda").evidence == (f"{gene}@c8",)


def test_a_row_without_its_adjusted_p_value_is_no_answer(demo):
    b = holding(demo, edger(2, ""), edger(-2, 1e-6, method="de_limma"))
    c = only(comparisons(b, DE, "CD3E"))
    assert c.outcome == CANNOT and "no adjusted p-value" in of(c, "edgeR").stopped


def test_a_zero_that_was_assumed_is_not_a_finding(demo):
    def sccoda(reference):
        row = {"Covariate": "Condition[T.treated]", "Cell Type": "T cell", "Final Parameter": 0}
        return planted("abundance_sccoda", [row], contrast="treated vs control",
                       settings={"the reference cell type, and how it was chosen": reference})
    rise = planted("abundance_propeller", [
        {"cell_type": "T cell", "contrast": "treated vs control", "Tstatistic": 5, "FDR": 0.001}])
    chosen = only(comparisons(holding(demo, rise, sccoda("T cell, the least variable")), ABUNDANCE))
    assert chosen.outcome == CANNOT and "assumes does not change" in of(chosen, "scCODA").stopped
    assert only(comparisons(holding(demo, rise, sccoda("Mast cell")), ABUNDANCE)).outcome == EXPECTED
    with pytest.raises(ValueError, match="fixed_by must be a setting that is recorded"):
        replace(SPECS["abundance_sccoda"], fixed_by="a setting nobody records")      # or the zero could not be told apart


# ---- what is the same thing -----------------------------------------------------
def test_directions_are_compared_only_when_the_comparison_is_the_same(demo):
    c = only(comparisons(holding(demo, edger(2, 1e-6), edger(-2, 1e-6, "control vs treated", method="de_limma")),
                         DE, "treated vs control"))
    assert c.outcome == CANNOT and "names the comparison differently" in of(c, "limma").stopped


def test_a_type_or_an_image_that_one_method_adds_does_not_stop_the_comparison(demo):
    everywhere = planted("spatialgenes_nnsvg", [{"gene_name": "CD3E", "prop_sv": 0.01, "padj": 0.8}], genes=GENES)
    within = planted("spatialgenes_celina", [{"gene": "CD3E", "cell_type": t, "celina_pvalue": p}
                                             for t, p in (("T cell", 1e-9), ("B cell", 0.7))], genes=GENES)
    c = only(comparisons(holding(demo, everywhere, within), SPATIAL))
    assert c.outcome == EXPECTED and "within one cell type" in c.why
    assert of(c, "Celina").says.startswith("found, though not in every row, by a p-value that is not adjusted")


def test_images_that_point_both_ways_are_no_answer(demo):
    pair = {"from_label": "T cell", "to_label": "B cell"}
    images = planted("neighbours_histocat", [{"group_by": i, **pair, "sigval": v} for i, v in (("a", 1), ("b", -1))])
    cozi = planted("neighbours_cozi", [{"index_cell_type": "T cell", "neighbor_cell_type": "B cell", "zscore": 6}])
    c = only(comparisons(holding(demo, images, cozi), "neighbourhood-analysis"))
    assert c.outcome == CANNOT and "both ways" in c.readings[0].stopped and c.readings[1].says == "more than chance"


def test_modules_are_matched_by_their_genes_not_by_their_hub(demo):
    def module(method, *members):
        return planted(method, [{SPECS[method].roles["hub"]: members[0], "members": ";".join(members),
                                 SPECS[method].statistic: 1}], genes=("LUM", "DCN", "KIT"))
    a = module("coexpression_hdwgcna", "LUM", "DCN")
    for other, outcome in ((("DCN", "LUM"), AGREE), (("KIT", "LUM"), EXPECTED), (("KIT", "DCN"), CANNOT)):
        b = holding(demo, a, module("coexpression_smoothie", *other))
        c = only(comparisons(b, "gene-coexpression", "LUM"))
        assert (c.about, c.outcome) == ("LUM module", outcome)


def test_regions_are_never_matched_by_their_number(demo):
    b = holding(demo, *(planted(m, [{SPECS[m].roles["niche"]: 1, "composition": "T cell", "n_cells": 9}])
                        for m in ("domains_banksy", "domains_graphst")))
    found = comparisons(b, "spatial-domains", "1")
    assert [c.about for c in found] == ["BANKSY region 1", "GraphST region 1"] and {c.outcome for c in found} == {CANNOT}


# ---- what was asked -------------------------------------------------------------
def test_a_name_nobody_reports_is_said_not_passed_over(demo):
    b = holding(demo, limma("EPCAM", "c1", 1.9, 1e-7))
    with pytest.raises(UnknownEvidence, match="no result here is called 'NONSENSE THING'"):
        comparisons(b, MARKERS, "nonsense thing in c1")
    with pytest.raises(UnknownEvidence, match="Name a cluster too"):
        comparisons(b, MARKERS, "FOXP3")


def test_a_hidden_label_stays_hidden(demo):
    """The rows are listed by cell type, so finding those of c8 would give its label away."""
    b = holding(demo, edger(2, 1e-6), edger(2, 1e-6, method="de_limma"))
    assert only(comparisons(b, DE, "c8")).about == "CD3E in Dendritic, treated vs control"
    with pytest.raises(UnknownEvidence, match="the label of c8 is hidden") as e:
        comparisons(b.for_reader(["c8"]), DE, "c8")
    assert "Dendritic" not in str(e.value)


def test_a_gene_is_answered_in_every_cluster_asked_about(demo):
    b = holding(demo, limma("ERBB2", "c1", 1.2, 1e-7))
    assert [c.about for c in comparisons(b, MARKERS, "ERBB2 in c1 and c8")] == ["ERBB2 in c1", "ERBB2 in c8"]
    assert only(comparisons(b, MARKERS, "GZMB in c8")).outcome == CANNOT          # a gene nobody measured


def test_a_jazzpanda_package_is_read_when_the_study_has_no_marker_result_of_its_own(demo):
    jazz = planted("markers_jazzpanda", [{"gene": "ERBB2", "top_cluster": "c1", "glm_coef": 9.5}], genes=GENES)
    b = holding(demo, jazz, limma("ERBB2", "c1", 1.2, 1e-7))
    b.builds = {}
    c = only(comparisons(b, MARKERS, "ERBB2 in c1"))
    assert c.outcome == AGREE and of(c, "jazzPanda").evidence == ("markers_jazzpanda:ERBB2@c1",)


def test_one_method_leaves_nothing_to_compare(demo):
    assert comparisons(holding(demo), MARKERS, "c1") == ()


# ---- the text -------------------------------------------------------------------
def test_every_number_is_inside_its_own_evidence(demo):
    b = holding(demo, limma("ERBB2", "c1", 1.234, 3.21e-7), seurat("ERBB2", "c1", -4.567, 6.54e-8))
    text = reading.compare_methods(SimpleNamespace(book=b, analysis=MARKERS), "ERBB2 in c1")
    facts = [x for x in text.splitlines() if x.startswith("  [")]
    assert facts == [f"  [{f.id}] {f.text}" for f in map(b.get, (
        "ERBB2@c1", "markers_limma:ERBB2@c1", "markers_findmarkers:ERBB2@c1"))]
    rest = "\n".join(x for x in text.splitlines() if x not in facts)
    assert "conflict" in rest and not any(n in rest for n in ("1.23", "3.2", "4.57", "6.5"))


def test_a_long_list_is_cut_and_says_so(demo):
    b = holding(demo, limma("EPCAM", "c1", 1.9, 1e-7))
    n = len(comparisons(b, MARKERS, "c1"))
    text = compare(b, MARKERS, "c1")
    assert text.startswith(f"{n} compared: ") and f"{n - 20} more are not shown" in text
