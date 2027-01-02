"""The evidence book: right state, right wording, and nothing hidden leaks."""
import dataclasses
import json
import re

import pytest

from panoscope.agents.evidence import Book, Hidden, UnknownEvidence
from panoscope.analyses import SPECS
from panoscope.data.study import Study
from panoscope.tests_library.base import Outcome, TestResult
from tests.analyses.planted import holding, planted


@pytest.fixture(scope="module")
def book():
    return Book(Study.open("xenium_hbreast_sample1"))


@pytest.fixture
def hidden():
    return Book(Study.open("xenium_hbreast_sample1"), hidden=["c8"])


@pytest.mark.parametrize("fid,state,says", [
    ("TCL1A@c8", "observed", "is a marker of c8: glm_coef 1.88, correlation 0.87"),
    ("ERBB2@c8", "tested_absent", "not a marker of c8; it is a marker of c1. Its mean in the exported cells is"),
    ("CLEC4C@c8", "never_measured", "not on this panel, so its absence says nothing"),
    ("FOXP3@c8", "never_measured", "was measured, but jazzPanda gave it to no cluster, so that says nothing about c8"),
])
def test_four_ways_a_gene_can_stand(book, fid, state, says):
    f = book.get(fid)
    assert (f.id, f.state) == (fid, state) and says in f.text
    assert any(n.startswith("glm_coef") for n, _ in f.values) == (state == "observed")       # the method's number only for an observed value


def test_no_marker_is_not_absent(book):
    """The method gives each gene to one cluster, so the cells' own means stand beside what it found."""
    assert "6.11 in c9 and 1.02 in c4" in book.get("KIT@c9").text and book.held_here("KIT", "c9") and not book.lacks("KIT", "c9")
    assert "highest in c9, 5.97" in book.get("TPSAB1@c3").text and book.fullest("TPSAB1") == "c9"
    assert "highest" not in book.get("ERBB2@c1").text and book.fullest("ERBB2") == "c1"
    assert not book.lacks("KRT8", "c4") and not book.held_here("KRT8", "c4") and book.lacks("MS4A1", "c8")
    assert "the mean of KIT and TPSAB1 is higher in c9 than in the cluster each one marks" in book.get("markers:Mast_Cells@c9").text


@pytest.mark.req("ARCH-9.5-04")
def test_a_gene_given_to_no_cluster_was_measured_and_its_mean_is_given(book):
    """jazzPanda gave 49 genes to no cluster. PPARG is one of them, and more than half of the cells of c7 hold it."""
    assert book.get("PPARG@c7").text == ("PPARG was measured, but jazzPanda gave it to no cluster, so that says nothing about c7. "
                                         "Its mean in the exported cells is 2.45 in c7.")
    nowhere = [g for k, g in book.panel.items() if book.where(k) == "no_signal"]
    assert len(nowhere) == 49
    assert [(g, u) for g in nowhere for u in book.units if re.search("never|signal|absen", book.get(f"{g}@{u}").text)] == []
    assert book.setting[3].startswith("jazzPanda gave 231 of the panel's 280 genes to a cluster. The others were measured too")


def test_case_and_spelling_resolve_to_one_id(book):
    assert book.get("tcl1a@c8") == book.get("TCL1A@c8")


@pytest.mark.parametrize("bad", ["TCL1A@c99", "TCL1A", "test:mixture@c8#1", "note:x", "../etc@c8", "condition:donor",
                                 "markers:Unicorn@c8"])
def test_unknown_ids_are_refused(book, bad):
    with pytest.raises(UnknownEvidence):
        book.get(bad)


@pytest.mark.req("ARCH-10.5-03")
def test_every_reported_marker_resolves_to_its_own_number(book):
    for u, b in book.builds.items():
        for i in b.evidence.items:
            if i.measured.carries_number:
                g = next(iter(i.subject.entities())).id
                assert dict(book.gene(g, u).values)[i.statistic_name] == i.statistic


def test_every_program_resolves(book):
    facts = [f for u in book.units for f in book.programs(u)]
    assert facts and all(book.get(f.id) == f for f in facts)
    few = [f for f in facts if f.state == "underpowered"]
    assert few and all("could not be tested" in f.text or "cannot be judged" in f.text for f in few)


def test_a_gene_set_says_why_it_is_not_enriched(book):
    """Too few genes, too few that point to it, and tested without a result are three different things."""
    sets = book._sets["c1"]
    name, p = next((n, p) for n, p in sets.items() if p.tier == "enriched")
    for change, state, says in ((dict(panel_hits=2), "underpowered", "could not be tested"),
                                (dict(leading_edge=("ERBB2",), n_leading_edge=1, genes_selected=("ERBB2",)), "underpowered",
                                 "only 1 of them points to it"),
                                (dict(q_value=0.6), "tested_absent", "was tested in c1 and is not enriched there"),
                                (dict(q_value=None), "never_measured", "no test result")):
        b = book.for_reader(())
        b._sets = {"c1": {name: dataclasses.replace(p, tier="untestable", **change)}}
        f = b.program(name, "c1")
        assert f.state == state and says in f.text and "score" not in dict(f.values)


def test_a_gene_set_states_what_its_method_scored_and_names_what_the_floor_leaves_out(book):
    """The score came from these genes. The floor counts fewer, because jazzPanda gave some of them to no cluster. They are the
    genes that were analysed: the instrument measured 33 more, and a set may hold some of those."""
    enriched, few = book.get("HALLMARK_ANDROGEN_RESPONSE@c1"), book.get("HALLMARK_ANGIOGENESIS@c2")
    assert enriched.text == ("Androgen response is enriched in c1 (score 9.5), resting on 6 of its 100 genes, led by ALDH1A3, CCND1, KRT8, "
                             "SCD, SMS. jazzPanda gave ALDH1A3 to no cluster.")
    assert dict(enriched.values)["genes_measured"] == 6 and "ALDH1A3" in enriched.names
    assert few.state == "underpowered" and few.text.endswith(
        "5 of its 36 genes were analysed, and only 4 of them point to it, too few to rest on, because jazzPanda gave LPL and STC1 to no cluster.")
    assert "only 10 of the 200 genes" in book.get("sets@c3").text
    assert "were analysed, and jazzPanda gave CD274 to no cluster" in book.get("sets@c3").text
    older = Book(book.study)                    # a record built before it held these names gives the stricter count, and is not the same evidence
    p = older._sets["c1"]["HALLMARK_ANDROGEN_RESPONSE"]
    older._sets["c1"] = {**older._sets["c1"], p.gene_set: dataclasses.replace(p, genes_selected=(), left_out=())}
    assert "resting on 5 of its 100 genes" in older.program(p.gene_set, "c1").text and older.fingerprint != book.fingerprint


def test_hidden_label_and_band(hidden, book):
    for i in ("label@c8", "band@c8"):
        with pytest.raises(Hidden):
            hidden.get(i)
        assert book.get(i)
    assert hidden.get("label@c1")


def test_reference_markers_say_what_was_never_measured(book):
    t = book.get("markers:Dendritic@c8").text
    assert "CLEC4C" in t.split("never measured")[1] and "TCL1A" in t.split("measured but")[0]


def test_results_are_added_once_and_never_changed(hidden):
    r = TestResult("mixture", "1", "c8", Outcome.ARGUES_AGAINST, "One population in 12 cells.", (("cells", 12.0),))
    f = hidden.add_test(r, ("c8",))
    assert f.id.startswith("test:mixture@c8#") and hidden.add_test(r, ("c8",)) == f == hidden.get(f.id)
    assert hidden.add_test(dataclasses.replace(r, summary="Two."), ("c8",)).id != f.id
    assert hidden.add_test(r, ("c8",), params={"other": "c6"}).id != f.id
    with pytest.raises(ValueError):
        hidden.add(dataclasses.replace(f, text="Edited."))


def test_an_imported_result_reads_the_way_its_method_reports_it(book):
    """A p-value runs the other way, a missing one is no result, and a score without a sign needs its direction."""
    def rows(method, *given, analysis):
        spec = SPECS[method]
        return holding(book, planted(method, [{**dict.fromkeys(spec.required, "0.5"), **r} for r in given])).rows_about(analysis)
    celina = rows("spatialgenes_celina", dict(gene="EPCAM", cell_type="T cell", celina_pvalue="0.9"),
                  dict(gene="CD3E", cell_type="T cell", celina_pvalue="1e-9"), analysis="spatially-variable-genes")
    assert "CD3E" in celina[0].text
    edger = rows("de_edger", *(dict(gene=g, cell_type="T cell", contrast="a vs b", logFC="2", FDR=p) for g, p in (("EPCAM", ""), ("CD3E", "1e-9"))),
                 analysis="differential-expression")
    assert "CD3E" in edger[0].text
    [camera] = rows("genesets_camera", dict(gene_set="HALLMARK_HYPOXIA", cluster="c1", Direction="Down", PValue="1e-5"), analysis="gene-set-analysis")
    assert camera.text.startswith("limma camera reports HALLMARK_HYPOXIA in c1, down: PValue 1e-05")


PAIR = dict(source="T cell", target="B cell", ligand="CXCL12", receptor="CXCR4")


@pytest.mark.parametrize("method, row, says, p", [
    ("communication_spatialcellchat", PAIR | dict(prob="0.034", pval="0.72"), "prob 0.034, p 0.72 (not adjusted).", ("p", 0.72)),
    ("communication_commot", PAIR | dict(commot_score="0", commot_pvalue="1"), "commot_score 0, p 1 (not adjusted).", ("p", 1.0)),
    ("spatialgenes_celina", dict(gene="CD3E", cell_type="T cell", celina_pvalue="0.63"), "CD3E within T cell: celina_pvalue 0.63.", ("celina_pvalue", 0.63)),
    ("de_deseq2", dict(gene="CD3E", cell_type="T cell", contrast="a vs b", log2FoldChange="6.2"), "log2FoldChange 6.2; it gave no adjusted p-value.",
     ("log2FoldChange", 6.2))])
def test_a_result_says_that_its_p_value_is_not_adjusted_or_not_there(book, method, row, says, p):
    """This sentence is all that an agent, a case and a report get. Without it, a p of 0.72 reads as a finding."""
    b = holding(book, planted(method, [row]))
    f = b.row(next(iter(b.rows)))
    assert f.text.endswith(says) and f.values[-1] == p


def test_a_complex_is_found_by_the_name_it_is_shown_under(book):
    spec = SPECS["communication_spatialcellchat"]
    b = holding(book, planted(spec.name, [{**dict.fromkeys(spec.required, "0.5"), "source": "T cell", "target": "B cell", "ligand": "TGFB1",
                                           "receptor": "TGFBR1_TGFBR2", "interaction_name_2": "TGFB1 - (TGFBR1+TGFBR2)"}]))
    assert len(b.rows_about("cell-communication", names=["TGFBR1+TGFBR2"])) == 1


def test_a_study_without_a_marker_result_does_not_pretend_to_know(book, tmp_path):
    import shutil
    from panoscope.data import study as data_study
    shutil.copytree(book.study.dir, tmp_path / "studies" / book.study.id, ignore=shutil.ignore_patterns("viz"))
    s = Study(book.study.id, tmp_path)
    (s.inputs / "markers_top.csv").unlink()
    one = Book(s)
    assert one.where("ERBB2") == "no_result" and book.where("ERBB2") != "no_result"
    before = one.fingerprint
    data_study.clear_cache()
    for p in (s.interp / "annotation.json", s.inputs / "cluster_key.json"):          # someone corrects a supplied call
        if p.is_file():
            j = json.loads(p.read_text())
            j.get("clusters", j)["c8"]["cell_type"] = "Mast_Cells"
            p.write_text(json.dumps(j))
    two = Book(Study(s.id, tmp_path))
    assert two.supplied("c8") == "Mast_Cells" and two.fingerprint != before


def test_fingerprint_is_stable(book, hidden):
    assert book.fingerprint == hidden.fingerprint


@pytest.mark.parametrize("field, value", [("q_value", 0.04), ("p_value", 0.04), ("set_size_full", 999), ("panel_hits", 1), ("gc_corr", 0.1),
                                          ("leading_edge", ())])
def test_every_number_that_a_page_shows_of_a_gene_set_is_part_of_the_evidence(book, field, value):
    """A q-value could change with a build, and a reading was signed on the old one because nobody was told."""
    other = Book(book.study)
    name, p = next(iter(other._sets["c1"].items()))
    other._sets["c1"] = {**other._sets["c1"], name: dataclasses.replace(p, **{field: value})}
    assert other.fingerprint != book.fingerprint


def test_the_case_lead_finds_another_kind_of_result_and_an_independent_check_does_not(desks):
    """Asked on the Markers page what treatment changes, it once said that the study held no such comparison. It did."""
    from dataclasses import replace

    from panoscope.agents.tools.reading import query_evidence
    from tests.analyses.planted import holding, planted

    def look(role, kind):
        d = desks(role, hidden=())
        six = {"sample": [f"s{i}" for i in range(6)], "donor": [f"d{i}" for i in range(6)], "condition": ["control"] * 3 + ["treated"] * 3}
        row = {"gene": "EPCAM", "cell_type": "c1", "contrast": "treated vs control", "logFC": 2.1, "FDR": 1e-6}
        d = replace(d, book=holding(d.book, planted("de_edger", [row], genes=["EPCAM"], groups=six, contrast="treated vs control")))
        assert "edgeR compared control (3 donors) with treated (3 donors)." in type(d.book).setting.func(d.book)
        return query_evidence(d, about="c1", kind=kind)
    assert "edgeR reports EPCAM in c1" in look("case_lead", "differential-expression")
    with pytest.raises(Exception, match="it holds"):
        look("case_lead", "cell-communication")
    with pytest.raises(Exception, match="one kind of result"):
        look("investigator", "differential-expression")
