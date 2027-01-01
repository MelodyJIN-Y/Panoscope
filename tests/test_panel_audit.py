"""The panel audit: what it calls blind, when it must say it cannot tell, and the cut-down check."""

from __future__ import annotations

import pandas as pd
import pytest

from panoscope.panel_audit import Finding, audit, cmd_audit, for_study, read_genes, read_gmt, render, validate

REF = {"T": ("CD3E", "CD4", "PTPRC"), "NK": ("GNLY", "PTPRC"), "Mast": ("KIT",)}


def _by(a):
    return {t.cell_type: t for t in a.types}


def test_blind_separable_and_unknown_types():
    a = audit(["CD3E", "PTPRC", "KIT", "BLANK_1"], ["T", "NK", "Mast", "Neuron"], tissue="skin", reference=REF)
    got = _by(a)
    assert a.n_genes == 3
    assert (got["T"].finding, got["T"].rival, got["T"].separating) == (Finding.HAS_GENES, "NK", ("CD3E",))
    assert (got["NK"].finding, got["NK"].would_fix) == (Finding.BLIND, ("GNLY",))     # PTPRC is shared with T
    assert got["Neuron"].finding is Finding.CANNOT_SAY
    assert (got["Mast"].finding, got["Mast"].rival) == (Finding.HAS_GENES, "")          # shares nothing
    text = render(a)
    assert "- Mast: KIT." in text and "The closest rival of Mast is not known: no expected type shares a listed marker with it." in text
    assert "Neuron: no reference markers: cannot say" in text and "What this panel would miss" in text
    assert "No gene sets were given: cannot say" in text and "No earlier run was given: cannot say" in text


def test_a_gene_given_to_no_cluster_before_does_not_count():
    got = _by(audit(["KIT", "CD3E"], ["T", "Mast"], tissue="skin", reference=REF, no_signal={"KIT", "OTHER"}))
    assert got["Mast"].finding is Finding.BLIND and "was given to no cluster by jazzPanda before: KIT" in got["Mast"].why
    assert got["Mast"].would_fix == ()


def test_one_type_alone_has_no_rival():
    assert _by(audit(["KIT"], ["Mast"], tissue="skin", reference=REF))["Mast"].finding is Finding.CANNOT_SAY
    same = {"A": ("X",), "B": ("X",)}
    assert _by(audit(["X"], ["A", "B"], tissue="skin", reference=same))["A"].finding is Finding.CANNOT_SAY


def test_programs_below_the_floor(tmp_path):
    gmt = tmp_path / "s.gmt"
    gmt.write_text("BIG\tna\tA\tB\tC\tD\nSMALL\tna\tA\tX\tY\n")
    a = audit(["A", "B", "C"], ["T"], tissue="skin", reference=REF, gene_sets=read_gmt(gmt))
    big, small = a.programs
    assert big.finding is Finding.HAS_GENES
    assert (small.finding, small.usable, small.needs, small.would_fix) == (Finding.BLIND, 1, 2, ("X", "Y"))
    gmt.write_text("BAD\n")
    with pytest.raises(ValueError, match="line 1"):
        read_gmt(gmt)


@pytest.mark.req("IMPL-3-02")
def test_the_controls_of_every_platform_are_not_counted_as_genes():
    """The audit knew only Xenium's names, so a CosMx list of 2 genes and 5 controls was 6 genes."""
    panel = ["CD3E", "KIT", "SystemControl12", "Negative3", "FalseCode7", "NegPrb1", "Intergenic_Region_1"]
    assert audit(panel, ["T", "Mast"], tissue="skin", reference=REF).n_genes == 2


@pytest.mark.parametrize("panel, types, tissue", [([], ["T"], "skin"), (["BLANK_1"], ["T"], "skin"),
                                                  (["A"], [], "skin"), (["A"], ["T"], " ")])
def test_missing_input_is_refused(panel, types, tissue):
    with pytest.raises(ValueError):
        audit(panel, types, tissue=tissue, reference=REF)


# Mean expression: T and NK are each other's closest rival; Mast stands apart with KIT.
FULL = pd.DataFrame({"T": [9, 0, 8, 0, 5], "NK": [0, 9, 8, 0, 5], "Mast": [0, 0, 0, 9, 5]},
                    index=["CD3E", "GNLY", "PTPRC", "KIT", "ACTB"], dtype=float)


def test_a_panel_is_checked_before_it_is_run(tmp_path, capsys):
    """The question a lab asks before it buys a panel: with a study of the same tissue, or with only a tissue."""
    panel, marks = tmp_path / "panel.csv", tmp_path / "markers.csv"
    panel.write_text("Gene,Ensembl ID\nCD3E,x\nKIT,y\nFOXP3,z\n")
    marks.write_text("cell_type,gene,tissue\nT_Cells,CD3E,skin\nT_Cells,CD2,skin\nNK_Cells,GNLY,skin\nNK_Cells,CD2,skin\n")
    assert cmd_audit("xenium_hbreast_sample1", panel=panel) == 0
    out = capsys.readouterr().out
    assert "3 genes, for human breast cancer" in out and "**B Cells**: none of its markers is on the panel" in out
    assert "1 of 3: FOXP3. Each was measured" in out                  # jazzPanda gave it to no cluster in the study we have
    assert cmd_audit("", panel=panel, tissue="skin", markers=marks) == 0
    out = capsys.readouterr().out
    assert "**NK Cells**: none of its markers that T Cells lacks is on the panel. Would fix it: GNLY." in out
    assert "No earlier run was given" in out
    assert cmd_audit("", panel=panel, tissue="skin") == 1 and "no cell-type markers are known" in capsys.readouterr().out


def test_a_gene_list_is_read_as_people_write_it():
    assert read_genes("KIT\n\nCD3E\nKIT\n") == read_genes("symbol\tid\nKIT\t1\nCD3E\t2\n") == ("KIT", "CD3E")
    assert read_genes("gene;probe\nKIT;1\nCD3E;2\n") == ("KIT", "CD3E")        # as Excel saves a table in many countries
    with pytest.raises(ValueError, match="none is called gene"):
        read_genes("a,b\nKIT,1\n")


def test_names_that_are_not_this_studys_are_put_right_or_refused(tmp_path, capsys):
    from panoscope.data.study import Study

    study = Study.open("xenium_hbreast_sample1")
    a = for_study(study, panel=["epcam", "Krt8", "my own gene"])
    [tumour] = [t for t in a.types if t.cell_type == "Tumor"]
    assert a.n_genes == 3 and {"EPCAM", "KRT8"} >= set(tumour.separating) != set()
    assert [t.cell_type for t in a.types] == sorted(t.cell_type for t in a.types)       # in the clusters' order they would say which is which
    assert for_study(study, panel=["AQP2", "UMOD"]).n_genes == 2          # genes, although no cell type here is known by them
    ids, marks = tmp_path / "ids.csv", tmp_path / "markers.csv"
    ids.write_text("ENSG00000119888\nENSG00000170421\n")
    marks.write_text("cell_type,gene,tissue\nTumor,EPCAM,skin\n")
    for given in ({}, {"tissue": "skin", "markers": marks}):
        assert cmd_audit(study.id, panel=ids, **given) == 1 and "none of its names is a gene known here" in capsys.readouterr().out


def test_a_gene_typed_by_another_name_is_the_gene_it_is_and_the_page_says_so(tmp_path, capsys):
    """A list that holds HER2 was told that it has no tumour marker and that adding ERBB2 would fix it."""
    from panoscope.data.study import Study

    study = Study.open("xenium_hbreast_sample1")
    a = for_study(study, panel=read_genes("HER2\nCD3E\n1-Mar\n2-Sep\np53\nBLANK_1\n"), gene_sets={"S": ("TP53", "ERBB2", "CD3E")})
    text = render(a)
    assert _by(a)["Tumor"].separating == ("ERBB2",) and a.programs[0].usable == 3
    assert "Read by another name: HER2 as ERBB2, p53 as TP53." in text
    assert "5 genes, " in text and "Counted as genes, but not known here, please check: 1-Mar, 2-Sep." in text     # Excel made dates of them
    assert "Read by" not in render(for_study(study)) and "please check" not in render(for_study(study, panel=["Erbb2", "ERBB2"]))
    b = for_study(study, panel=["CYRIA", "VISTA", "VSIR"])                 # the study calls the first FAM49A, and it gave no signal there
    assert (b.n_genes, b.no_signal, b.read_as) == (2, ("FAM49A",), (("CYRIA", "FAM49A"), ("VISTA", "VSIR")))
    panel, marks = tmp_path / "panel.txt", tmp_path / "markers.csv"
    panel.write_text("HER2\n1-Mar\n")
    marks.write_text("cell_type,gene,tissue\nTumor,ERBB2,skin\nMast,KIT,skin\n")
    assert cmd_audit("", panel=panel, tissue="skin", markers=marks) == 0
    out = capsys.readouterr().out
    assert "- Tumor: ERBB2." in out and "HER2 as ERBB2" in out and "please check: 1-Mar." in out


def test_nothing_found_is_not_said_where_nothing_was_compared():
    """The demo's types share no marker, so no closest rival is known, and "None found" read as a clean bill."""
    from panoscope.data.study import Study

    unchecked = "- No rival is known for any of these types, so this could not be checked."
    demo = render(for_study(Study.open("xenium_hbreast_sample1")))
    assert unchecked in demo and "None found" not in demo
    assert unchecked in render(audit(["KIT"], ["Neuron", "Glia"], tissue="skin", reference=REF))
    compared = render(audit(["CD3E", "GNLY"], ["T", "NK"], tissue="skin", reference=REF))
    assert "- None found among the types that could be checked." in compared and unchecked not in compared
    alike = render(audit(["X"], ["A", "B"], tissue="skin", reference={"A": ("X",), "B": ("X",)}))
    assert "- None of these types could be checked." in alike and "None found" not in alike


def test_a_study_that_came_without_cell_types_is_asked_about_the_ones_its_biologist_expects(study_builder):
    """They were given at setup, and the page still asked for them. Its reference list calls them T_Cells and Tumor."""
    import json

    from panoscope.data.study import Study, clear_cache

    folder = study_builder("s", labels=False)
    study = Study(id="s", data_root=study_builder.root)
    with pytest.raises(ValueError, match="nobody said at setup which ones to expect"):
        for_study(study)
    said = {"expected_cell_types": [{"value": v, "provenance": "stated"} for v in ("T cells", "tumour", "Purkinje cells")]}
    (folder / "manifest.json").write_text(json.dumps(study.manifest | {"background": said}))
    clear_cache()
    got = _by(for_study(study))
    assert "CD3E" in got["T cells"].separating and "ERBB2" in got["tumour"].separating
    assert got["Purkinje cells"].why == "no reference markers: cannot say"


def test_a_studys_own_panel_is_asked_about_the_programs_its_result_lists():
    """The result says how many genes of each program were usable, so the page may not say that nothing was given."""
    from panoscope.data.study import Study

    study = Study.open("xenium_hbreast_sample1")
    text = render(for_study(study))
    assert "- **Oxidative phosphorylation**: 2 of 200 genes usable; needs 1 more." in text
    assert "- 3 of 27 programs in the gene-set result of this study fall below 3 usable genes. Nothing is said about" in text
    assert text.count("closest rival") == 2                                      # the heading, and one sentence for all of them
    assert "No gene sets were given: cannot say" in render(for_study(study, panel=["EPCAM"]))       # another list: not known


def test_validate_compares_predicted_with_lost():
    v = validate(FULL, ["CD3E", "PTPRC", "KIT", "ACTB"], reference=REF)
    assert (v.lost, v.predicted, v.precision, v.recall) == (("NK",), ("NK",), 1.0, 1.0)
    # A reference that names the wrong gene is wrong in both directions.
    wrong = {"T": ("NOPE",), "NK": ("PTPRC",), "Mast": ("KIT",)}
    v = validate(FULL, ["CD3E", "PTPRC", "KIT", "ACTB"], reference=wrong)
    assert (v.predicted, v.precision, v.recall) == (("T",), 0.0, 0.0)
    v = validate(FULL, FULL.index, reference=REF)
    assert v.lost == () and v.precision is None and v.recall is None


def test_validate_leaves_out_what_cannot_be_asked():
    v = validate(FULL.assign(Twin=FULL["T"]), ["KIT", "ACTB"], reference=REF)
    assert dict(v.not_asked) == {"T": "not separable even with every gene", "Twin": "not separable even with every gene"}
    assert v.lost == ("NK",)
    for bad in (FULL[["T"]], FULL - 1, pd.concat([FULL, FULL])):
        with pytest.raises(ValueError):
            validate(bad, ["KIT"], reference=REF)
    with pytest.raises(ValueError, match="same kind"):
        validate(FULL, ["ENSG1"], reference=REF)


def test_the_demo_panel(capsys):
    from panoscope.data.study import Study

    study = Study.open("xenium_hbreast_sample1")
    a = for_study(study)
    assert a.n_genes == 280 and len(a.no_signal) == 49 and len(a.types) == len(study.units)
    assert all(t.cell_type and t.why for t in a.types)
    assert cmd_audit(study.id) == 0 and cmd_audit("no_such_study") == 1
    out = capsys.readouterr().out.lower()
    assert "would miss" in out and not [w for w in ("good panel", "is fine", "is sufficient") if w in out]
