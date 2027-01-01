"""The tissue-level method declarations: neighbours, communication, co-expression, regions, patterned genes.

Every fixture is a made-up table in the package's documented format, or in the prepared
format its module describes; none is a real result.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from panoscope.analyses import SPECS, NotThisMethod, read, recognise
from panoscope.analyses.spec import shape_of, strongest_first, unreadable

FIXTURES = Path(__file__).parent / "fixtures"
MINE = ("neighbourhood-analysis", "cell-communication", "gene-coexpression", "spatial-domains",
        "spatially-variable-genes")
NAMES = [s.name for s in SPECS.values() if s.analysis in MINE]

#: The direction of the first two rows. "" where the declaration carries no signed direction.
DIRECTIONS = {
    "neighbours_histocat": ("up", "down"), "neighbours_cozi": ("up", "down"),
    "communication_spatialcellchat": ("", ""), "communication_commot": ("", ""),
    "communication_spatalk": ("", ""),
    "coexpression_smoothie": ("", ""), "coexpression_hdwgcna": ("", ""), "coexpression_hotspot": ("", ""),
    "domains_banksy": ("", ""), "domains_stagate": ("", ""), "domains_graphst": ("", ""),
    "spatialgenes_spatialde": ("", ""), "spatialgenes_nnsvg": ("", ""), "spatialgenes_celina": ("", ""),
}


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / f"{name}.csv")


def _rows(name: str):
    return read(SPECS[name], _table(name))


def test_the_fourteen_methods_are_declared():
    assert set(NAMES) == set(DIRECTIONS)


@pytest.mark.parametrize("name", NAMES)
def test_loads_and_counts_what_it_could_not_read(name):
    spec, table = SPECS[name], _table(name)
    rows = read(spec, table)
    assert unreadable(spec, table) == 1                 # each fixture has one row with NA
    assert len(rows) == len(table) - 1
    assert all(r.subject.shape == shape_of(spec) for r in rows)
    assert [r.statistic for r in rows] == list(table[spec.statistic].dropna())
    assert tuple(r.direction for r in rows[:2]) == DIRECTIONS[name]


@pytest.mark.parametrize("name", NAMES)
def test_every_declared_column_is_in_the_table_and_kept(name):
    """A mistyped column would be dropped in silence: ``read`` skips what it cannot find."""
    spec, first = SPECS[name], _rows(name)[0]
    declared = {*spec.roles.values(), spec.statistic, *spec.corroborating, *spec.required}
    assert declared | ({spec.adjusted_p} - {""}) <= set(_table(name).columns)
    assert {c for c, _ in first.corroborating} == set(spec.corroborating)
    assert (first.adjusted_p is not None) is bool(spec.adjusted_p)


@pytest.mark.parametrize("name", NAMES)
def test_recognised_as_exactly_one_method(name):
    assert [s.name for s in recognise(_table(name))] == [name]
    assert [s.name for s in recognise(pd.DataFrame(columns=SPECS[name].required))] == [name]


@pytest.mark.parametrize("name,column", [(n, c) for n in NAMES for c in SPECS[n].required])
def test_a_table_missing_a_required_column_is_refused(name, column):
    table = _table(name).drop(columns=column)
    with pytest.raises(NotThisMethod):
        read(SPECS[name], table)
    assert name not in [s.name for s in recognise(table)]


@pytest.mark.parametrize("name", NAMES)
def test_the_paper_and_the_column_source_can_be_followed(name):
    assert re.search(r"doi:10\.\d{4,9}/\S+", SPECS[name].citation)
    assert SPECS[name].source.startswith("https://github.com/")


def test_no_difference_is_not_a_direction():
    zero = _rows("neighbours_histocat")[2]
    assert zero.statistic == 0 and zero.direction == ""


def test_a_pair_of_cell_types_is_two_results():
    """B around T and T around B are different questions, so the subject must keep the order."""
    t_b, _, b_t = _rows("neighbours_cozi")
    assert t_b.subject.one("centre").id == "T cell" == b_t.subject.one("neighbour").id
    assert t_b.subject != b_t.subject


def test_sender_and_receiver_are_not_swapped():
    for name in ("communication_spatialcellchat", "communication_commot", "communication_spatalk"):
        s = _rows(name)[0].subject
        assert (s.one("source").id, s.one("target").id) == ("Fibroblast", "T cell")
        assert s.one("ligand").id.upper() == "CXCL12" and s.one("receptor").id.upper() == "CXCR4"


@pytest.mark.parametrize("name,parts", [("communication_spatialcellchat", ["TGFBR1", "TGFBR2"]),
                                        ("communication_commot", ["Tgfbr1", "Tgfbr2"])])
def test_a_complex_names_each_of_its_genes(name, parts):
    """Each part must have been measured, so each is a gene of the subject and of its key."""
    s = _rows(name)[1].subject
    assert [e.id for e in s.all("receptor")] == parts
    assert all(f"receptor=gene:{p}" in s.key for p in parts)
    assert s.display().endswith(f"->{'+'.join(parts)} (Fibroblast->Endothelial cell)")


def test_a_pair_cellchat_does_not_spell_out_keeps_the_name_it_was_given():
    """It is then no gene on any panel, and the package check says so."""
    table = _table("communication_spatialcellchat").assign(interaction_name_2="TGFB1_TGFbR1_R2")
    s = read(SPECS["communication_spatialcellchat"], table)[1].subject
    assert [e.id for e in s.all("receptor")] == ["TGFbR1_R2"]


def test_a_signal_without_a_receptor_is_refused():
    with pytest.raises(NotThisMethod, match="no receptor"):
        read(SPECS["communication_commot"], _table("communication_commot").assign(receptor=float("nan")))


def test_a_cell_type_name_may_hold_a_slash_or_a_comma():
    for name in ("domains_banksy", "domains_stagate", "domains_graphst"):
        assert {e.id for e in _rows(name)[1].subject.all("component")} == {
            "Fibroblast", "Endothelial cell, lymphatic", "T/NK cell"}


def test_celina_keeps_a_gene_apart_in_each_cell_type():
    table = pd.concat([_table("spatialgenes_celina"),
                       _table("spatialgenes_celina").assign(cell_type="B cell")])
    keys = [r.subject.key for r in read(SPECS["spatialgenes_celina"], table)]
    assert len(set(keys)) == len(keys) == 4


def test_a_smaller_p_value_is_stronger():
    spec = SPECS["spatialgenes_celina"]
    assert spec.smaller_is_stronger and not SPECS["spatialgenes_nnsvg"].smaller_is_stronger
    weak_first = sorted(_rows("spatialgenes_celina"), key=lambda r: -r.statistic)
    assert [r.subject.one("g").id for r in sorted(weak_first, key=lambda r: strongest_first(spec, r))] == [
        "CXCL13", "GZMB"]


def test_histocat_keeps_a_pair_apart_in_each_image_and_never_names_the_image():
    table = _table("neighbours_histocat").iloc[:1]
    table = pd.concat([table.assign(group_by=g) for g in ("Smith_J_slide2", "Smith_J_slide1")])
    rows = read(SPECS["neighbours_histocat"], table)
    assert [r.subject.one("image").id for r in rows] == ["image 2", "image 1"]
    assert rows[0].subject.key != rows[1].subject.key
    assert not any("Smith" in r.subject.display() + r.subject.key for r in rows)


@pytest.mark.parametrize("name", list(SPECS))
def test_a_method_says_when_its_number_is_a_result(name):
    """Compared by direction, so there must be a p-value, or a line beyond which a number counts.
    Modules and regions are compared by what is in them."""
    spec = SPECS[name]
    if spec.analysis not in ("gene-coexpression", "spatial-domains"):
        assert spec.adjusted_p or spec.p_value or spec.clear_above is not None


def test_only_methods_with_the_same_question_look_at_the_same_thing():
    """Different words make a disagreement expected, so a slip here would hide a conflict."""
    same: dict[str, set[str]] = {}
    for s in SPECS.values():
        same.setdefault(s.looks_at, set()).add(s.name)
    assert sorted(sorted(v) for v in same.values() if len(v) > 1) == [
        ["de_deseq2", "de_edger", "de_limma"], ["genesets_camera", "genesets_gsea"],
        ["markers_findmarkers", "markers_limma"], ["neighbours_cozi", "neighbours_histocat"],
        ["spatialgenes_nnsvg", "spatialgenes_spatialde"]]


def test_every_name_a_row_needs_is_a_required_column():
    for s in SPECS.values():
        assert {*s.roles.values(), s.unit, s.direction, s.pair_in} - {""} <= set(s.required), s.name


def test_a_table_read_as_text_gives_the_same_rows():
    """Packages are loaded as text, which also keeps 1e-30 exactly as the method wrote it."""
    for name in SPECS:
        path = next(p for p in FIXTURES.glob("*.csv") if p.stem.removeprefix("synthetic_") == name)
        text = read(SPECS[name], pd.read_csv(path, dtype=str, keep_default_na=False))
        assert text == read(SPECS[name], pd.read_csv(path, float_precision="round_trip"))


def test_modules_and_regions_keep_their_lists():
    for name in ("coexpression_smoothie", "coexpression_hdwgcna"):
        s = _rows(name)[0].subject
        assert s.one("hub").id == "COL1A1"
        assert {e.id for e in s.all("member")} == {"COL1A1", "COL1A2", "DCN", "LUM"}
    for name in ("domains_banksy", "domains_stagate", "domains_graphst"):
        s = _rows(name)[0].subject
        assert s.one("niche").id == "1"
        assert {e.id for e in s.all("component")} == {"Tumour cell", "Macrophage"}
