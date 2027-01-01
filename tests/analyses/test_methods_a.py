"""The cell-level method declarations: markers, gene sets, expression, abundance.

Every fixture is a made-up table in the package's documented format; none is a real result.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from panoscope.analyses import SPECS, NotThisMethod, read, recognise
from panoscope.analyses.spec import p_of, shape_of, strongest_first, unreadable

FIXTURES = Path(__file__).parent / "fixtures"
MINE = ("marker-analysis", "gene-set-analysis", "differential-expression", "differential-abundance")
NAMES = [s.name for s in SPECS.values() if s.analysis in MINE]

#: The direction of the first two rows. "" where the declaration carries no signed direction.
DIRECTIONS = {
    "markers_jazzpanda": ("", ""), "markers_findmarkers": ("up", "down"), "markers_limma": ("up", "down"),
    "genesets_jazzpanda": ("", ""), "genesets_camera": ("up", "down"), "genesets_gsea": ("up", "down"),
    "de_edger": ("up", "down"), "de_limma": ("up", "down"), "de_deseq2": ("up", "down"),
    "abundance_propeller": ("up", "down"), "abundance_milo": ("up", "down"), "abundance_sccoda": ("up", ""),
}


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / f"synthetic_{name}.csv")


@pytest.mark.req("ARCH-4.1-01")
def test_the_twelve_methods_are_declared():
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
def test_recognised_as_exactly_one_method(name):
    assert [s.name for s in recognise(_table(name))] == [name]


@pytest.mark.parametrize("name,column", [(n, c) for n in NAMES for c in SPECS[n].required])
def test_a_table_missing_a_required_column_is_refused(name, column):
    table = _table(name).drop(columns=column)
    with pytest.raises(NotThisMethod):
        read(SPECS[name], table)
    assert name not in [s.name for s in recognise(table)]


def test_marker_and_condition_tables_are_not_confused():
    """Same package, same columns: only the added column says what was compared."""
    for name in ("markers_limma", "markers_findmarkers"):
        table = _table(name)
        assert recognise(table.drop(columns="cluster")) == ()
        assert recognise(table.assign(contrast="treated vs control")) == ()


def test_the_leading_edge_becomes_member_genes():
    for name in ("genesets_jazzpanda", "genesets_gsea"):
        members = {e.id for e in read(SPECS[name], _table(name))[0].subject.all("member")}
        assert {"EPCAM", "KRT8"} <= members
    assert not read(SPECS["genesets_camera"], _table("genesets_camera"))[0].subject.all("member")


def test_an_unadjusted_gene_is_kept_without_an_adjusted_p():
    lum = read(SPECS["de_deseq2"], _table("de_deseq2"))[1]
    assert lum.adjusted_p is None and lum.statistic < 0


def test_no_change_in_sccoda_is_not_a_direction():
    zero = read(SPECS["abundance_sccoda"], _table("abundance_sccoda"))[1]
    assert zero.statistic == 0 and zero.direction == ""


def test_the_real_jazzpanda_gene_set_file_is_recognised():
    real = Path(__file__).resolve().parents[2] / "data/jazzpanda/hbc_sp1_top10_hallmark_test_statistic.csv"
    if not real.exists():
        pytest.skip("the demo gene-set file is not in this checkout")
    table = pd.read_csv(real)
    assert [s.name for s in recognise(table)] == ["genesets_jazzpanda"]
    assert len(read(SPECS["genesets_jazzpanda"], table)) == len(table)


def test_an_empty_gene_list_is_empty_and_a_nameless_row_is_refused():
    table = _table("genesets_gsea")
    table.loc[0, "leading_edge"] = float("nan")
    assert read(SPECS["genesets_gsea"], table)[0].subject.all("member") == ()
    table = _table("de_deseq2")
    table.loc[0, "gene"] = float("nan")
    with pytest.raises(NotThisMethod, match="no gene"):
        read(SPECS["de_deseq2"], table)


def test_na_is_a_gene_name_only_where_one_gene_is_named():
    """Tables are read as text, so the word NA has to be told apart from a missing value."""
    table = pd.read_csv(FIXTURES / "synthetic_de_deseq2.csv", dtype=str, keep_default_na=False)
    assert read(SPECS["de_deseq2"], table.assign(gene="NA"))[0].subject.one("g").id == "NA"
    with pytest.raises(NotThisMethod, match="no cell_type"):
        read(SPECS["de_deseq2"], table.assign(cell_type="NA"))
    with pytest.raises(NotThisMethod, match="no cluster"):
        read(SPECS["markers_limma"], _table("markers_limma").assign(cluster="NA"))


def test_strongest_first_puts_a_gene_without_its_p_value_last():
    """DESeq2 gives no adjusted p-value to a gene it could not judge; that is not a p-value of zero."""
    spec = SPECS["de_deseq2"]
    isg15, lum = read(spec, _table("de_deseq2"))
    assert p_of(spec, lum) is None
    assert sorted([lum, isg15], key=lambda r: strongest_first(spec, r)) == [isg15, lum]


def test_camera_falls_back_to_its_own_p_value():
    spec, table = SPECS["genesets_camera"], _table("genesets_camera")
    assert [p_of(spec, r) for r in read(spec, table)] == [0.001, 0.08]
    assert [p_of(spec, r) for r in read(spec, table.drop(columns="FDR"))] == [0.0002, 0.03]
