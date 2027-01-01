"""Result packages: every refusal, on a small package that is otherwise good."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from panoscope import analyses, results
from panoscope.analyses.spec import MethodSpec
from panoscope.data.study import Study, clear_cache
from panoscope.results import CHECKLIST, PackageRefused
from panoscope.types.subject import EntityKind

YES = dict.fromkeys(CHECKLIST, True)
AT = "2026-12-24"


def _spec(name, analysis, everything, roles, **more):
    return MethodSpec(
        name=name, package=name, analysis=analysis, roles=roles,
        statistic="logFC", signed=True, corroborating=(), required=(*roles.values(), "logFC", "FDR"),
        measures="m", looks_at="l", does_not_measure="d", assumptions=("a",), missing_row_means="x",
        tests_everything=everything, settings_to_record=("design",), citation="c", source="s",
        forbids=("not_ours",), **more)


@pytest.fixture(autouse=True)
def specs(monkeypatch):
    monkeypatch.setattr(analyses, "SPECS", {
        "de_planted": _spec("de_planted", "differential-expression", True,
                            {"g": "gene", "ct": "cell_type", "contrast": "contrast"}),
        "communication_planted": _spec("communication_planted", "cell-communication", False,
                                       {r: r for r in ("ligand", "receptor", "source", "target")}, list_sep="_"),
        "domains_planted": _spec("domains_planted", "spatial-domains", True, {"niche": "region"}),
        "markers_planted": _spec("markers_planted", "marker-analysis", True, {"g": "gene"}, unit="cluster")})


@pytest.fixture
def pkg(tmp_path):
    """A good package: 3 genes and a control, 2 conditions of 3 donors, one sample each."""
    d = tmp_path / "pkg"
    d.mkdir()
    pd.DataFrame({"gene": ["A", "B", "NA"], "cell_type": "T", "contrast": "ko-wt", "logFC": [1, -1, 0.5],
                  "FDR": 0.1}).to_csv(d / "results.csv", index=False)
    pd.DataFrame({"gene": ["A", "B", "NA", "NegControlProbe_1"], "is_control": [False] * 3 + [True],
                  "tested": [True] * 3 + [False]}).to_csv(d / "genes.csv", index=False)
    pd.DataFrame({"sample": [f"s{i}" for i in range(6)], "donor": [f"d{i}" for i in range(6)],
                  "condition": ["wt"] * 3 + ["ko"] * 3}).to_csv(d / "groups.csv", index=False)
    (d / "script.R").write_text("run()")
    info = dict(study="st", analysis="differential-expression", method="de_planted", contrast="ko vs wt",
                package_versions={"edgeR": "4.0"}, settings={"design": "~condition"}, random_seed=1,
                script="script.R", inputs=[{"name": "counts", "sha256": "0" * 64}], genes_dropped=[],
                replicate_unit="donor", published_comparison="agrees", team_checks=["p-values"],
                known_problems=[])
    (d / "package.json").write_text(json.dumps(info))

    def edit(**kw):
        info.update(kw)
        (d / "package.json").write_text(json.dumps({k: v for k, v in info.items() if v is not ...}))

    def table(name, fn):
        fn(pd.read_csv(d / name, keep_default_na=False)).to_csv(d / name, index=False)

    return SimpleNamespace(dir=d, edit=edit, table=table)


def _texts(pkg, severity="blocks"):
    return " | ".join(p.text for p in results.check(pkg.dir) if p.severity == severity)


def _sign(pkg, **kw):
    return results.sign(pkg.dir, **{"by": "R. Viewer", "role": "PI", "at": AT, "answers": YES, **kw})


def test_a_good_package_passes_signs_and_loads(pkg):
    assert results.check(pkg.dir) == ()
    _sign(pkg)
    got = results.load(pkg.dir)
    assert got.spec.name == "de_planted" and len(got.results) == 3
    assert got.signoff["name"] == "R. Viewer" and set(got.signoff["files"]) == {
        "package.json", "results.csv", "genes.csv", "groups.csv", "script.R"}


@pytest.mark.parametrize("edit, says", [
    ({"method": "nope"}, "no declared method"),
    ({"analysis": "marker-analysis"}, "belongs to differential-expression"),
    ({"settings": {}}, "'design'"),
    ({"random_seed": None}, "random seed"),
    ({"random_seed": ...}, "random_seed"),
    ({"package_versions": {}}, "package versions"),
    ({"inputs": [{"name": "x", "sha256": "abc"}]}, "sha256"),
    ({"script": "../script.R"}, "script"),
    ({"replicate_unit": "cell"}, "needs donors as replicates"),
    ({"contrast": ""}, "which conditions"),
    ({"contrast": ["ko", "other"]}, "does not have: other"),
    ({"genes_dropped": [{"gene": "A", "reason": ""}]}, "no reason: A"),
])
def test_package_json_problems_block(pkg, edit, says):
    pkg.edit(**edit)
    assert says in _texts(pkg)


@pytest.mark.parametrize("name, fn, says", [
    ("results.csv", lambda d: d.drop(columns="FDR"), "missing columns FDR"),
    ("results.csv", lambda d: d.assign(not_ours=1), "another method's column"),
    ("results.csv", lambda d: d.assign(gene=["A", "B", "ZZ"]), "not in genes.csv: ZZ"),
    ("results.csv", lambda d: d.assign(gene=["A", "NA", "NegControlProbe_1"]), "control probes are among"),
    ("results.csv", lambda d: d.iloc[:2], "absent from the results with no explanation"),
    ("genes.csv", lambda d: d.assign(is_control=False), "control probes are listed as genes"),
    ("genes.csv", lambda d: d.assign(tested="maybe"), "must be true or false"),
    ("groups.csv", lambda d: d[d["sample"] != "s1"].assign(donor=["d0", "d0", "d3", "d4", "d5"]),
     "'wt' has 1 donor"),
    ("groups.csv", lambda d: d.assign(condition="wt"), "fewer than two conditions"),
    ("groups.csv", lambda d: d.assign(donor=[""] * 6), "no donor"),
    ("groups.csv", lambda d: d.drop(columns="condition"), "no column condition"),
    ("groups.csv", lambda d: d.assign(sample="s0"), "more than one"),
    ("groups.csv", lambda d: d.assign(cell_id=[1, 2, 3, 1, 2, 3]),                                       # each sample counts from 1
     "the same cell_id more than once, such as 1. A cell is found by its ID alone: with several samples, put the name of its sample in front"),
    ("groups.csv", lambda d: d.assign(cell_id=["a", "b", "", "", "", "c"]), "groups.csv has rows without a cell_id (3 in all) beside rows with one"),
])
def test_table_problems_block(pkg, name, fn, says):
    pkg.table(name, fn)
    assert says in _texts(pkg)


def test_a_row_with_a_number_but_no_name_blocks(pkg):
    """It would otherwise be signed, and stop every reader of the study afterwards."""
    pkg.table("results.csv", lambda d: d.assign(cell_type=["T", "", "T"]))
    assert "has a logFC but no cell_type" in _texts(pkg)


def test_a_gene_called_na_can_be_read_after_loading(pkg):
    _sign(pkg)
    got = results.load(pkg.dir)
    assert [r.subject.one("g").id for r in analyses.read(got.spec, got.results)] == ["A", "B", "NA"]


@pytest.mark.parametrize("receptor, says", [("A_B", ""), ("A_ZZ", "1 gene(s) in the results are not in genes.csv: ZZ")])
def test_each_part_of_a_complex_is_looked_up(pkg, receptor, says):
    pkg.edit(analysis="cell-communication", method="communication_planted")
    pkg.table("results.csv", lambda d: pd.DataFrame({
        "ligand": ["A"], "receptor": [receptor], "source": ["T"], "target": ["B cell"], "logFC": [1], "FDR": [0.1]}))
    assert _texts(pkg) == says


def test_regions_are_matched_to_the_cells_in_them(pkg):
    pkg.edit(analysis="spatial-domains", method="domains_planted")
    pkg.table("results.csv", lambda d: pd.DataFrame({"region": [1, 2], "logFC": [10, 20], "FDR": [0, 0]}))
    assert _texts(pkg) == "" and "which region each cell is in" in _texts(pkg, "warns")
    cells = pd.DataFrame({"cell_id": ["a", "b"], "sample": "s0", "donor": "d0", "domain": [1, 3]})
    pkg.table("groups.csv", lambda d: cells)
    assert _texts(pkg) == "groups.csv has no cells for region(s) 2"


def test_a_dropped_gene_with_a_reason_is_explained(pkg):
    pkg.table("results.csv", lambda d: d.iloc[:2])
    pkg.edit(genes_dropped=[{"gene": "NA", "reason": "low counts"}])
    assert _texts(pkg) == ""


def test_samples_as_replicates_block_only_when_donors_repeat(pkg):
    pkg.edit(replicate_unit="sample")
    assert _texts(pkg) == ""
    pkg.table("groups.csv", lambda d: d.assign(donor=["d0", "d0", "d2", "d3", "d4", "d5"]))
    assert "6 samples come from only 5 donors" in _texts(pkg)
    pkg.edit(replicate_unit="donor")
    assert _texts(pkg) == "" and "2 donor(s)" in _texts(pkg, "warns")


def test_sign_refuses_blocks_and_an_unfinished_checklist(pkg):
    for answers, notes in (({}, {}), ({**YES, "biology": False}, {}), ({**YES, "biology": "yes"}, {}),
                           ({**YES, "extra": True}, {})):
        with pytest.raises(PackageRefused, match="checklist"):
            _sign(pkg, answers=answers, notes=notes)
    _sign(pkg, answers={**YES, "biology": False}, notes={"biology": "no T cells expected"})
    with pytest.raises(PackageRefused, match="date"):
        _sign(pkg, at="yesterday")
    with pytest.raises(PackageRefused, match="name"):
        _sign(pkg, by=" ")
    pkg.edit(random_seed=None)
    with pytest.raises(PackageRefused, match="random seed"):
        _sign(pkg)


def test_load_refuses_unsigned_and_names_what_moved(pkg):
    with pytest.raises(PackageRefused, match="not signed"):
        results.load(pkg.dir)
    _sign(pkg)
    (pkg.dir / "extra.txt").write_text("x")
    (pkg.dir / "script.R").unlink()
    pkg.table("results.csv", lambda d: d.assign(logFC=9))
    with pytest.raises(PackageRefused, match="results.csv was changed; extra.txt was added; script.R was removed"):
        results.load(pkg.dir)


def test_a_handwritten_signoff_does_not_bypass_the_checks(pkg):
    path = _sign(pkg)
    pkg.edit(random_seed=None)
    raw = json.loads(path.read_text())
    from panoscope.platforms.base import digest
    raw["files"]["package.json"] = digest(pkg.dir / "package.json")
    path.write_text(json.dumps(raw))
    with pytest.raises(PackageRefused, match="no longer passes"):
        results.load(pkg.dir)
    raw["answers"] = {}
    path.write_text(json.dumps(raw))
    with pytest.raises(PackageRefused, match="incomplete"):
        results.load(pkg.dir)


def test_links_and_subfolders_are_refused(pkg, tmp_path):
    (tmp_path / "outside").write_text("x")
    (pkg.dir / "link").symlink_to(tmp_path / "outside")
    assert "is a link" in _texts(pkg)
    (pkg.dir / "link").unlink()
    (pkg.dir / "sub").mkdir()
    assert "no subfolders" in _texts(pkg)


@pytest.fixture
def study(tmp_path):
    d = tmp_path / "root" / "studies" / "st"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{}")
    return Study.open("st", tmp_path / "root")


def test_held_out_stays_out(pkg, study):
    pkg.edit(held_out=True)
    _sign(pkg)
    with pytest.raises(PackageRefused, match="design is not frozen"):
        results.load(pkg.dir)
    with pytest.raises(PackageRefused, match="design is not frozen"):
        results.import_into(study, pkg.dir)
    assert results.load(pkg.dir, allow_held_out=True)


def test_import_copies_once_and_never_replaces(pkg, study):
    assert results.for_study(study) == ()
    _sign(pkg)
    dest = results.import_into(study, pkg.dir)
    assert dest == study.inputs / "packages" / "differential-expression__de_planted"
    assert results.import_into(study, pkg.dir) == dest
    assert [p.spec.name for p in results.for_study(study)] == ["de_planted"]
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]
    pkg.edit(random_seed=2)
    _sign(pkg)
    with pytest.raises(PackageRefused, match="already has a different"):
        results.import_into(study, pkg.dir)
    pkg.edit(study="other")
    _sign(pkg)
    with pytest.raises(PackageRefused, match="not 'st'"):
        results.import_into(study, pkg.dir)
    (dest / "results.csv").write_text("gene\n")
    with pytest.raises(PackageRefused, match="changed"):
        results.for_study(study)


def test_who_shares_a_donor_is_the_same_everywhere_or_the_import_stops(pkg, study):
    """That decides the replicates. Another name for the same donor is no disagreement."""
    def confirmed(*donors):
        pd.DataFrame({"sample": ["s0", "s1", "s2"], "donor": donors}).to_csv(study.inputs / "samples.csv", index=False)

    study.inputs.mkdir()
    _sign(pkg)
    (study.inputs / "samples.csv").write_text("sample\ns0\n")          # says nothing about donors
    results.import_into(study, pkg.dir)
    shutil.rmtree(study.inputs / "packages")
    confirmed("Ada", "Ada", "Ben")
    with pytest.raises(PackageRefused, match="s0 and s1 are from two donors, and the opposite was confirmed"):
        results.import_into(study, pkg.dir)
    assert results.for_study(study) == ()
    confirmed("Ada", "", "")                                        # two unknown donors are not one donor
    results.import_into(study, pkg.dir)

    pkg.edit(analysis="cell-communication", method="communication_planted")
    pkg.table("results.csv", lambda d: pd.DataFrame({
        "ligand": ["A"], "receptor": ["B"], "source": ["T"], "target": ["B cell"], "logFC": [1], "FDR": [0.1]}))
    pkg.table("groups.csv", lambda d: d.assign(donor=["d0", "d1", "d2", "d3", "d3", "d5"]))
    _sign(pkg)
    with pytest.raises(PackageRefused, match="s3 and s4 are from one donor, and the opposite was said by de_planted"):
        results.import_into(study, pkg.dir)


def test_a_table_with_other_cluster_names_is_not_imported(pkg, study):
    """It would line up with nothing in the study, and each cluster would then read as not compared."""
    def about(*clusters):
        pkg.table("results.csv", lambda d: pd.DataFrame({"gene": ["A", "B", "NA"], "cluster": clusters, "logFC": 1, "FDR": 0.1}))
        _sign(pkg)

    pkg.edit(analysis="marker-analysis", method="markers_planted")
    declared = Study.open("st", study.data_root)
    (declared.dir / "manifest.json").write_text('{"clusters": ["c1", "c2"]}')
    clear_cache()
    about("c1", "0", "3")
    with pytest.raises(PackageRefused, match="clusters that st does not have: 0, 3. It has c1, c2"):
        results.import_into(declared, pkg.dir)
    about("1", "Cluster 2", "NoSig")                                # the same clusters by their numbers, and a gene that marks none
    results.import_into(declared, pkg.dir)
    assert list(results.for_study(declared)[0].results["cluster"]) == ["c1", "c2", "NoSig"]


def test_genes_of_another_panel_mean_data_of_another_study(pkg, study, monkeypatch):
    from panoscope import platforms
    from panoscope.types.measured import Frame

    study.inputs.mkdir()
    (study.inputs / "panel.parquet").touch()
    frame = Frame(EntityKind.GENE, "panel:st", frozenset({"a", "NA"}))
    monkeypatch.setattr(platforms, "for_study", lambda s: SimpleNamespace(frames=lambda s: (frame,)))
    _sign(pkg)
    with pytest.raises(PackageRefused, match="1 gene.* not among the genes measured in st: B. It may"):         # its control probe is no gene
        results.import_into(study, pkg.dir)
    (study.inputs / "left_out.csv").write_text("gene,why\nB,custom\n")                              # measured, though not analysed
    assert results.import_into(study, pkg.dir)


def test_cells_with_other_names_are_not_imported(pkg, study):
    """Nothing in the study would find them, and a test would say that the result names no region."""
    study.viz.mkdir(parents=True)
    pd.DataFrame({"cell_id": [100000.0, 2, 3, 4, 5, 6, 7], "cluster": "c1"}).to_parquet(study.viz / "cells.parquet")
    pkg.table("groups.csv", lambda d: d.assign(cell_id=[f"a{i}" for i in range(6)]))
    _sign(pkg)
    with pytest.raises(PackageRefused, match="no cell of groups.csv is in st: it has IDs such as a0, and the study such as 100000. Give"):
        results.import_into(study, pkg.dir)
    pkg.table("groups.csv", lambda d: d.assign(cell_id=["1e+05", "2", "3", "4", "5", "99"]))         # as R writes them; one was left out here
    _sign(pkg)
    results.import_into(study, pkg.dir)
    assert results.for_study(study)[0].groups["cell_id"][0] == "100000"


@pytest.mark.parametrize("none", ["", " ", "NA"])                                                  # R writes NA
def test_one_row_for_each_sample_may_leave_the_cells_blank(pkg, study, none):
    """Six blanks were one cell, listed six times. A study that held such a result, signed long before, no longer opened. Then each
    row was counted as a cell: "1 of 3 cells of this donor are in c1", in a study that says nothing of its cells."""
    study.viz.mkdir(parents=True)
    pd.DataFrame({"cell_id": ["1", "2"], "cluster": "c1"}).to_parquet(study.viz / "cells.parquet")
    pkg.table("groups.csv", lambda d: d.assign(cell_id=none))
    assert _texts(pkg) == ""
    _sign(pkg)
    results.import_into(study, pkg.dir)
    assert "cell_id" not in (groups := results.for_study(study)[0].groups) and len(groups) == 6


def test_one_cell_without_an_id_closes_no_study(pkg):
    """It always passed, so a result that somebody signed may hold one, and a signed result is checked each time it is read."""
    pkg.table("groups.csv", lambda d: d.assign(cell_id=["a", "b", "c", "d", "e", ""]))
    assert _texts(pkg) == ""


def test_two_spellings_of_one_donor_and_what_the_signer_was_told_are_passed_on(pkg):
    pkg.table("groups.csv", lambda d: d.assign(donor=["P 1", "p_1", "d2", "d3", "d4", "d5"]))
    assert "these donor names may stand for one person, and are counted as several: P 1 and p_1" in _texts(pkg, "warns")
    _sign(pkg, answers={**YES, "biology": False}, notes={"biology": "No T cell markers were found."})
    said = " | ".join(results.cautions(results.load(pkg.dir)))
    assert "P 1 and p_1" in said and "answered no to “Is the known biology present?” No T cell markers" in said


def test_commands_return_exit_codes(pkg, study, monkeypatch, capsys):
    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(study.data_root))
    assert results.cmd_check(str(pkg.dir)) == 0
    assert results.cmd_import("st", str(pkg.dir)) == 1
    assert results.cmd_sign(str(pkg.dir), by="R", at=AT, ask=lambda q: "") == 1
    assert results.cmd_sign(str(pkg.dir), by="R", at=AT, ask=lambda q: "yes") == 0
    assert results.cmd_import("st", str(pkg.dir)) == 0
    pkg.edit(settings={})
    assert results.cmd_check(str(pkg.dir)) == 1
    assert results.cmd_sign(str(pkg.dir), by="R", at=AT, ask=lambda q: "yes") == 1
    assert "[blocks]" in capsys.readouterr().out
