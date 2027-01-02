"""A method's table alone becomes a package: what the study knows is filled in, and what nobody said stays missing in every reader's sight."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from panoscope import cli, results
from panoscope.data.study import Study

JAZZ = pd.DataFrame({"gene": ["KRT7", "LUM", "NOTHING"], "top_cluster": ["c1", "c2", "NoSig"], "glm_coef": [9.0, 8.0, 0.0], "pearson": [.9, .8, 0.0],
                     "max_gg_corr": [.9, .8, .1], "max_gc_corr": [.9, .8, .1]})
SEURAT = pd.DataFrame({"gene": ["KRT7"], "cluster": ["c1"], "avg_log2FC": [2.0], "pct.1": [.9], "pct.2": [.1], "p_val": [1e-9], "p_val_adj": [1e-8]})
YES = dict.fromkeys(results.CHECKLIST, True)


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(root))
    d = root / "studies" / "st"
    (d / "inputs").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"dataset_id": "st", "platform": "Xenium", "tissue": "human breast cancer", "samples": ["S1"]}))
    pd.DataFrame({"gene": ["KRT7", "LUM", "NOTHING", "CD3D"]}).to_parquet(d / "inputs" / "panel.parquet", index=False)
    return Study.open("st", root)


def table(tmp_path, frame, name="t.csv"):
    frame.to_csv(tmp_path / name, index=False)
    return tmp_path / name


def test_a_jazzpanda_table_needs_nothing_but_a_signature(study, tmp_path):
    at = table(tmp_path, JAZZ)
    folder = results.draft(study, at)
    problems = results.check(folder)
    assert not [p.text for p in problems if p.severity == "blocks"]
    said = " ".join(p.text for p in problems)
    assert "not recorded: the package version, the random seed, the script" in said and "cannot be repeated" in said
    assert (folder / "results.csv").read_bytes() == at.read_bytes()
    with pytest.raises(results.PackageRefused, match="not signed"):                  # a draft is never a result
        results.import_into(study, folder)
    results.sign(folder, by="Ana", at="2027-01-02", answers=YES)
    results.import_into(study, folder)
    [p] = results.for_study(study)
    assert any("cannot be repeated" in c for c in results.cautions(p))               # each later reader is told too
    assert results.not_tested(p) == {"CD3D": "was measured, but not tested", "KRT7": "", "LUM": "", "NOTHING": ""}


def test_of_a_method_that_drops_genes_a_missing_row_is_not_called_untested(study, tmp_path):
    folder = results.draft(study, table(tmp_path, SEURAT), version="5.1.0", seed="42")
    assert not [p.text for p in results.check(folder) if p.severity == "blocks"]
    assert "nothing says whether 3 measured gene(s)" in " ".join(p.text for p in results.check(folder))
    assert "nothing says whether it was tested" in results.not_tested(results.peek(folder))["CD3D"]


def test_what_was_said_is_kept_and_a_new_draft_takes_the_signature_away(study, tmp_path):
    at, script = table(tmp_path, JAZZ), tmp_path / "run.R"
    script.write_text("library(jazzPanda)\n")
    folder = results.draft(study, at, version="1.2.0", seed="1", script=script, settings={"coef_cutoff": "0.1"})
    info = json.loads((folder / "package.json").read_text())
    assert (info["package_versions"], info["random_seed"], info["script"]) == ({"jazzPanda": "1.2.0"}, "1", "script.R")
    assert info["settings"]["coef_cutoff"] == "0.1" and info["settings"]["samples in the model"] == "not recorded"
    results.sign(folder, by="Ana", at="2027-01-02", answers=YES)
    assert results.draft(study, at) == folder and not (folder / results.SIGNOFF).exists()
    assert [p.name for p in folder.glob("script.*")] == ["script.txt"]


EDGER = pd.DataFrame({"gene": ["KRT7"], "cell_type": ["c1"], "contrast": ["treated vs control"], "logFC": [1.0], "logCPM": [1.0], "F": [1.0],
                      "PValue": [.1], "FDR": [.1]})


@pytest.fixture
def six(study):
    pd.DataFrame({"sample": [f"S{i}" for i in range(7)], "donor": [f"D{i}" for i in range(7)]}).to_csv(study.inputs / "samples.csv", index=False)
    return study


def test_a_comparison_needs_its_samples_and_what_was_counted(six, tmp_path):
    at, two = table(tmp_path, EDGER), {"treated": ["S0", "S1", "S2"], "control": ["S3", "S4", "S5"]}
    assert results.contrast_of(at) == ("treated", "control")
    folder = results.draft(six, at, conditions=two, replicate="donor")
    assert not [p.text for p in results.check(folder) if p.severity == "blocks"]
    p = results.peek(folder)
    assert p.info["settings"][results.PER_CONDITION] == "3 treated, 3 control"
    assert p.info["contrast"] == ["treated", "control"] and "S6" not in set(p.groups["sample"])           # in neither, so not compared
    by_cell = results.draft(six, at, conditions=two, replicate="cell")
    assert any("donors as replicates" in p.text for p in results.check(by_cell) if p.severity == "blocks")


@pytest.mark.parametrize("more, says", [
    ({}, "does not say which samples were in each"), ({"conditions": {"treated": ["S0"], "control": []}}, "does not say which samples"),
    ({"conditions": {"treated": ["S0"], "control": ["S9"]}}, "no sample called S9"),
    ({"conditions": {"treated": ["S0"], "control": ["S0"]}}, "in both conditions"),
    ({"conditions": {"treated": ["S0"], "control": ["S1"]}}, "what counted as one observation")])
def test_a_comparison_that_says_too_little_is_refused_in_words(six, tmp_path, more, says):
    with pytest.raises(results.PackageRefused, match=says):
        results.draft(six, table(tmp_path, EDGER), **more)


def test_a_table_of_no_known_method_is_refused_in_words(study, tmp_path):
    with pytest.raises(results.PackageRefused, match="the columns of no method"):
        results.draft(study, table(tmp_path, pd.DataFrame({"a": [1]})))


def test_the_command_writes_the_draft_and_names_what_is_wrong(study, tmp_path, capsys):
    at = table(tmp_path, JAZZ)
    assert cli.main(["results", "draft", str(at), "--study", "st", "--setting", "coef_cutoff=0.1"]) == 0
    assert "wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no setting called typo"):
        cli.main(["results", "draft", str(at), "--study", "st", "--setting", "typo=1"])
