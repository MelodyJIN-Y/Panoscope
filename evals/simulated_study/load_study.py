"""Load the made-up study the way a lab would: the .h5ad, then each real result as a signed package, then the build.

    PANOSCOPE_DATA_ROOT=<new folder> python -m evals.simulated_study.load_study <sim folder>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from panoscope import analyses, results
from panoscope.convert import load
from panoscope.pipeline.run import run
from panoscope.platforms.base import digest

ID = "simulated_breast"
VERSIONS = {"limma": "3.68.5", "edgeR": "4.10.5", "jazzPanda": "1.4.0", "Seurat": "5.5.1"}


def package(sim: Path, name: str, out: Path, obs: pd.DataFrame, genes: list[str]) -> Path:
    spec = analyses.SPECS[name]
    table = pd.read_csv(sim / "results" / f"{name}.csv", dtype=str, keep_default_na=False)
    d = out / name
    d.mkdir(parents=True)
    table.to_csv(d / "results.csv", index=False)
    compares = analyses.ANALYSES[spec.analysis].needs_conditions
    said = results.package._result_genes(spec, table) if "g" in spec.roles else set(genes)
    pd.DataFrame({"gene": genes, "is_control": "false", "tested": ["true" if g in said else "false" for g in genes]}).to_csv(d / "genes.csv", index=False)
    groups = obs[["cell_id", "sample", "donor", "condition", "cluster"]]
    if spec.analysis == "spatial-domains":
        groups = groups.merge(pd.read_csv(sim / "results" / "domain_of_cell.csv", dtype=str), on="cell_id")
    groups.to_csv(d / "groups.csv", index=False)
    shutil.copyfile(Path(__file__).with_name("analyse.R"), d / "script.R")
    (d / "package.json").write_text(json.dumps({
        "study": ID, "analysis": spec.analysis, "method": name, "contrast": ["treated", "control"] if compares else "",
        "package_versions": {spec.package: VERSIONS.get(spec.package, "see script")}, "settings": dict.fromkeys(spec.settings_to_record, "see script.R"),
        "random_seed": 2027, "script": "script.R", "inputs": [{"name": "counts.mtx", "sha256": digest(sim / "forR" / "counts.mtx")}],
        "genes_dropped": [{"gene": g, "reason": "too little signal for this method"} for g in genes if g not in said],
        "replicate_unit": "donor", "published_comparison": "made-up data", "team_checks": "made-up data", "known_problems": [],
    }))
    results.sign(d, by="Simulated signer", at="2027-01-02", answers=dict.fromkeys(results.CHECKLIST, True))
    return d


def main(sim: Path) -> None:
    obs = pd.read_csv(sim / "forR" / "obs.csv", dtype=str).rename(columns={"cell": "cell_id"})
    genes = (sim / "forR" / "genes.txt").read_text().split()
    p = load.propose(sim / "merged", platform="Xenium")
    asked = {q.key: q for q in p.questions}
    made = load.load(p, load.answered(p, {"donors": {}, "xy": ""}), stated={"assay": "Xenium", "tissue": "human breast cancer", "clustering_mode": "joint"},
                     by="Ana", at="2027-01-02", study_id=ID)
    print("loaded", len(asked["donors"].names), "samples", *made.notes, sep="\n  ")
    out = sim / "packages"                                      # has to be new: a signed package is never written over
    for f in sorted((sim / "results").glob("*.csv")):
        if f.stem not in analyses.SPECS:
            continue
        try:
            d = package(sim, f.stem, out, obs, genes)
            print("added", f.stem, *load.add(made.study, packages=[d]), sep="\n  ")
        except ValueError as exc:
            print("REFUSED", f.stem, exc)
    run(ID)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
