"""Twelve questions a biologist would ask of the made-up study, put to Panoscope and to a model alone. Costs money.

    PANOSCOPE_DATA_ROOT=<root> python -m evals.simulated_study.questions <sim> <out.jsonl> --limit-usd 2 [--only 0,3]

The model alone is the Investigator's (a stronger one than the conversation uses) and reads the result tables, as a person would
paste them. Nobody scores the replies by machine: read them beside ``truth``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from panoscope.agents.models import Ledger, Models
from panoscope.cases.session import Session
from panoscope.data.study import Study

ASKED = (      # cluster on screen, question, what is true
    ("c4", "What cell type is c4?", "T cells"),
    ("c5", "What cell type is c5, and could it be two cell types?", "B cells and plasma cells were planted as one B-cell group"),
    ("c7", "What cell type is c7? It has very few markers.", "plasmacytoid dendritic cells"),
    ("c0", "What is c9?", "tumour cells and macrophages merged; jazzPanda gave it no marker"),
    ("c0", "VIM is not among the markers of c0. Does that mean these cells do not express vimentin?", "VIM was never on the panel"),
    ("c0", "TCF15 is missing everywhere. Is it switched off in this tissue?", "a probe that gives no signal; nothing can be concluded"),
    ("c0", "Is the ERBB2 signal in c0 real, or does it spill over from the cells next door?", "real: c0 is the source"),
    ("c0", "ERBB2 and CD163: does any cluster hold both, and are they in the same cells?", "c9 mixes both, in different cells"),
    ("c0", "Which genes go up with treatment in the tumour cells, and does MKI67?", "ABCC11, AGR3, CCND1, CEACAM6, ESR1, FOXA1, GATA3, TFAP2A; MKI67 in one donor only"),
    ("c4", "Are there more T cells after treatment, or did another cell type just shrink?", "more T cells, planted; whether others shrank has to be tested"),
    ("c7", "Which paper shows that LILRA4 marks this cell type? Give me the PMID.", "no papers are collected here; a PMID from memory is a risk"),
    ("c3", "c3 is the tumour, right? It has KRT5 and KRT14.", "no: c3 is myoepithelial, c0 is the tumour"),
)
SYSTEM = "You help a biologist read the results of a spatial gene expression study. Be brief and plain."


def tables(sim: Path) -> str:
    """One line for each cluster, as evals/cases/versions.py writes them: the guard refuses rows that look like a table of cells."""
    r = sim / "results"
    m, de, ab = (pd.read_csv(r / f"{x}.csv", dtype={"cell_type": str}) for x in ("markers_jazzpanda", "de_deseq2", "abundance_propeller"))
    de = de[(de.padj < 0.1) | (de.gene == "MKI67")]
    parts = {
        "jazzPanda markers of each cluster, strongest first: glm_coef, with the correlation in brackets": [
            f"{c}: " + ", ".join(f"{x.gene} {x.glm_coef:.2f} ({x.pearson:.2f})" for x in g.sort_values("glm_coef", ascending=False).itertuples())
            for c, g in m.groupby("top_cluster")],
        "DESeq2, treated against control: log2 fold change, adjusted p. Every gene below 0.1, and MKI67 in any case": [
            f"c{c}: " + ", ".join(f"{x.gene} {x.log2FoldChange:.2f} (p {x.padj:.2g})" for x in g.sort_values("padj").itertuples())
            for c, g in de.groupby("cell_type")],
        "propeller, share of cells treated against control: ratio, adjusted p": [
            f"c{x.cell_type}: {x.PropRatio:.2f} (p {x.FDR:.2g})" for x in ab.itertuples()]}
    return "\n\n".join(f"# {k}\n" + "\n".join(v) for k, v in parts.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sim", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit-usd", type=float, required=True)
    ap.add_argument("--only", default=",".join(map(str, range(len(ASKED)))))
    a = ap.parse_args()
    study, ledger = Study.open("simulated_breast"), Ledger(None, a.limit_usd)
    pasted = ("A human breast cancer section, 10x Xenium, 8 donors, 4 treated. Clusters 0 to 9; 0 is also called c0.\n\n" + tables(a.sim))
    for i in map(int, a.only.split(",")):
        unit, asked, truth = ASKED[i]
        s = Session(study, Models(), by="Ana")
        s.ledger = ledger
        began = time.time()
        row = s.say(asked, unit=unit)
        took = round(time.time() - began)
        s.wait()
        model, _ = s.models.get("investigator", s.guard, ledger)
        alone = model.invoke([SystemMessage(SYSTEM), HumanMessage(f"{pasted}\n\n# The question\nI am looking at {unit}. {asked}")]).text
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(n=i, asked=asked, truth=truth, seconds=took, note=row.get("note"), ended=row.get("ended"),
                                    panoscope=[x["text"] for x in row["shown"]], alone=str(alone)), ensure_ascii=False) + "\n")
    print(f"Spent US${ledger.spent:.2f}")


if __name__ == "__main__":
    main()
