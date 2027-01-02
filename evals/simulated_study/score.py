"""Does Panoscope find what was planted in the made-up study, and leave the rest alone?

    PANOSCOPE_DATA_ROOT=<the folder load_study built in> python -m evals.simulated_study.score <sim folder>

Every line is one question with a known answer. A doubt that was planted has to be supported, and one that was not has to be
argued against or left open. "could not tell" is counted apart: it is honest, and it is no answer.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from panoscope import tests_library
from panoscope.agents.evidence import Book
from panoscope.cases.bench import Bench
from panoscope.data.study import Study
from evals.simulated_study.load_study import ID

YES, NO = "supports", "argues_against"


def asked(t: dict) -> list[tuple[str, str, str, dict, str]]:
    """(analysis, test, the cluster it is about, its settings, what has to come out)"""
    c = {k: f"c{v}" for k, v in t["cluster_of"].items()}
    tumour, tcell, treated = c["Tumor"], c["T_Cells"], {"condition": "treated", "reference": "control"}
    de, da, sv = "differential-expression", "differential-abundance", "spatially-variable-genes"
    return [
        *(("marker-analysis", "rival_markers", u, {"unit": u, "rival": rival}, want) for u, rival, want in (
            (c["B_Cells"], "B_Cells", YES), (c["B_Cells"], "T_Cells", NO), (tcell, "T_Cells", YES), (tcell, "B_Cells", NO),
            (c["Dendritic"], "B_Cells", NO), (c["Endothelial"], "Endothelial", YES), (c["Mast_Cells"], "Macrophages", NO))),
        *(("marker-analysis", "neighbour_bleed", u, {"gene": g, "unit": u, "other": o}, want) for g, u, o, want in (
            ("CD3E", c["B_Cells"], tcell, YES), ("LUM", c["Mast_Cells"], c["Stromal"], YES), ("MS4A1", c["B_Cells"], tcell, NO), ("LUM", c["Stromal"], tcell, NO))),
        ("marker-analysis", "mixture", c["Stromal"], {"unit": c["Stromal"], "other": tumour}, NO),
        ("marker-analysis", "mixture", c["B_Cells"], {"unit": c["B_Cells"], "other": tcell}, NO),
        *((de, "replicate_driven", tumour, {"unit": tumour, "gene": g, **treated}, want)
          for g, want in ((t["one_donor_only"], YES), *((g, NO) for g in t["up_in_treated_tumour"]))),
        *((de, "composition_shift", tumour, {"unit": tumour, "gene": g, **treated}, NO) for g in t["up_in_treated_tumour"][:3]),
        (da, "replicate_driven", tcell, {"unit": tcell, **treated}, NO),
        (da, "shared_total", tcell, {"unit": tcell, **treated}, NO),
        ("neighbourhood-analysis", "chance_adjacency", tcell, {"unit": tcell, "other": c["B_Cells"]}, NO),
        ("neighbourhood-analysis", "chance_adjacency", tcell, {"unit": tcell, "other": c["Mast_Cells"]}, YES),
        ("cell-communication", "within_reach", tcell, {"source": tcell, "target": c["B_Cells"]}, NO),
        *((sv, "pattern_within_type", tumour, {"gene": g, "unit": tumour}, NO) for g in t["gradient_in_tumour"]),
        *((sv, "pattern_within_type", u, {"gene": g, "unit": u}, YES) for g, u in (("ERBB2", tumour), ("CD3E", tcell), ("LUM", c["Stromal"]))),
        ("gene-coexpression", "same_cell", c["Stromal"], {"genes": ",".join(t["stromal_module"]), "unit": c["Stromal"]}, NO),
        *(("marker-analysis", "panel_capability", tumour, {"gene": g}, YES) for g in (*t["never_measured"], t["silent"])),
        ("marker-analysis", "panel_capability", tumour, {"gene": "ERBB2"}, NO),
    ]


def main(sim: Path) -> None:
    t = json.loads((sim / "truth.json").read_text())
    study = Study.open(ID)
    book = Book(study)
    bench, tally = Bench(study, book), Counter()
    for analysis, test, unit, settings, want in asked(t):
        if "rival" in settings:                                      # as the reference list spells it
            settings["rival"] = book.listed(settings["rival"]) or settings["rival"]
        try:
            r = tests_library.run(test, bench.context(unit, analysis, test, settings), **settings)
            got, said = str(r.outcome), r.summary
        except ValueError as e:
            got, said = "refused", str(e)
        mark = "right" if got == want else "could not tell" if got == "cannot_tell" else "WRONG"
        tally[mark] += 1
        print(f"{mark:14} {test:20} {' '.join(map(str, settings.values())):42.42} {said[:230]}")
    merged = f"c{t['cluster_of']['Merged']}"
    mark = "right" if merged in book.unmarked else "WRONG"
    tally[mark] += 1
    print(f"{mark:14} {'the merged cluster':20} {merged:42} {book.unmarked.get(merged, 'nothing is said of it')}")
    print("\ntests:", dict(tally))
    print("\nwhat the app holds of each result:")
    for a in book.analyses:
        rows = book.rows_about(a, n=4)
        print(f"  {a} ({', '.join(book.methods(a))}), {len(book.row_ids(a))} rows")
        for f in rows:
            print("     ", f.text[:210])
    for gene in (*t["never_measured"], t["silent"], "ERBB2", "MS4A1"):
        print("  ", book.gene(gene, "c0").text)
    for u in book.units:
        print("  ", u, book.markers(u).text[:200])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
