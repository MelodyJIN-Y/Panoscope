"""What the guard must stop, and what it must let through. Every value and name here is made up."""
import json

import pytest

from panoscope.agents.guard import Guard
from panoscope.data.study import Study

STOP = {
    "a table of cells": [
        "1,c1,847.26,326.19\n2,c1,826.34,328.03\n4,c1,824.23,334.25",
        "| 1 | c1 | 847.26 | 326.19 |\n| 2 | c1 | 826.34 | 328.03 |\n| 4 | c1 | 824.23 | 334.25 |",
        "  cell cluster     x     y\n1    1      c1 847.2 326.1\n2    2      c1 826.3 328.0\n3    4      c1 824.2 334.2",
        json.dumps([[i, "c1", 12, 0, 3] for i in range(1, 6)]),
        "1,Macrophage,12,0,3\n2,Macrophage,9,1,0\n4,T cell,0,7,2\n5,T cell,1,9,4",
        "1\tc1\t12\t0\tkept\n2\tc1\t9\t1\tkept\n4\tc2\t0\t7\tkept",
        "1,c1,8.4726e+02,3.2619e+02\n2,c1,8.2634e+02,3.2803e+02\n4,c1,8.2423e+02,3.3425e+02",
        "One row of it is 12345,c8,0,0,3,1,0.", '12345,"c8",1234.5,2345.6', '[12345, "c8", 0, 0, 3]', "12345\tc8\t0\t0\t3\n12346\tc8\t1\t0\t2",
        "847.26,326.19\n826.34,328.03\n824.23,334.25",
        "\n".join(f"{i},{i + 3},{i * 7 % 11 + 1}" for i in range(1, 20)),
    ],
    "a position": [
        json.dumps([{"cell": i, "cluster": "c1", "x": 847.26 + i, "y": 326.19} for i in range(4)]),
        "the odd cell is at x=847.26, y=326.19", "it is at (847.26, 326.19)", "{'x': 847.26, 'y': 326.19}",
        "it is at (847, 326) on the slide", "it is at 847.26 326.19", "center_x: 5021.4, center_y: 3377.9",
        "CenterX_global_px=104523, CenterY_global_px=88211", "POINT (847.26 326.19)", "at (8.4726e+02, 3.2619e+02)",
        "x_centroid,y_centroid\n847.26,326.19", "cell 12345 of c8 is at x 1234.5 y 2345.6", "x 847.26, y 326.19", "X 847.26 µm, Y 326.19 µm",
    ],
    "a cell ID": [
        "look at aaaadnje-1", "look at AAACCTGAGAAACCAT-1", "look at P07_AAACCTGAGAAACCAT-1", "look at c_1_12_345",
        "look at 1132915601442719251", "look at s_008um_00269_00526-1", '{"cell_id": 12345}', "AAACCTGAGAAACCAT",
    ],
    "a file path": [
        "/Users/ana/patients/07/cells.csv", "`/Users/ana/cells.csv`", "path:/Users/ana/cells.csv", "file:///Users/ana/x",
        "/stornext/Projects/ana/x.csv", "/scratch/ab12/ana/x.csv", "C:\\Users\\ana\\x.csv", "\\\\filer\\ana\\x.csv", "~/lab/x",
        "/anything/with/three.parts", "s3://a-lab/patient-7/cells", "S3://a-lab/x", "gs://a-lab/cells.csv", "data/okafor_ngozi/cells.csv", "../raw/cells.csv.gz",
    ],
    "a key": [
        "sk-ant-api03-" + "A1b2C3d4" * 4, "NCBI_API_KEY=" + "0a1b2c3d4e5f" * 3, "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q",
        "ghp_" + "A1b2C3d4E5f6" * 3,
    ],
    "a patient's number or date of birth": ["UR4471023 had chemotherapy", "MRN: 0044710", "DOB 12/03/1961"],
    "an email address": ["write to someone@example.org"],
}

PASS = """Is c8 a plasmacytoid dendritic cell or a B cell?
KRT5, KRT14 and ACTA2 point to myoepithelial cells.
The hybridisation was repeated at 10x, 20x and 40x.
We used a 1:200 dilution of anti-CD3 and 1:500 of anti-CD20.
Mice were dosed at 5 mg/kg on days 0, 3, 7 and 14.
The block was cut on 12/03/2024 and stained on 2024-03-15.
The log fold change is 1.8 with an adjusted p of 3.2e-08.
ERBB2 sits on chr17:37844167-37886679 in hg19.
XIST maps to X:73820651-73852753 in GRCh38.
The odds ratio was 2.31 (95% CI 1.42, 3.76).
Mean age was 54.2 (95% CI 51.8, 56.6) years.
The share fell from 42.65, 38.12 and 31.07 percent across the three grades.
Median counts per cell were 184.5, 201.3 and 176.8 in the three runs.
The fitted line was y = 2.3x + 0.5.
We plotted expression with x = 10 um bins.
At x = 0 the curve crosses the axis.
The cell barcodes, UMIs and gene names were read from the matrix.
We filtered cell barcodes: fewer than 200 genes were dropped.
The columns are cell_id, x_centroid, y_centroid; I will not paste the values.
Which cell IDs, if any, should I remove first?
The forward primer was 5'-GATTACAGATTACAGGCT-3'.
The TATA box and the CACGTG motif are both present.
What does the sk-learn silhouette score say?
Expression was higher in cases than controls (12.41, 95% CI 10.02, 14.80; p < 0.001).
Slides were scanned at 0.2125 um per pixel.
Interferon alpha was detected at 312.45, 298.10 and 305.77 pg/ml.
The interquartile range was 24.75, 61.25.
The region of interest was 500 x 500 um.
See https://www.example.org/home/data/x for the CD4/CD8 and pg/ml values.
The columns are cell_id,cluster""".splitlines() + [
    "Patient characteristics\n1 | 54 | 23 | 12\n2 | 61 | 19 | 8\n3 | 47 | 30 | 15",
    "Day, dose, weight\n0, 5, 21.2\n3, 5, 20.8\n7, 5, 20.1",
    "cluster, cells, genes\n1, 5021, 184\n2, 3377, 201\n3, 2990, 176",
    "cluster, type, cells\n1, Macrophage, 5021\n2, T cell, 3377\n3, B cell, 2990",
    "rank, gene, cluster, glm_coef\n1, TCL1A, c8, 1.88\n2, LILRA4, c8, 1.75\n3, SPIB, c8, 0.92",
    "rank, cluster, cells, genes, share\n1, c6, 5021, 184, 0.21\n2, c5, 3377, 201, 0.18\n3, c2, 2990, 176, 0.12",
    "Our table is cells.csv, and https://www.example.org/tables/cells.csv holds the published one.",
]


@pytest.mark.parametrize("kind,text", [(k, t) for k, ts in STOP.items() for t in ts])
def test_private_things_are_found_and_taken_out_whatever_their_shape(kind, text):
    whole = f"What is wrong here?\n{text}\nPlease look."
    assert Guard().finds(whole) == kind
    left = Guard().without(whole)
    assert not Guard().finds(left) and left.startswith("What is wrong here?") and "Please look." in left
    assert f"[left out: {kind}]" in left


@pytest.mark.parametrize("text", PASS)
def test_ordinary_sentences_and_result_tables_pass(text):
    assert Guard().finds(text) is None and Guard().without(text) == text


def test_ids_that_hold_an_e_are_not_numbers():
    """Message and result IDs are random hex. "4e12" inside one is not a position."""
    import random
    import uuid
    r = random.Random(0)
    ids = [str(uuid.UUID(int=r.getrandbits(128))) for _ in range(4000)]
    assert any("4e12" in x or "3e11" in x for x in ids)
    assert Guard().finds("\n".join(ids)) is None
    assert Guard().finds("\n".join(x.replace("-", "") for x in ids)) is None


def test_one_sentence_does_not_cost_the_rest():
    paper = "TCL1A marks these cells. Scripts are in /home/user/run. LILRA4 was high."
    assert Guard().without(paper) == "TCL1A marks these cells. [left out: a file path] LILRA4 was high."


@pytest.fixture
def named(tmp_path):
    def make(samples, donors=()):
        s = tmp_path / "studies" / "kidney_cohort_7"
        (s / "inputs").mkdir(parents=True)
        (s / "manifest.json").write_text(json.dumps({"dataset_id": s.name, "samples": samples, "clusters": ["c1", "c2"]}))
        if donors:
            (s / "inputs" / "samples.csv").write_text("sample,donor\n" + "".join(f"{a},{b}\n" for a, b in zip(samples, donors)))
        return Guard.for_study(Study.open(s.name, data_root=tmp_path))
    return make


def test_samples_and_people_are_known_from_the_studys_own_tables(named):
    g = named(["P1", "Tumour_07", "Marchetti-R"], ["Okafor Ngozi", "UR4471023", "Rosa Marchetti"])
    for text in ("Tumour_07 looks different", "tumour 07 looks different", "P1 looks different", "both are from Okafor Ngozi",
                 "UR4471023 had chemotherapy", "Marchetti had chemotherapy", "in kidney_cohort_7", "see marchetti-r_c1"):
        assert g.finds(text), text
    for text in ("Is c1 a tumour cell?", "protein p1 is a control", "7 of 12 genes"):
        assert not g.finds(text), text


@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_the_names_in_a_table_of_cells_are_known_from_either_file(tmp_path, kind):
    """Only a csv was looked at, so the search for papers did not know a cell, a sample or a donor of a study without one."""
    import pandas as pd
    s = tmp_path / "studies" / "cohort_7"
    (s / "viz").mkdir(parents=True)
    (s / "manifest.json").write_text('{"dataset_id": "cohort_7", "clusters": ["c1"]}')
    cells = pd.DataFrame({"cell_id": ["aaab-1", "12"], "sample": ["kit_3", "kit_4"], "donor": ["Marchetti", "Okafor"], "cluster": "c1", "x": 0.0})
    cells.to_parquet(s / "viz" / "cells.parquet") if kind == "parquet" else cells.to_csv(s / "viz" / "cells.csv")
    g = Guard.for_study(Study.open("cohort_7", data_root=tmp_path))
    assert g.cell_ids == {"aaab-1"} and g.names == {"cohort_7", "kit_3", "kit_4", "Marchetti", "Okafor"}


@pytest.mark.parametrize("save, donors", [
    (lambda t, viz: t.to_csv(viz / "cells.csv", index=False), ["004512", "48213", None]),
    (lambda t, viz: t.to_parquet(viz / "cells.parquet"), [48213, 60111, None]),
    (lambda t, viz: t.set_index("donor").to_parquet(viz / "cells.parquet"), ["004512", "48213", "60111"])])
def test_the_number_of_a_patient_is_known_however_a_table_keeps_it(tmp_path, save, donors):
    """It was read as a number: 004512 became 4512, and beside a gap 48213 became 48213.0. A sentence could then name the patient."""
    import pandas as pd
    viz = tmp_path / "studies" / "cohort_7" / "viz"
    viz.mkdir(parents=True)
    (viz.parent / "manifest.json").write_text('{"dataset_id": "cohort_7", "clusters": ["c1"]}')
    save(pd.DataFrame({"cell_id": ["a", "b", "c"], "donor": donors, "cluster": "c1"}), viz)
    g = Guard.for_study(Study.open("cohort_7", data_root=tmp_path))
    assert all(g.finds(f"Patient {d} drives this.") for d in donors if d) and not g.finds("Patient 77 drives this.")


def test_a_code_that_stands_for_a_donor_is_no_name(named):
    """D1 is what the approved tests call a donor. Were it kept back, no model could read who drives a result."""
    g = named(["kit_3", "kit_4"], ["D1", "D02"])
    assert g.names == {"kidney_cohort_7", "kit_3", "kit_4"}
    assert not g.finds("Leaving out sample D1 leaves 20% of the difference.")


def test_a_name_that_is_an_everyday_word_or_a_clusters_id_does_not_stop_all_talk(named):
    g = named(["normal", "tumour", "1", "A", "C1", "NO"])
    assert g.names == {"kidney_cohort_7", "NO"}
    for text in ("Could these be normal epithelial cells?", "What is abnormal about c1?", "Is there no tumour here?"):
        assert not g.finds(text), text
