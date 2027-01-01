"""Small synthetic studies on disk, read through the real adapter."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from panoscope.agent import config as cfg
from panoscope.data.study import Study

AT = "2030-01-01T00:00:00+00:00"          # after any note a test makes now
GENES = ("POSTN", "PDGFRB", "KRT7", "CD3E", "MS4A1")
FULL = {"tissue": "human breast", "platform": "Xenium", "disease_state": "breast cancer",
        "fixation": "FFPE", "segmentation": "nucleus expansion", "method": "jazzPanda"}


@pytest.fixture
def study(tmp_path):
    """``study(id, genes=..., **manifest)`` writes one study; a value of None leaves it out."""
    root = tmp_path / "data"

    def make(sid: str, genes=GENES, labels=None, **over) -> Study:
        d = root / "studies" / sid
        (d / "inputs").mkdir(parents=True, exist_ok=True)
        manifest = {"dataset_id": sid, **FULL, **over}
        (d / "manifest.json").write_text(json.dumps({k: v for k, v in manifest.items() if v is not None}))
        pd.DataFrame({"gene": list(genes), "ensembl_id": "", "annotation": ""}).to_parquet(d / "inputs" / "panel.parquet")
        pd.DataFrame({"gene": list(genes), "top_cluster": [("c1", "c2", "c4", "c5", "c8")[i % 5] for i in range(len(genes))],
                      "glm_coef": 1.0, "pearson": 0.5}).to_csv(d / "inputs" / "markers_top.csv", index=False)
        if labels:
            (d / "inputs" / "cluster_key.json").write_text(json.dumps(labels))
        return Study.open(sid, data_root=root)

    # Whichever study is asked about is looked up beside the open one.
    token = cfg._CURRENT_STUDY.set(make("breast_a"))
    yield make
    cfg._CURRENT_STUDY.reset(token)


@pytest.fixture
def note():
    """Save a note through the real writer."""
    from panoscope.agent import memory

    def make(claim: str, study: str = "breast_a", scope: str = "lab", genes=("POSTN",), **kw):
        kw.setdefault("note_type", "marker_convention")
        return memory.create_note(claim=claim, scope=scope, basis="own_validation", dataset=study,
                                  subject_markers=genes, attributed_to="Ana", **kw)
    return make
