"""Does a lab note move to the next study only where it holds? Synthetic studies, no model.

    python evals/memory_transfer/harness.py          # prints, and writes results.json

Each pair writes two small studies to a temporary folder, saves the notes through the real
writer in the first, and asks ``recall`` in the second. The answers are in ``expected.json``. ``on_pages`` is what the
pages of the second study say beside each note, "" for one that they do not show.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
USABLE = {"applies", "applies_with_difference"}


def _study(root: Path, sid: str, spec: dict):
    import pandas as pd

    from panoscope.data.study import Study

    d = root / "studies" / sid
    (d / "inputs").mkdir(parents=True)
    genes = spec["genes"]
    (d / "manifest.json").write_text(json.dumps(
        {"dataset_id": sid, **{k: v for k, v in spec.items() if k != "genes" and v is not None}}))
    pd.DataFrame({"gene": genes}).to_parquet(d / "inputs" / "panel.parquet")
    pd.DataFrame({"gene": genes, "top_cluster": [f"c{i + 1}" for i in range(len(genes))],
                  "glm_coef": 1.0, "pearson": 0.5}).to_csv(d / "inputs" / "markers_top.csv", index=False)
    return Study.open(sid, data_root=root)


def run() -> dict:
    from panoscope.agent import config as cfg
    from panoscope.agent import memory
    from panoscope.knowledge.applies import Here
    from panoscope.knowledge.recall import recall

    key = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    rows = []
    for i, pair in enumerate(key["pairs"]):
        with tempfile.TemporaryDirectory() as tmp:
            root, base = Path(tmp) / "data", Path(tmp) / "context"
            a = _study(root, f"from_{i}", key["base"])
            b = _study(root, f"to_{i}", key["base"] | pair["to"])
            with cfg.use_study(a):
                ids = {name: memory.create_note(
                    claim=c["claim"], scope="lab", basis="own_validation", subject_markers=c["genes"],
                    note_type="marker_convention", dataset=a.id, base_dir=base).id
                    for name, c in key["claims"].items()}
            with cfg.use_study(b):
                got = {x.claim_id: x for x in recall(b, base_dir=base).items}
                shown = {n.id: Here(b, base).noted_elsewhere(n).replace(a.id, "the first study")
                         for n in memory.notes_in_study(b.id, base)}
        for name, want in pair["expect"].items():
            item = got[ids[name]]
            right = "rightly" if (item.verdict in USABLE) == (want in USABLE) else "wrongly"
            rows.append({"pair": pair["name"], "differs": pair["differs"], "claim": name, "expected": want,
                         "got": item.verdict.value, "reason": item.reason, "on_pages": shown.get(ids[name], ""),
                         "outcome": f"{right} {'applied' if item.verdict in USABLE else 'withheld'}"})
    n = Counter(r["outcome"] for r in rows)
    return {"data": "synthetic studies, not public datasets", "n": len(rows),
            "counts": {k: n[k] for k in ("rightly applied", "rightly withheld", "wrongly applied", "wrongly withheld")},
            "exact_verdict": sum(r["got"] == r["expected"] for r in rows), "rows": rows}


if __name__ == "__main__":
    os.environ["PANOSCOPE_CONTEXT_DIR"] = tempfile.mkdtemp()   # never the biologist's own notes
    res = run()
    (HERE / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    for r in res["rows"]:
        if r["got"] != r["expected"] or r["outcome"].startswith("wrongly"):
            print(f"  {r['pair']} / {r['claim']}: expected {r['expected']}, got {r['got']} ({r['reason']})")
