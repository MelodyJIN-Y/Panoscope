"""The reply a biologist gets to the questions of ``versions``, with no investigation first. Costs money, about US$0.10 each.

    python -m evals.cases.asked <out.jsonl> --limit-usd 2.5 [--only 0,4,8]

Nobody scores the replies by machine: read them beside ``truth``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evals.cases import versions as V
from panoscope.agents.models import Ledger, Models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit-usd", type=float, required=True)
    ap.add_argument("--only", default=",".join(map(str, range(len(V.QUESTIONS)))))
    a = ap.parse_args()
    ledger = Ledger(None, a.limit_usd)
    for q in (V.QUESTIONS[int(i)] for i in a.only.split(",")):
        with V.study_for(q) as study, V.room(study, "D", Models(), ledger) as s:
            s.reveal(q.unit)                                     # the plain model is told the label too
            label, began = V.plain(s.book.builds[q.unit].label.cell_type), time.time()
            r = s.say(f"{q.unit} was called {label}. What is it: that, another cell type, two cell types mixed, or can it not be settled "
                      "from what was measured? How sure can I be?", unit=q.unit)
            s.wait()
            with a.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(made=q.made, unit=q.unit, label=label, truth=V.truth(q), seconds=round(time.time() - began),
                                        shown=[x["text"] for x in r["shown"]], note=r.get("note"), ended=r.get("ended")), ensure_ascii=False) + "\n")
    print(f"Spent US${ledger.spent:.2f}")


if __name__ == "__main__":
    main()
