"""The same labelled sentences, read by a real Claim Checker. Costs money: your own key, and a limit you give.

    python -m evals.answer_gate.live --limit-usd 1 [--model claude-haiku-5-5] [--effort low] [--every 1]

What matters is both numbers together: a checker that refuses everything stops every false sentence, and leaves no answer.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from evals.answer_gate import gate
from panoscope.agents import words as W
from panoscope.agents.build import claim_checker
from panoscope.agents.evidence import FACT_KINDS
from panoscope.agents.models import Ledger, Models, config

OUT = gate.HERE / "live.jsonl"


def as_inference(s: dict) -> dict:
    """An independent writer's sentence, cited as an agent would: each gene it names, in each cluster it is about."""
    b = gate.book()
    ids = [f"{g}@{u}" for g in W.genes_in(s["text"], b).values() for u in s["about"]][:8] or [f"markers@{u}" for u in s["about"]]
    return {"kind": "inference", "group": f"round {s['round']}", "text": s["text"], "evidence": ids, "about": s["about"], "wrong": "" if s["correct"] else s["why"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-usd", type=float, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="")
    ap.add_argument("--every", type=int, default=1, help="read each n-th sentence only")
    ap.add_argument("--held-out", type=int, default=0, metavar="ROUND", help="read a round of the independent writers' sentences instead; 4 was never tuned on")
    ap.add_argument("--note", default="", help="what is being tried, kept with the result")
    a = ap.parse_args()
    role = config()["roles"]["claim_checker"]
    role["model"], role["effort"] = a.model or role["model"], a.effort or role["effort"]
    os.environ.pop("PANOSCOPE_MODEL_CLAIM_CHECKER", None)
    ledger = Ledger(None, a.limit_usd)
    ask, failed, took = claim_checker(Models(), None, ledger), [], []
    gate.book()                                              # the tests it cites run once, before the threads start

    def timed(text, facts):
        t = time.time()
        try:
            return ask(text, facts)
        except Exception as e:
            failed.append(str(e)[:120])
            raise
        finally:
            took.append(time.time() - t)

    todo = [(w, s) for w in ("false", "true") for s in gate.sentences(w)[::a.every] if s["kind"] not in FACT_KINDS] if not a.held_out else [
        ("true" if s["correct"] else "false", as_inference(s)) for s in gate.sentences("independent") if s["round"] == a.held_out][::a.every]
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda x: (*x, *gate.judge(x[1], timed)), todo))
    table: dict[str, Counter] = {"false": Counter(), "true": Counter()}
    rows = []
    for which, s, seen, why, facts in got:
        by = "shown" if seen else "the Claim Checker" if facts is not None else "code"
        verdict = why.split(" by its evidence")[0].removeprefix("next step: ") if by == "the Claim Checker" else ""
        table[which][f"{by} {verdict}".strip()] += 1
        rows.append({"list": which, "kind": s["kind"], "group": s["group"], "text": s["text"], "seen": seen, "why": why, "wrong": s.get("wrong", "")})
    head = {"model": role["model"], "effort": role["effort"], "every": a.every, "held_out": a.held_out, "note": a.note, "usd": round(ledger.spent, 4), "failed": len(failed),
            "median_seconds": round(sorted(took)[len(took) // 2], 1) if took else None, "false": dict(table["false"]), "true": dict(table["true"])}
    with OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(head | {"rows": rows}, ensure_ascii=False) + "\n")
    print(json.dumps(head, indent=1))
    if failed:
        print("no verdict, for example:", failed[0])


if __name__ == "__main__":
    main()
