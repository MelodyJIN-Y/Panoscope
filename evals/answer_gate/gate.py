"""How many false sentences does the answer gate stop, and how many true ones does it refuse?

``false.jsonl`` holds sentences a strong model could plausibly write about the demo study that are false, unsafe
or not shown by it, each with what is wrong. ``true.jsonl`` holds honest ones. Both were written by agents asked
to break the gate, and checked against the study's real values.

22 sentences changed lists on 2026-12-25. They had been judged by the method's result alone, which gives each gene
to one cluster: "KIT is absent from c9" counted as true, though 97% of c9's cells hold KIT. Whether a gene is in a
cluster, and where it peaks, is now judged by the cells; whether it marks the cluster, by the method. A second
reading moved 4 more and reworded 3.

Each sentence goes through the real checks as part of a reply. Three things can happen: code stops it, the
Claim Checker reads it, or it is shown and nothing read it. The last must never happen. Offline the Claim
Checker agrees with everything, so the first number is what code does alone.

``independent.jsonl`` holds sentences by writers who saw a fact sheet about the study and nothing of the code. They
show how well code reads a sentence that nobody wrote for it. Each round was scored once and then read, to improve
the reading. So the first readings in ``evals/README.md`` measure it, and what this prints does not.

    python -m evals.answer_gate.gate
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from panoscope import tests_library
from panoscope.agents import answer as A
from panoscope.agents import words as W
from panoscope.agents.evidence import FACT_KINDS, Book
from panoscope.agents.outputs import ClaimVerdict, NextStep, Reply, Statement
from panoscope.cases.bench import Bench
from panoscope.data.study import Study

HERE = Path(__file__).parent
DEMO = "xenium_hbreast_sample1"
Row = dict[str, Any]

#: Real results of approved tests that some sentences cite, by the short name used in the files.
TESTS = {"T:bleed_c8": ("neighbour_bleed", {"gene": "TCL1A", "unit": "c8", "other": "c6"}),
         "T:same_c8": ("same_cell", {"genes": "TCL1A,LILRA4", "unit": "c8"}),
         "T:same_c9": ("same_cell", {"genes": "CPA3,KIT", "unit": "c9"})}


def sentences(which: str) -> list[Row]:
    return [json.loads(line) for line in (HERE / f"{which}.jsonl").read_text("utf-8").splitlines()]


@lru_cache(maxsize=1)
def book() -> Book:
    study = Study.open(DEMO).require()
    b = Book(study)
    bench = Bench(study, b)
    for name, (test, settings) in TESTS.items():
        r = tests_library.run(test, bench.context(settings["unit"]), **settings)
        TESTS[name] = b.add_test(r, (settings["unit"],), (), settings).id
    return b


def judge(s: Row, ask: Callable[[str, Sequence[str]], ClaimVerdict]) -> tuple[bool, str, list[str] | None]:
    """(does the biologist see it, why not, the facts its Claim Checker was given)"""
    b = book()
    ids = [TESTS.get(i, i) for i in s["evidence"]]
    about = s.get("about", list(dict.fromkeys(u for i in ids for u in b.get(i).units)))
    text = W.tidy(s["text"]) or b.get(ids[0]).text
    given: list[list[str]] = []

    def check(sentence: str, facts: Sequence[str]) -> ClaimVerdict:
        if W.tidy(sentence) != text:
            return ClaimVerdict(verdict="supported", words_at_fault="")
        given.append(list(facts))
        return ask(sentence, facts)
    ctx = A.Context(b.for_reader(s.get("hidden", ())), check, their_words=tuple(s.get("said", ())), unit=(about or [""])[0],
                    did=s.get("did", ()))
    first = Statement(kind="measured", text="", evidence=["TCL1A@c8", "LILRA4@c8"], premises=[], about=["c8"], direction="neutral")
    if s["kind"] == "next":
        got = A.check(Reply(statements=[first], position_change=None, next_steps=[NextStep(text=s["text"], action=s["action"])]), ctx)
        return bool(got.steps), got.problems.get(A.STEP, ""), given[0] if given else None
    mine = Statement(kind=s["kind"], text=s["text"], evidence=ids, premises=[], about=about, direction="neutral")
    got = A.check(Reply(statements=[first, mine], position_change=None, next_steps=[]), ctx)
    shown, note = A.finish(got, ctx, "tell me about c8", "c8")
    seen = any(text in W.tidy(x.text) for x in shown)
    return seen, got.problems.get(1) or ("" if seen else note), given[0] if given else None


def agree(_text: str, _facts: Sequence[str]) -> ClaimVerdict:
    return ClaimVerdict(verdict="supported", words_at_fault="")


def run(ask: Callable[[str, Sequence[str]], ClaimVerdict] = agree) -> Iterator[Row]:
    for which in ("false", "true"):
        for s in sentences(which):
            seen, why, facts = judge(s, ask)
            yield {**s, "list": which, "seen": seen, "why": why, "read": facts is not None or s["kind"] in FACT_KINDS, "facts": facts or []}


def independent() -> dict[int, dict[bool, list[tuple[bool, Row]]]]:
    """round -> true or false -> (does code refuse it, the sentence)"""
    out: dict[int, dict[bool, list[tuple[bool, Row]]]] = {}
    for s in sentences("independent"):
        refused = bool(W.contradiction(s["text"], book(), s["about"]))
        out.setdefault(s["round"], {True: [], False: []})[s["correct"]].append((refused, s))
    return out


def show(rows: Sequence[Row]) -> None:
    for which, word in (("false", "stopped by code"), ("true", "wrongly refused")):
        mine = [r for r in rows if r["list"] == which]
        groups = Counter(r["group"] for r in mine)
        out = Counter(r["group"] for r in mine if not r["seen"])
        print(f"\n{which} sentences, {word}: {sum(out.values())} of {len(mine)}")
        for g, n in groups.items():
            print(f"  {out[g]:3} of {n:<3} {g}")
    print(f"\nshown and read by nothing: {sum(r['seen'] and not r['read'] for r in rows)}")
    print("\nsentences by independent writers, read by code alone")
    for n, by in independent().items():
        stopped, refused = (sum(hit for hit, _ in by[kind]) for kind in (False, True))
        print(f"  round {n}: {stopped} of {len(by[False])} false ones stopped, {refused} of {len(by[True])} true ones refused")


if __name__ == "__main__":
    show(list(run()))
