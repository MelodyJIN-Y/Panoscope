"""Measure every approved test on planted and clean cases.

    python -m evals.test_library.run            # the reported cases; writes results.json and the cards
    python -m evals.test_library.run --dev      # the cases thresholds were tuned on; writes nothing
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # the cases run side by side already
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

from evals.test_library.cases import GENERATORS
from evals.test_library.real import write_table
from panoscope import tests_library

DEV_SEED, SEED = 101, 2027
PER_LEVEL = 20            # planted and clean each, at three levels of difficulty
RESULTS = Path(__file__).with_name("results.json")
SOURCE = f"evals/test_library, seed {SEED}"
KEYS = ("planted", "clean", "caught", "false_alarms", "unable")


def answers(part: tuple[str, int, int, bool, int]) -> Counter:
    name, seed, level, planted, cases = part
    got: Counter = Counter()
    for i in range(cases):
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), level, planted, i])
        ctx, params = GENERATORS[name](rng, planted, level)
        got[tests_library.run(name, ctx, **params).outcome.value] += 1
    return got


def measure(names: list[str], seed: int, per_level: int = PER_LEVEL, jobs: int = 4) -> dict[str, dict]:
    parts = [(n, seed, level, planted, per_level) for n in names for level in range(3) for planted in (True, False)]
    with ProcessPoolExecutor(jobs) as pool:
        got = dict(zip(parts, pool.map(answers, parts)))
    out: dict[str, dict] = {}
    for n in names:
        by = {(level, planted): got[n, seed, level, planted, per_level] for level in range(3) for planted in (True, False)}
        levels = [{"caught": by[k, True]["supports"], "false_alarms": by[k, False]["supports"],
                   "unable": by[k, True]["cannot_tell"] + by[k, False]["cannot_tell"]} for k in range(3)]
        unable = {p: sum(by[k, p]["cannot_tell"] for k in range(3)) for p in (True, False)}
        out[n] = {"planted": 3 * per_level, "clean": 3 * per_level,
                  **{k: sum(lv[k] for lv in levels) for k in ("caught", "false_alarms", "unable")},
                  "unable_planted": unable[True], "unable_clean": unable[False],
                  "by_level": dict(zip(("easy", "middling", "hard"), levels))}
    return out


def write_card(name: str, r: dict) -> None:
    """Put the measured rates on the card, so nobody types them."""
    path = Path(tests_library.get(name).__file__)
    line = (f"    rates=Rates({', '.join(f'{k}={r[k]}' for k in KEYS)},\n"
            f'                source="{SOURCE}"),\n')
    text, n = re.subn(r"    rates=(None|Rates\([^)]*\)),\n", lambda _: line, path.read_text(encoding="utf-8"))
    if n != 1:
        raise RuntimeError(f"{name}: expected one rates line, found {n}")
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(GENERATORS))
    a = ap.parse_args()
    seed = DEV_SEED if a.dev else SEED
    res = measure(a.only, seed)
    print(f"{'test':22}{'planted':>8}{'clean':>7}{'caught':>8}{'false':>7}{'unable':>8}   caught/false/unable by level")
    for n, r in res.items():
        by = "  ".join("/".join(str(v) for v in lv.values()) for lv in r["by_level"].values())
        print(f"{n:22}{r['planted']:8}{r['clean']:7}{r['caught']:8}{r['false_alarms']:7}{r['unable']:8}   {by}")
    if not a.dev and a.only == list(GENERATORS):
        RESULTS.write_text(json.dumps({"seed": seed, "per_level": PER_LEVEL, "tests": res}, indent=1) + "\n",
                           encoding="utf-8")
        for n, r in res.items():
            write_card(n, r)
        write_table(RESULTS.with_name("README.md"), "planted", "\n".join([
            "| Test | Caught | False alarms | Wrongly cleared | Cannot tell (planted / clean) |", "|---|---|---|---|---|",
            *(f"| `{n}` | {r['caught']} of {r['planted']} | {r['false_alarms']} of {r['clean']} | "
              f"{r['planted'] - r['caught'] - r['unable_planted']} of {r['planted']} | {r['unable_planted']} / "
              f"{r['unable_clean']} |" for n, r in res.items())]))


if __name__ == "__main__":
    main()
