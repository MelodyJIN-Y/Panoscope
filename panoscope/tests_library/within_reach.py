"""Are sender and receiver ever close enough?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panoscope.tests_library._spatial import (
    cannot, in_words, nearest, no_table, pct, positions, result, two_units,
)
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

DISTANCE_UM = 30.0        # about two cell widths: contact, or a ligand that does not travel
MAX_UM = 500.0            # beyond this "close" means nothing in a tissue section
MIN_CELLS = 20            # of each type; a share from fewer cells is unstable
RARE = 0.05               # under 5% of either type in reach is what stray cells give
OFTEN = 0.10              # one in ten is a real population of close pairs

CARD = Card(
    id="within_reach", version="1",
    question="Are the sending and receiving cells never close enough for this signal?",
    analyses=("cell-communication",), needs=("cells",),
    params={"source": "the sending cluster (required)", "target": "the receiving cluster (required)",
            "distance_um": "how far the signal may travel, in micrometres (default 30)"},
    cannot_answer="A type has fewer than 20 cells, or the share within reach is between the two limits.",
    can_mislead="The distance is an assumption: a secreted signal may travel further than the default. A section "
                "is flat, so partners above or below the slice are missed. Being close does not show signalling.",
    rates=Rates(planted=60, clean=60, caught=54, false_alarms=0, unable=6,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, source: Any, target: Any, distance_um: Any = DISTANCE_UM) -> TestResult:
    source, target = two_units(ctx, source, target)
    subject, r = f"{source} to {target}", float(distance_um)
    if not 0 < r <= MAX_UM:
        raise CannotRun(f"distance_um must be above 0 and at most {MAX_UM:g}")
    if ctx.cells is None:
        return no_table(CARD, subject, "cell positions")
    lab, xy = ctx.cells["cluster"].astype(str).to_numpy(), positions(ctx.cells)
    s, t = xy[lab == source], xy[lab == target]
    n: dict[str, float] = {"source_cells": len(s), "target_cells": len(t), "distance_um": r}
    settings = {"distance_um": r, "min_cells": MIN_CELLS, "rare": RARE, "often": OFTEN}
    if min(len(s), len(t)) < MIN_CELLS:
        few = [u for u, k in ((source, len(s)), (target, len(t))) if k < MIN_CELLS]
        return cannot(CARD, subject, f"There are only {len(s)} {source} and {len(t)} {target} cells.",
                      f"at least {MIN_CELLS} cells of {in_words(few)}", numbers=n, settings=settings)
    t_near = float(np.isfinite(nearest(t, s, r)).mean())
    s_near = float(np.isfinite(nearest(s, t, r)).mean())
    n |= {"targets_in_reach_pct": pct(t_near), "sources_in_reach_pct": pct(s_near)}
    text = (f"{n['targets_in_reach_pct']:g}% of {target} cells have a {source} cell within {r:g} um, and "
            f"{n['sources_in_reach_pct']:g}% of {source} cells have a {target} cell.")
    # Either side is enough: a rare sender can sit entirely among an abundant receiver.
    best = max(t_near, s_near)
    if best < RARE:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} They are hardly ever close enough.", n, settings)
    if best >= OFTEN:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} Distance does not rule it out.", n, settings)
    return cannot(CARD, subject, f"{text} Only a few pairs are close.", "how far this signal travels",
                  numbers=n, settings=settings)
