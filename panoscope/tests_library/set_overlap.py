"""Do two enriched sets rest on the same genes?"""

from __future__ import annotations

from typing import Any

from panoscope.tests_library._spatial import cannot, in_words, no_table, pct, result, split, unit_of
from panoscope.tests_library.base import CannotRun, Card, Outcome, Rates, TestContext, TestResult

MIN_GENES = 3             # sharing one of two genes is not a pattern
SHARED = 0.50             # half or more of this set's driving genes also drive the other
SEPARATE = 0.30           # under this, most of the evidence is its own

CARD = Card(
    id="set_overlap", version="2",
    question="Does another enriched set rest on the same driving genes as this one?",
    analyses=("gene-set-analysis",), needs=("gene set scores with driving genes",),
    params={"gene_set": "the set in doubt (required)", "unit": "the cluster (required)",
            "other": "one other set; by default, every other set scored above zero in the cluster"},
    cannot_answer="The method did not report the driving genes, or fewer than three drive this set, or the "
                  "shared part is between the two limits.",
    can_mislead="Small panels force sets to share genes, so overlap can be a limit of the panel. Sharing genes "
                "does not say which of the two programs is the real one.",
    rates=Rates(planted=60, clean=60, caught=60, false_alarms=0, unable=0,
                source="evals/test_library, seed 2027"),
)


def run(ctx: TestContext, gene_set: Any, unit: Any, other: Any = None) -> TestResult:
    unit, subject = unit_of(ctx, unit), f"{gene_set} in {unit}"
    if other is not None and other == gene_set:
        raise CannotRun("a set cannot be compared with itself")
    s = ctx.set_scores
    known = set(ctx.gene_sets) | (set(s["gene_set"]) if s is not None else set())
    for g in filter(None, (gene_set, other)):
        if known and g not in known:
            raise CannotRun(f"unknown gene set {g!r}")
    if s is None:
        return no_table(CARD, subject, "gene set scores")
    here = s[s["unit"] == unit]
    edges = {r.gene_set: set(split(r.leading_edge)) for r in here.itertuples()
             if isinstance(r.leading_edge, (tuple, list, str)) and (r.score > 0 or r.gene_set in (gene_set, other))}
    mine = edges.pop(gene_set, set())
    rivals = {k: v for k, v in edges.items() if v and (other is None or k == other)}
    n: dict[str, float] = {"driving_genes": len(mine), "sets_compared": len(rivals)}
    settings = {"min_genes": MIN_GENES, "shared_at": SHARED, "separate_below": SEPARATE}
    if len(mine) < MIN_GENES:
        return cannot(CARD, subject, f"{gene_set} has {len(mine)} reported driving genes in {unit}, too few to compare.",
                      f"at least {MIN_GENES} driving genes for {gene_set}", numbers=n, settings=settings)
    if not rivals:
        return cannot(CARD, subject, f"There is no {'result for ' + str(other) if other else 'other enriched set'} in "
                      f"{unit} to compare with.", "driving genes for another set in this cluster",
                      numbers=n, settings=settings)
    worst = max(sorted(rivals), key=lambda k: len(mine & rivals[k]))
    both = mine & rivals[worst]
    part = len(both) / len(mine)
    n |= {"shared_genes": len(both), "shared_pct": pct(part),
          "jaccard": round(len(both) / len(mine | rivals[worst]), 2)}
    text = (f"{len(both)} of the {len(mine)} genes driving {gene_set} in {unit} also drive {worst}"
            f"{' (' + in_words(sorted(both)) + ')' if both else ''}.")
    if part >= SHARED:
        return result(CARD, subject, Outcome.SUPPORTS, f"{text} The two results are largely the same evidence.",
                      n, settings)
    if part < SEPARATE:
        return result(CARD, subject, Outcome.ARGUES_AGAINST, f"{text} Most of its evidence is its own.", n, settings)
    return cannot(CARD, subject, f"{text} That is a partial overlap.", "a gene that only one of the two sets holds",
                  numbers=n, settings=settings)
