"""J13: Pathways after the biologist's call -- the second workflow end to end."""
from __future__ import annotations

import csv
import re

import pytest

from panoscope.agents.evidence import pretty_set
from tests.conftest import DEMO_ID
from tests.journeys.flow import accept, ask, go
from tests.ui.screen import evidence_rows, open_app, raw_markdown, run, screen_text


def _enrichment(root, cluster: str) -> list[dict]:
    with (root / DEMO_ID / "interp" / "enrichment.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["cluster"] == cluster]


@pytest.mark.req("PLAN-P4.4-01", "UI-2.6-01", "CLAUDE-TK-02", "CLAUDE-TK-04", "SKE-S2-01",
                 "SKE-S1-02")
def test_pathways_open_after_a_call_with_counts_and_never_touch_the_call(isolated):
    """Given the demo's c1 still OPEN, Pathways is locked and says to call c1 first;
    When the biologist accepts c1, Then Pathways opens on c1 with a census whose counts
    match the enrichment result, a panel-scoped (not genome-wide) caveat, an untestable
    row for every untestable set, and no band word; c1's label and band are unchanged;
    And a question asked there stays in the one conversation, marked as being about c1,
    when they go on to c2."""
    from panoscope.ui import data_access as da

    rows = _enrichment(isolated.root, "c1")
    n_untestable = int(rows[0]["cluster_n_untestable"])
    n_enriched = int(rows[0]["cluster_n_supported"])

    at = go(open_app("pathways", cluster="c1"), "pathways", "c1")
    assert "Call this cluster first" in screen_text(at)
    before = da.verdict_for("c1")

    at = go(accept(at, "c1"), "pathways", "c1")
    text = screen_text(at)
    assert re.search(rf"\b{n_enriched} enriched · \d+ suggestive · \d+ not enriched · "
                     rf"{n_untestable} untestable of \d+ sets", text), text[:800]
    assert "not genome-wide" in text
    under = [r for r in evidence_rows(at).values() if "s-underpowered" in r["html"]]
    assert len(under) == n_untestable
    assert not re.search(r"\b(Very High|High|Medium|Low)\b", text)
    da.verdict_for.clear()
    after = da.verdict_for("c1")
    assert (after.cell_type, after.confidence, after.verify) == (
        before.cell_type, before.confidence, before.verify)

    asked = "does the androgen program fit?"
    at = go(ask(at, asked), "markers", "c2")
    page = raw_markdown(at)
    assert "<b>on c2</b>" in page and page.index('<div class="conv-on">c1</div>') < page.index(asked)


@pytest.mark.req("SKE-S5-01")
def test_a_program_that_recurs_across_clusters_is_a_count_and_weighs_less(isolated):
    """When the supplied calls are on show, Then the Summary names each program that several
    clusters share, with how many and which they are (the study's own results), and says that
    it weighs less as evidence about any one of them, never more."""
    found: dict[str, list[str]] = {}
    with (isolated.root / DEMO_ID / "interp" / "enrichment.csv").open() as f:
        for r in csv.DictReader(f):
            if r["tier"] == "enriched":
                found.setdefault(pretty_set(r["gene_set"]), []).append(r["cluster"])
    at = run(open_app("summary").button(key="sum_show_all").click())
    [line] = [ln for ln in screen_text(at).splitlines() if "Programs shared across clusters" in ln]
    said = re.findall(r"([\w ]+?) \(in (\d+) clusters: ([^)]+)\)", line.split("Programs shared across clusters", 1)[1])
    assert len(said) > 1, line
    for program, n, clusters in said:
        assert sorted(found[program.strip()]) == clusters.split(", ") and int(n) == len(found[program.strip()]), program
    assert "weight it less as cluster-specific evidence" in line
