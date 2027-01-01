"""J4: never measured vs given to no cluster vs tested absent, on the demo's c1 (S4).

The expected counts come from the raw inputs (the panel file and the method's own
table), never from the CLI or the app, which share the code under test."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from tests.conftest import DEMO_ID
from tests.ui.screen import evidence_rows, open_app, run


@pytest.mark.req("CLAUDE-MS-01", "CLAUDE-MS-02", "CLAUDE-MS-03", "ARCH-9.5-04",
                 "ARCH-13.4-01", "ARCH-18-04")
def test_a_reviewer_sees_why_a_gene_is_missing_and_no_unmeasured_gene_carries_a_number(
        isolated, capsys):
    """Given the demo's c1 and its raw inputs (280-gene panel; jazzPanda names each
    detected gene's top cluster and marks 49 genes NoSig),
    When the reviewer opens the Markers table, asks for the supplied call and runs `panoscope explain c1`,
    Then observed = c1's genes, tested-absent = the detected genes not in c1 (absence
    IS evidence), measured and given to no cluster = every NoSig gene, never measured = the canonical
    markers off the panel, each named with its frame; no non-observed item carries a number; and no
    row of the last two kinds shows a value on the screen."""
    from panoscope import cli
    from panoscope.data.study import Study
    from panoscope.pipeline import records
    from panoscope.types.measured import MeasuredState

    inputs = isolated.root / DEMO_ID / "inputs"
    panel = set(pd.read_parquet(inputs / "panel.parquet")["gene"])
    table = pd.read_csv(inputs / "markers_top.csv")
    observed = set(table.loc[table["top_cluster"] == "c1", "gene"])
    nosig = set(table.loc[table["top_cluster"] == "NoSig", "gene"])
    detected = panel - nosig
    assert (len(panel), len(observed), len(detected - observed), len(nosig)) == (280, 84, 147, 49)

    rows = evidence_rows(run(open_app("markers", cluster="c1").toggle(key="rv_reveal_c1").set_value(True)))
    assert cli.main(["explain", "c1", "--study", DEMO_ID]) == 0         # the call was asked for on the page
    out = capsys.readouterr().out
    evidence = out.split("evidence (measured", 1)[1].split("tested, not reported", 1)[0]
    assert set(re.findall(r"^  [ *] (\S+)\s+glm_coef=", evidence, re.M)) == observed
    assert f"tested, not reported here ({len(detected - observed)}) — absence IS evidence" in out
    given, never = (dict(re.findall(r"^  - (\S+): outside (\w+):", part, re.M))
                    for part in out.split("measured, given to no cluster (", 1)[1].split("\nnever measured (", 1))
    assert set(given) == nosig and set(given.values()) == {"detect"}
    off_panel = set(never)
    assert off_panel and not off_panel & panel and set(never.values()) == {"panel"}             # e.g. KRT18
    assert f"measured, given to no cluster ({len(nosig)}) — absence is NOT evidence" in out
    assert f"\nnever measured ({len(never)}) — absence is NOT evidence" in out
    assert "never_measured is also the code of a gene given to no cluster" in out               # said over the record's own codes

    built = records.build(Study.open(DEMO_ID), "c1")
    for item in built.evidence.items:
        assert (item.statistic is None) == (item.measured.state is not MeasuredState.OBSERVED)

    shown = {k.rsplit(":", 1)[1]: r for k, r in rows.items() if k.startswith("gene|")}
    for g in sorted(nosig | off_panel):
        assert g in shown, g                                    # a row, never a blank
        assert not re.search(r"\d", " ".join(shown[g]["cells"][1:3])), shown[g]["cells"]
