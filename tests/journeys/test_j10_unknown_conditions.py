"""J10: the biologist does not know the fixation or the disease state (S10)."""
from __future__ import annotations

import re

import pytest

from tests.conftest import DEMO_ID
from tests.journeys.flow import freeze, word
from tests.ui.screen import open_app


@pytest.mark.req("ARCH-6.2-03", "ARCH-6.3-02", "ARCH-8.1-03")
def test_undeclared_fixation_and_disease_never_block_and_the_brief_says_not_declared(
        isolated, monkeypatch):
    """Given the demo, whose manifest declares neither fixation nor disease state,
    When the biologist reads the intake and exports the brief for their own LLM,
    Then nothing blocks, each skipped field propagates as '<field> unknown', and the
    brief says the disease state was not declared and the window is W0*."""
    from panoscope import platforms
    from panoscope.corpus import brief
    from panoscope.corpus import exchange as X
    from panoscope.data.study import Study
    from panoscope.agent.intake import derive

    def offline(url, *a, **k):              # what a blocked lookup raises, without retries
        raise X.SourceUnavailable(f"{url}: offline")

    monkeypatch.setattr(X.vocab, "_get", offline)
    study = Study.open(DEMO_ID)
    draft = derive(platforms.for_study(study), study)
    assert not draft.missing
    text = draft.checklist().render()
    for f in ("fixation", "disease_state"):
        assert f'propagates as "{f} unknown"' in text
    out = brief.write(study)
    md = (out / "BRIEF.md").read_text()
    assert "Disease state: not declared (window W0*)" in md


@pytest.mark.req("ARCH-6.2-03", "ARCH-6.2-01")
def test_the_exported_report_names_every_unknown_condition(isolated):
    """When the biologist decides every cluster and exports, Then the report lists each
    condition with how it is known, so 'unknown' cannot be read as 'FFPE, untreated'."""
    from panoscope.data.study import Study
    from panoscope.pipeline import decisions as D

    for c in Study.open(DEMO_ID).units:
        D.defer(c, by="tester", at="2026-11-09T00:00:00")
    measured = word(freeze(open_app("summary"))).split("What was measured", 1)[1].split("Samples:", 1)[0]
    said = dict(ln.split(": ", 1) for ln in measured.strip().splitlines())
    assert said["Fixation"] == said["Disease state"] == "unknown", said
    known = {name: v for name, v in said.items() if v != "unknown"}
    assert {"Tissue", "Platform"} <= set(known)
    for name, v in known.items():
        assert re.search(r" \((read from|stated by|proposed, then confirmed by) .*\)$", v), (name, v)
