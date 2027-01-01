"""J14: the PI reads the exported report, not the app."""
from __future__ import annotations

import re

import pytest

from tests.conftest import DEMO_ID
from tests.journeys.flow import call_it, defer, freeze, go, import_corpus, literature, upload, word
from tests.ui.screen import run

_BUILT: list = []             # one report a process: it takes long to make, and every test here only reads it


@pytest.fixture
def report(isolated, monkeypatch, tmp_path):
    """The demo with a corpus (CD4 in T cells: one paper agrees, one PMC paper dissents),
    c3 overridden to T_Cells, c4 put off unseen, c7 put off after looking, the rest accepted;
    the text of the Word file the download serves."""
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da

    if _BUILT:
        return _BUILT[0]
    monkeypatch.setenv("PANOSCOPE_USER", "Ana")
    study = Study.open(DEMO_ID)
    path = literature(isolated, monkeypatch, study, tmp_path, [
        ("pmid:101", "CD4", "T_Cells", "agree"),
        ("pmcid:PMC7654321", "CD4", "T_Cells", "dissent")])
    at = run(import_corpus(upload(), DEMO_ID, path).button(key="ob_corpus_skip").click())
    at = call_it(at, "c3", pick="T_Cells")
    at = defer(at, "c4")
    run(go(at, "markers", "c7").toggle(key="rv_reveal_c7").set_value(True))
    at = defer(at, "c7")
    s = da.session()
    for c in study.units:               # the rest accepted (the tap is J2's subject)
        if c not in ("c3", "c4", "c7"):
            s.reveal(c)
            s.decide(c, "accept", basis="Looked at the stain." if c == "c9" else "")
    _BUILT.append((study, word(freeze(at))))
    return _BUILT[0]


def _about(text: str, cluster: str) -> str:
    """One cluster's own part of the report: the call, then its case."""
    return re.split(rf"^c(?!{cluster[1:]}\b)\d+ · ", re.split(rf"^{cluster} · ", text, flags=re.M)[1], flags=re.M)[0]


@pytest.mark.req("UI-5.5-02", "ARCH-7.5-03", "CLAUDE-HR-03", "UI-5.2-01", "CLAUDE-MEM-01", "ARCH-13.8-01")
def test_the_report_carries_every_decision_and_only_real_citations(report):
    """Given the demo decided (c3 overridden to T_Cells against the literature, c4 and c7
    deferred, the rest accepted), When the PI reads the exported report,
    Then every cluster has its decision line and says who decided it, the override shows
    the biologist's call beside the proposal, its claim and what speaks against it, no
    '% conditional' figure appears, and every PMID is one the study's notes or corpus hold."""
    study, text = report
    decisions = text.split("Annotation decisions", 1)[1].split("Cross-cluster", 1)[0]
    for c in study.units:
        want = {"c3": "overridden · proposal", "c4": "deferred · Nobody has asked to see the supplied call",
                "c7": "deferred · proposal"}.get(c, "accepted · proposal")
        assert f"{c}: {want}" in decisions, c
        did = {"c3": "gave their own answer", "c4": "left it undecided", "c7": "left it undecided"}
        assert re.search(rf"^Ana {did.get(c, 'accepted the supplied call')} on ", _about(text, c), re.M), c
    c3 = next(ln for ln in decisions.splitlines() if ln.startswith("c3:"))
    assert "your call T Cells" in c3 and "override claim note:" in c3
    assert "PMC7654321" in c3 and "101" in c3, c3        # the tension, with real ids
    against = _about(text, "c3").split("Disagreement on the record", 1)[1].split("What was considered", 1)[0]
    assert "Ana's own call, T Cells, differs from the supplied call, Macrophages." in against
    assert re.search(r"A paper held disagrees with this call: .*PMC7654321", against)
    assert "% conditional" not in text.lower()
    known = set()
    for p in (study.dir / "interp").glob("*.json"):
        known |= set(re.findall(r"\d{6,9}", p.read_text()))
    cited = set(re.findall(r"PMID[:\s]*(\d+)", text))
    assert cited and cited <= known | {"101"}, cited - known


@pytest.mark.req("UI-5.2-03")
def test_the_report_says_what_would_settle_a_deferred_cluster(report):
    """The deferred cluster's own part says what it waits for (interface §5.2): the rival,
    and the genes this panel never measured."""
    _, text = report
    waits = next(ln for ln in _about(text, "c7").splitlines() if "It waits for:" in ln)
    assert "To settle Endothelial vs Dendritic" in waits and "CLEC4C, IRF7 are off-panel and were never measured" in waits


def test_the_report_never_names_a_call_nobody_asked_to_see(report):
    """c4 was put off unseen. Its part says that, and nothing in it names the call."""
    _, text = report
    c4 = _about(text, "c4")
    assert "Somebody to look at the supplied call. It was put off before anybody asked to see it." in c4 and "Myoepithelial" not in c4


def test_an_overridden_cluster_takes_the_lineage_of_the_new_call(report):
    """c3 was supplied as macrophages and is now T cells, so the overview files it with the study's own T cells, c5."""
    _, text = report
    lineage = dict(re.findall(r"^(c[35])\nT Cells.*\n(.*)\n", text, re.M))
    assert lineage == {"c3": "Lymphoid", "c5": "Lymphoid"}


def test_a_paper_known_by_its_pmc_id_is_not_cited_as_a_pmid(report):
    """'PMID:pmcid:PMC7654321' leads nowhere, so a reader cannot check it."""
    _, text = report
    assert "PMID:pmcid" not in text and "PMC7654321" in text
