"""The Pathways screen (CHARACTERISATION): a census with denominators, never a band
(plan Stage 5: 5.29). Counts are checked against enrichment.csv's own census columns
and against the per-item rows the page draws."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import replace

import pytest

from panoscope.types.measured import MeasuredState
from tests.conftest import DEMO_ID
from tests.ui.screen import evidence_rows, open_app, plain, raw_markdown, screen_text

_CENSUS = re.compile(r"(\d+) enriched · (\d+) suggestive · (\d+) not enriched · "
                     r"(\d+) untestable of (\d+) sets")


def _called(cluster: str):
    """Pathways open once the cluster has the biologist's call (Given: accepted)."""
    from panoscope.pipeline import decisions as D
    from panoscope.ui import data_access as da

    D.accept(cluster, da.verdict_for(cluster).cell_type, by="tester", at="2026-11-09T00:00:00")
    return open_app("pathways", cluster=cluster)


@pytest.mark.req("CLAUDE-TK-04", "UI-2.6-01", "IMPL-10-01", "SKE-S1-02")
@pytest.mark.parametrize("cluster", ["c1", "c2"])
def test_the_census_matches_the_rows_and_the_input_with_its_denominator(app_tree, cluster):
    with (app_tree / DEMO_ID / "interp" / "enrichment.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["cluster"] == cluster)
    want = (int(row["cluster_n_supported"]), int(row["cluster_n_suggestive"]),
            int(row["cluster_n_untestable"]))
    at = _called(cluster)
    m = _CENSUS.search(screen_text(at))
    assert m, screen_text(at)[:800]
    enriched, suggestive, not_enriched, untestable, total = map(int, m.groups())
    assert (enriched, suggestive, untestable) == want
    assert enriched + suggestive + not_enriched + untestable == total

    rows = evidence_rows(at)
    states = [next(s for s in ("observed", "underpowered", "tested_absent", "never_measured")
                   if f"s-{s}" in r["html"]) for r in rows.values()]
    assert states.count("observed") == enriched + suggestive, states
    assert states.count("underpowered") == untestable, states
    assert states.count("tested_absent") == not_enriched, states
    assert len(rows) - states.count("never_measured") == total


@pytest.mark.req("CLAUDE-TK-04", "UI-2.1-02")
@pytest.mark.parametrize("cluster", ["c1", "c2"])
def test_no_band_word_appears_anywhere_on_the_pathways_page(app_tree, cluster):
    """The band vocabulary is the verdicts.csv confidence column: none of it, and no
    'confidence' chip, may appear on a characterisation page."""
    with (app_tree / DEMO_ID / "interp" / "verdicts.csv").open() as f:
        bands = {r["confidence"] for r in csv.DictReader(f)}
    assert {"Very High", "High", "Medium"} <= bands
    text = screen_text(_called(cluster))
    found = [b for b in bands if re.search(rf"(?<![\w-]){re.escape(b)}(?![\w-])", text)]
    assert found == [], found
    assert not re.search(r"\bconfidence\b", text, re.IGNORECASE), text


@pytest.mark.req("ARCH-13.4-01")
def test_a_set_with_too_little_signal_has_its_own_glyph_and_word(app_tree):
    row = evidence_rows(_called("c1"))["gene_set|set=gene_set:HALLMARK_FATTY_ACID_METABOLISM"]
    assert "s-underpowered" in row["html"] and "\u25cc too little signal" in row["text"] and "never measured" not in row["text"]


@pytest.mark.req("SKE-S1-02", "ARCH-13.4-01")
def test_a_set_that_too_few_genes_drive_is_not_blamed_on_the_panel(app_tree):
    """Three genes of angiogenesis were given to a cluster. In c5 and c6 all three drive it and it is enriched; in c2 only two do.
    It stood under "Too little of the set on panel" there, as if the panel could not see angiogenesis."""
    _called("c5"), _called("c6")
    at = _called("c2")
    page, row = plain(raw_markdown(at)), evidence_rows(at)["gene_set|set=gene_set:HALLMARK_ANGIOGENESIS"]
    assert "s-underpowered" in row["html"] and "5/36 LPL LUM S100A4 STC1" in row["text"]
    assert "TOO FEW GENES TO JUDGE - 3" in page and "TOO LITTLE" not in page and "too few of its genes measured" not in page
    assert "Angiogenesis cannot be judged in c2: 5 of its 36 genes were analysed, and only 4 of them point to it" in page


def test_a_row_shows_the_genes_that_made_its_score(app_tree):
    """The method scored 6 of the 100 genes and selected ALDH1A3. The table, its hover and the box above it all say so."""
    at = _called("c1")
    row = evidence_rows(at)["gene_set|set=gene_set:HALLMARK_ANDROGEN_RESPONSE"]
    assert "6/100" in row["text"] and "ALDH1A3" in row["text"] and "on 6/100 panel genes" in screen_text(at)
    few = evidence_rows(_called("c2"))["gene_set|set=gene_set:HALLMARK_ANGIOGENESIS"]
    assert "5/36" in few["text"] and "5 of 36 set genes analysed, 4 of them driving, and jazzPanda gave LPL and STC1 to no cluster" in few["html"]


@pytest.mark.req("MEM-5-02")
def test_the_strip_of_sets_that_could_not_be_judged_holds_no_set_that_was(app_tree):
    """It named every set without a number. One that was tested and is not enriched has none either, and there the absence says
    something. The demo has no such set."""
    from panoscope.agent import config as cfg
    from panoscope.ui import data_access as da
    from panoscope.ui.enrichment_table import plane

    with cfg.use_study(DEMO_ID):
        ce = da.enrichment_for("c1")
        sets = {p.gene_set: p for p in ce.all_tested}
        judged = replace(sets.pop("HALLMARK_G2M_CHECKPOINT"), tier="untestable", q_value=0.6)       # six usable genes, all six drive it
        assert judged.measured_state is MeasuredState.TESTED_ABSENT
        [strip] = plane(replace(ce, enriched=(), suggestive=(), all_tested=(judged, *sets.values())))[0].layout.annotations
    assert "Fatty acid metabolism (2 of 158 genes)" in strip.text and "G2M" not in strip.text


def test_a_note_stands_beside_the_pathway_and_the_gene_that_it_names(app_tree):
    """Said in the conversation, confirmed on the card. It holds for c2 only."""
    from panoscope.agent import config as cfg
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da

    with cfg.use_study(Study.open(DEMO_ID)):
        s = da.session()
        s.log.add(who="card", id="m1", unit="c2", card="memory", claim="OXPHOS in c2, and LUM with it, comes from the edge of the block",
                  basis="own_validation", cluster="c2", conflicts=[])
        s.confirm("m1")
        noted = {c: {k: list(v) for k, v in da.anchored_notes(c).items()} for c in ("c2", "c3")}
    assert noted == {"c2": {"gene": ["LUM"], "gene_set": ["HALLMARK_OXIDATIVE_PHOSPHORYLATION"]}, "c3": {"gene": [], "gene_set": []}}
    beside = "comes from the edge of the block"
    rows = {c: next(r["html"] for r in evidence_rows(_called(c)).values() if "xidative phosphorylation" in r["html"]) for c in ("c2", "c3")}
    assert beside in rows["c2"] and beside not in rows["c3"]
    assert beside in screen_text(open_app("markers", cluster="c2"))


@pytest.mark.req("ARCH-4.1-01")
def test_pathways_shows_what_another_gene_set_method_says(app_tree, tmp_path):
    from panoscope import results
    from panoscope.data.study import Study
    from tests.analyses.planted import planted, written
    from tests.ui.test_results_page import SIX

    rows = [{"gene_set": "HALLMARK_ANDROGEN_RESPONSE", "cluster": "c1", "Direction": "Up", "PValue": 1e-5, "FDR": 1e-4}]
    folder = written(tmp_path / "result", planted("genesets_camera", rows, genes=["EPCAM", "ERBB2"], groups=SIX), DEMO_ID)
    results.sign(folder, by="A", at="2026-12-24", answers=dict.fromkeys(results.CHECKLIST, True))
    results.import_into(Study(id=DEMO_ID, data_root=app_tree.parent), folder)
    text = screen_text(_called("c1"))
    assert "limma camera: up" in text and "it is not extra proof" in text


def test_a_program_is_named_in_full(app_tree):
    """"Inflammatory Response" does not fit in the width of a number: the name gets more, and as many lines as it takes."""
    page = raw_markdown(_called("c1"))
    assert "grid-template-columns:minmax(0,3fr) minmax(0,2fr)" in page and "button * { white-space: normal" in page


@pytest.mark.req("ARCH-13.4-01")
def test_a_cluster_without_a_result_is_not_a_cluster_without_programs(app_tree):
    """The gene-set result has no row for c2. The page said "every scored set cleared the reporting bar", and the Word file that no
    program of c2 is enriched. Nobody had looked."""
    from panoscope.agents.evidence import Book
    from panoscope.data.study import Study, clear_cache
    from panoscope.ui import report as R

    f = app_tree / DEMO_ID / "interp" / "enrichment" / "c2.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | {"enriched": [], "suggestive": [], "all_tested": [], "top_theme": None, "source_trace": []}))
    clear_cache()
    nothing = "he gene-set result lists no set for this cluster, so nothing is known of its programs"
    page = screen_text(_called("c2"))
    assert f"T{nothing}." in page and "of 0 sets scored" in page and "every scored set" not in page and "Find a gene set" not in page
    said = {s.cluster: R.default_cluster_summary(s) for s in R.build_report_from_sources().sections}
    assert f"Programs — t{nothing}." in said["c2"] and "clears the enrichment gate" not in said["c2"] and nothing not in said["c1"]
    assert Book(Study.open(DEMO_ID)).sets("c2").text == "Fixed rules say the gene sets of c2 need re-checking: the result lists none for it."
