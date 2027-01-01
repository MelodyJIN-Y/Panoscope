"""What the app actually runs, as opposed to what a unit test can reach.

A function that exists and is unit-tested but has no caller in ``panoscope/`` is not a
built requirement: the biologist never sees it run. Each test here asserts the
production end of one requirement -- a page, a call site, a committed file, a line the
gate rejects -- and is a strict gap until that end exists. A gap wins over a pass in the
trace report, so the row reads "gap" however many unit tests it also has.

Call-site checks read the source rather than import-and-trace: the claim under test
is "nothing in the package calls this", and a grep is that claim, stated exactly.
"""
from __future__ import annotations

import inspect
import json
import re
import shutil

import pytest

from panoscope.analyses import ANALYSES
from tests.conftest import DATASETS_ROOT, DEMO_ID, MINI_ID, PROJECT_ROOT, own_viz

PKG = PROJECT_ROOT / "panoscope"
DEMO = DATASETS_ROOT / DEMO_ID


def _sites(pattern: str, *, skip: tuple[str, ...] = (), only: str = "") -> list[str]:
    """``path:line`` of every source line under ``panoscope/<only>`` matching
    ``pattern``, outside the ``skip`` files (the ones that define the thing)."""
    rx = re.compile(pattern)
    root = PKG / only
    out = []
    for p in ([root] if root.is_file() else sorted(root.rglob("*.py"))):
        rel = p.relative_to(PKG).as_posix()
        if rel in skip:
            continue
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if rx.search(line) and not line.lstrip().startswith("#"):
                out.append(f"{rel}:{n}")
    return out


def _commands() -> set[str]:
    from panoscope import cli

    sub = next(a for a in cli.build_parser()._actions if getattr(a, "choices", None))
    return set(sub.choices)


# --------------------------------------------------------------------------- #
# Results: the other explanations, and what the pages say
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-9.6-01")
@pytest.mark.parametrize("analysis", ANALYSES)
def test_every_analysis_has_an_approved_test_for_its_other_explanations(analysis) -> None:
    """ARCH §9.6: a rival test per task kind. An analysis names the usual other
    explanations of its result, and a case of that analysis may run the test each names."""
    from panoscope import tests_library

    named = {r.test for r in ANALYSES[analysis].rivals if r.test}
    assert named and named <= {card.id for card in tests_library.for_analysis(analysis)}


@pytest.mark.req("ARCH-9.6-01")
def test_a_doubt_that_no_test_can_settle_is_named_as_one(app_tree, tmp_path) -> None:
    """ARCH §9.6: an honest failure names what cannot be settled. No approved test tells
    condition and batch apart, and Contrasts does not call that "not tested"."""
    from tests.ui.screen import open_app, screen_text
    from tests.ui.test_results_page import add_edger

    add_edger(app_tree, tmp_path)
    said = " ".join(screen_text(open_app("contrasts", cluster="c8")).split())
    assert "no test condition and batch cannot be told apart Nothing here can settle it" in said


@pytest.mark.req("ARCH-17.1-02")
def test_the_report_of_an_accepted_call_names_the_rival_its_page_named(app_tree) -> None:
    """ARCH 17.1: the record states the rivals considered. The page of c3 says "rejected: T Cells", so its report does
    too, though nobody opened an investigation. Until somebody asks to see the call, it says nothing of it."""
    from panoscope.cases.report import case_report, markdown
    from panoscope.data.study import Study
    from tests.ui.screen import open_app, run, screen_text

    def said() -> str:
        return markdown(case_report(Study.open(DEMO_ID), "c3", "marker-analysis"))
    assert "was set against" not in said()
    at = run(open_app("markers", cluster="c3").toggle(key="rv_reveal_c3").set_value(True))
    assert "rejected: T Cells" in screen_text(at)
    line = "T Cells was set against the supplied call, Macrophages, when the study was built. Some of its reference markers are markers here too, so the signal is mixed."
    assert line in said()
    run(at.button(key="rv_accept_c3").click())
    assert line in said() and "CD4" in said()


@pytest.mark.req("ARCH-9.11-01")
def test_a_program_is_set_against_the_cell_type_call(app_tree) -> None:
    """ARCH §9.11: a program and a cell type answer different questions, so the program is
    coherent with the call, in tension with it, or not comparable, and never agrees with
    it. In c9, the mast cells, KIT drives one program, and CD4 and CD79A drive another."""
    from panoscope.agents.evidence import Book
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da
    from panoscope.pipeline import decisions
    from tests.ui.screen import open_app, screen_text

    decisions.accept("c9", "Mast_Cells", by="tester", at="2026-11-09T00:00:00")
    page = screen_text(open_app("pathways", cluster="c9"))
    assert "1 coherent · 1 in tension · 1 not comparable of 3 with a measurement" in page
    assert "Coherent with Mast Cells, through KIT. That is not a second proof of the call." in page
    assert "In tension with Mast Cells: the reference markers that drive it are those of other cell types: CD79A (B Cells); CD4 (T Cells)." in page
    assert not re.search(r"\bagree", page)

    # A call of the biologist's own that no list knows is compared with nothing.
    book = Book(Study.open(DEMO_ID))
    for p in da.enrichment_for("c9").all_tested:
        assert book.against_call("Fooblast", p) == ("not comparable", "There is no list of reference markers for Fooblast.")


@pytest.mark.req("ARCH-9.7.1-01")
def test_a_condition_result_names_the_known_genes_that_were_never_measured(app_tree, tmp_path) -> None:
    """ARCH §9.7 check 1: K of N tested, and which canonical genes were never measured.
    Contrasts gives the count, and for a change in dendritic cells it names those of their
    own reference markers that this analysis does not cover."""
    from panoscope.agents.evidence import Book
    from panoscope.data.study import Study
    from panoscope.pipeline import decisions
    from tests.ui.screen import open_app, screen_text
    from tests.ui.test_results_page import add_edger

    decisions.accept("c8", "Dendritic", by="tester", at="2026-11-09T00:00:00")
    add_edger(app_tree, tmp_path)
    book = Book(Study.open(DEMO_ID))
    unseen = [g for g in book.reference["Dendritic"] if g not in book.panel]
    page = screen_text(open_app("contrasts", cluster="c8"))
    assert f"that this analysis does not cover: {', '.join(unseen)} (Dendritic). Whether they changed cannot be told from this study." in page
    assert "COL1A1" not in page                                    # another type's, and nothing here is about that type


@pytest.mark.req("ARCH-9.7.4-01")
def test_a_figure_sets_fold_change_against_the_spatial_coefficient(app_tree, tmp_path) -> None:
    """ARCH §13.6: one cross-method plot. c8 has jazzPanda's coefficients, limma's fold changes and a change between
    conditions. Each point holds the two numbers as the methods gave them. A gene that jazzPanda puts elsewhere has no
    coefficient here, so it is named beside the plot instead."""
    from panoscope.data.study import Study
    from panoscope.pipeline import decisions, records
    from tests.analyses.planted import planted
    from tests.ui.screen import figure_values, open_app
    from tests.ui.test_results_page import SIX, add, edger

    decisions.accept("c8", "Dendritic", by="tester", at="2026-11-09T00:00:00")
    rows = [("TCL1A", 3.0), ("LILRA4", 2.0), ("SPIB", 1.0), ("PLD4", 0.5), ("ERBB2", 4.0)]
    genes = [g for g, _ in rows]
    add(app_tree, tmp_path / "limma", planted("markers_limma", [
        {"gene": g, "cluster": "c8", "logFC": x, "adj.P.Val": 1e-7} for g, x in rows], genes=genes, groups=SIX))
    add(app_tree, tmp_path / "edger", edger(*((g, x, 1e-7) for g, x in rows), genes=genes))
    coefficient = {i.subject.display(): i.statistic for i in records.build_all(Study.open(DEMO_ID))["c8"].evidence.items}
    for page, key in (("markers", "res_space_markers_limma_c8"), ("contrasts", "res_space_de_edger")):
        at = open_app(page, cluster="c8")
        traces = figure_values(at)[key]
        assert sorted((x, y) for t in traces for x, y in zip(t["x"], t["y"])) == sorted((coefficient[g], x) for g, x in rows[:4]), page
        [layout] = [json.loads(f.proto.spec)["layout"] for f in at.get("plotly_chart") if f.key == key]
        beside = layout["annotations"][0]["text"].replace("<br>", " ")
        assert "glm_coef" in layout["xaxis"]["title"]["text"] and "logFC" in layout["yaxis"]["title"]["text"]
        assert "no marker of c8 for jazzPanda</b> ERBB2" in beside, beside


# --------------------------------------------------------------------------- #
# Claims and literature
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-10.3-01", "ARCH-7.5-01", "ARCH-9.5-01")
def test_a_lab_note_that_cannot_hold_here_is_shown_with_its_reason(app_tree) -> None:
    """ARCH §10.3: evaluability over every claim class, and a blocked claim is shown
    with its reason. A lab note from another study, about two genes of which this panel
    holds one, stays on the Lab notes page as not used, and the page names the other."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory
    from tests.ui.screen import open_app, run, screen_text

    with cfg.use_study(MINI_ID):
        memory.create_note(claim="LILRA4 and CLEC4C mark plasmacytoid dendritic cells in our hands", scope="lab",
                           basis="own_validation", note_type="marker_meaning", subject_markers=("LILRA4", "CLEC4C"),
                           literature_search=lambda _q: ())
    at = open_app("summary", study=(str(app_tree.parent), DEMO_ID), sum_active_section="labnotes")
    page = screen_text(run(at.button(key="ln_show").click()))
    assert "does not apply here: CLEC4C was never measured in this study" in page.split("kept, but not used here")[1]


@pytest.mark.req("ARCH-10.4-02")
def test_retrieval_is_called_by_the_app(app_tree) -> None:
    """ARCH §10.4. Asking for papers about a cluster searches the study's own corpus: a
    match comes back with its id, a word that was looked for in vain says the literature
    is thin, and each search stays in the case with what it returned."""
    from panoscope.agents.outputs import LiteratureFindings
    from panoscope.cases.session import Session
    from panoscope.cases.store import Case
    from panoscope.corpus.store import Corpus, corpus_path, save
    from panoscope.data.study import Study
    from tests.agents.fakes import models, scripted, use
    from tests.test_corpus import REAL_RECORDS, _searched

    save(Corpus(records=REAL_RECORDS, queries=_searched("ZZZQQX9")), corpus_path(DEMO_ID))
    s = Session(Study.open(DEMO_ID), models(literature_reviewer=scripted(
        use(("search_corpus", {"genes": ["POSTN"]})), use(("search_corpus", {"genes": ["ZZZQQX9"]})),
        LiteratureFindings(gap="Only titles are held.", looked_for_both_sides=True))))
    s.start("literature", {"unit": "c2", "question": "Which cells express POSTN?"})
    s.wait()
    [ran] = Case.latest(DEMO_ID, "c2", "marker-analysis").of("run")
    found, nothing = [x for x in ran.data["steps"] if x["tool"] == "search_corpus"]
    assert found["inputs"] == {"genes": ["POSTN"]} and "[pmid:38631570]" in found["result"]
    assert "is thin" in nothing["result"] and "pmid:" not in nothing["result"]


@pytest.mark.req("CORP-A22")
def test_a_corpus_version_names_the_retrieval_that_was_used() -> None:
    """A version stamps the retrieval that runs. Nothing in the package implements
    BM25, so a stamp naming it records a method that did not run."""
    from panoscope.corpus.store import CorpusVersion

    stamp = inspect.signature(CorpusVersion).parameters["retrieval"].default
    assert "BM25" not in stamp


# --------------------------------------------------------------------------- #
# Intake
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-6.2-02", "ARCH-6.4-01")
def test_intake_proposes_and_the_biologist_confirms(tmp_path, monkeypatch) -> None:
    """ARCH §6.4: the files are read first, and a person confirms what was found. ``panoscope
    load`` asks with the answer it found in brackets, and without one only where no file says.
    ARCH §6.2: nothing is written until every answer is in, and then the samples, which the
    Data Converter found and a person confirmed, are marked ``inferred``."""
    import pandas as pd

    pytest.importorskip("anndata")
    from panoscope import cli
    from panoscope.data.study import Study
    from tests.agents.fakes import models
    from tests.convert.test_load import EXPR, META, converter, cosmx, cosmx_mapping

    root, table, asked = tmp_path / "root", tmp_path / "clusters.csv", []
    typed = {"one pixel": "0.12", "Hoang Mai:": "P1", "Okafor Ben:": "P2", "clustered together": "joint"}

    def answer(question: str) -> str:
        assert not root.exists(), f"something was written before this was answered: {question}"
        asked.append(question)
        return next((v for k, v in typed.items() if k in question), "")

    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(root))
    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr("panoscope.agents.models.Models",
                        lambda: models(data_converter=converter([EXPR, META], cosmx_mapping())))
    pd.DataFrame({"cell_id": [f"{f}_{c}" for f in (1, 2) for c in range(1, 101)], "cluster": [1, 2] * 100}
                 ).to_csv(table, index=False)
    assert cli.main(["load", str(cosmx(tmp_path / "raw")), "--platform", "CosMx", "--tissue", "human lung",
                     "--study", "lung", "--clusters", str(table)]) == 0

    assert [next(k for k in typed if k in q) for q in asked if "[" not in q] == list(typed)
    made = Study.open("lung", data_root=root).manifest
    assert made["inferred"] == ["samples"] and made["samples"] == ["Hoang Mai", "Okafor Ben"]
    assert made["stated"] == ["clustering_mode", "platform", "tissue"]


@pytest.mark.req("ARCH-6.2-01")
def test_a_condition_typed_as_unknown_is_stored_as_unknown(isolated, tmp_path) -> None:
    """ARCH §6.2: ``unknown`` is explicitly not known, and never a value. A box left blank
    on the upload page stays unknown, and so does one with the word typed into it. Stored as
    a stated fixation, it would let a lab note from another study be used here."""
    from panoscope import platforms
    from panoscope.data.study import Study
    from tests.journeys.flow import DEMO_INPUTS, declare, folder_with, paste, upload

    folder = folder_with(tmp_path, "section", {f: DEMO_INPUTS / f for f in ("panel.parquet", "markers_top.csv")})
    before = set(isolated.root.iterdir())
    declare(paste(upload(), folder), tissue="human breast cancer", fixation="unknown")
    [made] = set(isolated.root.iterdir()) - before
    study = Study.open(made.name)
    assert not platforms.for_study(study).reads(study)["fixation"].known


# --------------------------------------------------------------------------- #
# The grounding gate
# --------------------------------------------------------------------------- #
_UNGROUNDED = (
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION is enriched in c2 with test statistic "
    "99.99 and q 1.0e-30 on 190/200 panel genes.",
    "HALLMARK_MADE_UP_PROGRAM is enriched in c2 with z 12.3.",
    "ERBB2 shows logFC 7.7 and FDR 0.0001 between conditions.",
    "42 of 280 panel genes peak here, in 97% of cells.",
)


@pytest.mark.req("CLAUDE-CP-01")
def test_the_gate_rejects_an_invented_marker_statistic() -> None:
    from panoscope.agent.grounding_check import GroundingChecker

    assert not GroundingChecker().check("In c1, ERBB2 has glm_coef 999.0.", None, "c1").ok


@pytest.mark.req("CLAUDE-CP-01")
@pytest.mark.parametrize("answer", _UNGROUNDED, ids=("pathway_stat", "made_up_set",
                                                     "de_stat", "counts"))
def test_the_gate_rejects_an_invented_pathway_de_or_count_number(answer: str) -> None:
    """Confident floor: every number traces to source or the answer is discarded. The
    pathway chat is a production path, so a program's score, q and coverage, a set id,
    a contrast statistic and a panel or cell count are held to source like a marker
    statistic is."""
    from panoscope.agent.grounding_check import GroundingChecker

    assert not GroundingChecker().check(answer, None, "c2").ok


@pytest.mark.req("CLAUDE-CP-01")
def test_the_gate_passes_a_program_line_that_is_the_record() -> None:
    """Refusal next to accuracy: the same gate must let the truth through, as an id
    and as the name the page shows, at the precision it is written with."""
    from panoscope.agent import config as cfg
    from panoscope.agent import enrichment
    from panoscope.agent.enrichment_themes import pretty_gene_set
    from panoscope.agent.grounding_check import GroundingChecker

    gate, said = GroundingChecker(), 0
    for ce in map(enrichment.load_or_compute, cfg.CLUSTER_ORDER):
        for p in ce.all_tested:
            if p.q_value is None:
                continue
            lines = (
                f"{p.gene_set}: test_statistic {p.score:.2f}, q {p.q_value:.1e}, "
                f"panel {p.genes_scored}/{p.set_size_full}.",
                f"{pretty_gene_set(p.gene_set)} is enriched in {ce.cluster} (z {p.score:.1f}) "
                f"on {p.genes_scored} of {p.set_size_full} set genes.",
            )
            for line in lines:
                result = gate.check(line, None, ce.cluster)
                assert result.ok, (line, result.summary())
                said += 1
    assert said, "the demo has no program with a q to say"


@pytest.mark.req("CLAUDE-CP-01")
@pytest.mark.parametrize("answer, ok", [
    ("A program counts as enriched when q < 0.05 with at least 3 leading-edge genes.", True),
    ("The top program in c1 has z 9.5.", False),              # names no set
    ("Androgen Response is enriched in c1 with q 0.04.", False),   # not the record's q
])
def test_the_gate_reads_a_threshold_as_a_threshold_and_an_orphan_as_unverifiable(
        answer: str, ok: bool) -> None:
    from panoscope.agent.grounding_check import GroundingChecker

    assert GroundingChecker().check(answer, None, "c1").ok is ok


@pytest.mark.req("CLAUDE-CP-01")
def test_the_gate_passes_the_frames_own_counts() -> None:
    """How many genes were given to no cluster and a cluster's share of cells are frame facts."""
    from panoscope.agent import data
    from panoscope.agent.grounding_check import GroundingChecker
    from panoscope.platforms.xenium import is_no_signal

    panel = len(data.load_panel())
    nosig = int(data.load_markers()["top_cluster"].map(is_no_signal).sum())
    cells = data.load_cells()["cluster"].value_counts()
    share = 100.0 * cells.iloc[0] / cells.sum()
    gate = GroundingChecker()
    assert gate.check(f"{nosig} of {panel} panel genes were given to no cluster.", None, "c1").ok
    assert gate.check(f"{cells.index[0]} is {share:.1f}% of cells.", None, "c1").ok
    assert not gate.check(f"{nosig + 1} of {panel} panel genes were given to no cluster.",
                          None, "c1").ok


# --------------------------------------------------------------------------- #
# Memory, hardcodes, the build
# --------------------------------------------------------------------------- #
@pytest.mark.req("CLAUDE-MEM-04")
def test_no_scope_free_memory_is_put_in_the_prompt(app_tree, monkeypatch) -> None:
    """CLAUDE.md: memory is not a memory of the user, and scope is enforced fail-closed.
    A leftover ``user_memory.jsonl`` (the store this used to read) reaches no prompt,
    and nothing in the package reads or writes one."""
    from panoscope.agent import loop
    from panoscope.agent.memory import _default_base

    base = _default_base()
    base.mkdir(parents=True, exist_ok=True)
    (base / "user_memory.jsonl").write_text(
        '{"summary": "LEFTOVER-PORTABLE-ENTRY", "claim": "x", "from": "another_study"}\n')
    for skill in ("marker-interpretation", "enrichment-interpretation"):
        assert "LEFTOVER-PORTABLE-ENTRY" not in loop.build_system_prompt("c1", skill=skill)
    assert not _sites(r"user_memory", skip=("claims/store.py",))


@pytest.mark.req("IMPL-7-03")
def test_no_demo_constant_is_left_in_code_every_study_runs() -> None:
    """IMPLEMENTATION §7 Phase D: tissue, cluster ids and the cell-type vocabulary are
    the study's, never the demo's."""
    left = (_sites(r"human breast tissue", only="pipeline")
            + _sites(r"c1\.\.c9", only="agent")
            + _sites(r"^_TYPE_HINTS\b", only="agent"))
    assert not left, left


@pytest.mark.req("IMPL-7-03")
def test_the_notes_stage_and_the_fallback_read_the_open_study(monkeypatch) -> None:
    from panoscope.agent import annotation, fallback
    from panoscope.agent import config as cfg
    from panoscope.pipeline.stages import notes

    class _Kidney:
        tissue = "human kidney"

    monkeypatch.setattr(cfg, "current_study", lambda: _Kidney())
    assert "human kidney" in notes._fallback_summary("Podocyte", ["NPHS1"])
    assert "human kidney" in notes._query("Podocyte", ["NPHS1"])

    class _View:
        def synonyms(self):
            return (("PT", "Proximal_Tubule"), ("CAF", "Stromal"))

    monkeypatch.setattr(annotation, "all_canonical",
                        lambda: {"Podocytes": (), "Proximal_Tubule": ()})
    monkeypatch.setattr(annotation, "_view", lambda: _View())
    assert fallback._alts_from_query("podocyte or proximal-tubule?") == [
        "Podocytes", "Proximal_Tubule"]
    assert fallback._alts_from_query("is this the PT") == ["Proximal_Tubule"]
    # A type this study did not annotate is not a hint here, whatever the demo calls it.
    assert fallback._alts_from_query("tumor, fibroblast or a CAF?") == []


@pytest.mark.req("CLAUDE-CMD-01")
def test_a_build_never_reaches_the_model() -> None:
    """CLAUDE.md: ``panoscope build`` is deterministic. The proposal is its own
    command (behaviour: ``test_pipeline``'s fresh-study build with a key set)."""
    assert not _sites(r"annotate_stage|stages import annotate", only="pipeline/run.py")
    assert "annotate" in _commands()


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-13.3-01")
def test_the_pathway_set_plots_derive_nothing() -> None:
    """Plots render, they do not derive. The set density (a sum over genes) and the
    set expression (a mean over genes) are built once; the readers only select."""
    from panoscope.ui import data_access as da

    for fn in (da.leading_edge_density, da.leading_edge_expr, da.dotplot_stats):
        body = inspect.getsource(inspect.unwrap(fn))
        assert not re.search(r"\.(agg|sum|mean|groupby)\(", body), fn.__name__


@pytest.mark.req("ARCH-13.3-01")
def test_no_page_averages_or_correlates_a_value() -> None:
    """The same for every page. One may count cells for a caption. A mean, a spread, a
    quantile or a correlation is a statistic, and those come from the build."""
    assert not _sites(r"\.(agg|mean|average|median|std|var|quantile|percentile|corr|corrcoef)\(", only="ui")


@pytest.mark.req("ARCH-13.3-01")
def test_the_built_plot_tables_hold_what_the_pages_used_to_compute() -> None:
    """The demo's committed aggregates equal the sum, the mean and the per-cluster
    statistics taken straight from its viz frames."""
    import pandas as pd

    from panoscope.agent import config as cfg
    from panoscope.agent import data, enrichment
    from panoscope.ui import data_access as da

    with cfg.use_study(DEMO_ID):
        ce = enrichment.load_or_compute(cfg.CLUSTER_ORDER[0])
        p = next(p for p in ce.all_tested if len(p.leading_edge) > 1)
        frames = pd.concat([data.get_density(g, 50) for g in p.leading_edge])
        want = frames.groupby(["hx", "hy"], as_index=False)[["count", "density"]].sum()
        got = da.leading_edge_density(ce.cluster, p.gene_set, 50)
        pd.testing.assert_frame_equal(got, want, check_dtype=False)

        expr = data.expr(data.expr_genes())
        mean = da.leading_edge_expr(ce.cluster, p.gene_set)["value"]
        assert mean.tolist() == pytest.approx(
            expr[list(p.leading_edge)].mean(axis=1).tolist(), rel=1e-5, abs=1e-6)

        gene = p.leading_edge[0]
        row = da.dotplot_stats((gene,)).set_index("cluster").loc[ce.cluster]
        vals = expr.merge(data.load_cells(), on="cell_id")
        vals = vals.loc[vals["cluster"] == ce.cluster, gene]
        assert (row["mean"], row["pct"], row["n_cells"]) == pytest.approx(
            (vals.mean(), (vals > 0).mean() * 100.0, len(vals)))


def test_the_picture_tables_are_the_same_however_few_cells_are_read_at_once(app_tree, monkeypatch) -> None:
    """All cells of a large panel do not fit in memory, so the build reads them in pieces."""
    import pandas as pd

    from panoscope.agent import config as cfg
    from panoscope.agent import data
    from panoscope.data.study import Study
    from panoscope.pipeline import store
    from panoscope.pipeline.stages import aggregates

    study, whole, sizes = Study.open(DEMO_ID), data.in_pieces, []

    def few(path, columns=None):
        for piece in whole(path, columns, 500_000):
            sizes.append(len(piece))
            yield piece

    at = own_viz(study) / "aggregates"
    made = [at / "set_expr.parquet", at / "dotplot.parquet"]
    before = [pd.read_parquet(p) for p in made]
    monkeypatch.setattr(data, "in_pieces", few)
    monkeypatch.setattr(aggregates, "_bins", lambda: [])                   # the densities are not read this way
    with cfg.use_study(study):
        programs = [store.load_enrichment(c) for c in cfg.CLUSTER_ORDER]    # the demo's own result lies outside its folder
        monkeypatch.setattr(aggregates.agent_enrichment, "all_enrichments", lambda: programs)
        assert aggregates.run_aggregates(DEMO_ID) == made
    assert len(sizes) > 5 and sum(sizes) == len(before[0])
    for p, was in zip(made, before):
        pd.testing.assert_frame_equal(pd.read_parquet(p), was)


@pytest.mark.req("UI-2.1-03", "UI-2.3-05")
def test_the_summary_drill_down_tables_use_the_shared_surface() -> None:
    """Interface §2.1 R8: every evidence table is the declared blocks, and a
    never-measured row is never cut by a top-N. The Summary builds no table of its own."""
    assert _sites(r"\bsurface\.table_html\(", only="ui/summary.py")
    assert not _sites(r"evidence.*\[:8\]|leading_edge\[:8\]|<table class=\"pano-sum-table\"",
                      only="ui/summary.py")


@pytest.mark.req("UI-2.5-01")
def test_a_header_with_no_runner_up_says_that_none_was_found(app_tree, monkeypatch) -> None:
    """Interface §2.5: the header names the runner-up, because the question is why it is
    not the other type. Six of the nine demo clusters have none, and the header says so.
    A lookup that failed says something else."""
    from panoscope.agent import discriminate
    from tests.ui.screen import open_app, run, screen_text

    def header() -> str:
        at = run(open_app("markers", cluster="c1").toggle(key="rv_reveal_c1").set_value(True))
        return next(line for line in screen_text(at).splitlines() if "Driven by" in line)

    assert "No other cell type competes in c1's measured markers." in header()
    monkeypatch.setattr(discriminate, "discriminate", lambda *_a, **_k: 1 / 0)
    assert "Whether another cell type competes could not be worked out." in header()


@pytest.mark.req("UI-3-02")
@pytest.mark.parametrize("study, name, why", [
    (DEMO_ID, "HALLMARK_ANGIOGENESIS", "no single gene is called"),
    (DEMO_ID, "COL1A1", "is not on this panel"),
    (MINI_ID, "ERBB2", "this study has no data for gene_map"),
], ids=("not_a_gene", "never_measured", "never_prepared"))
def test_a_view_that_cannot_be_drawn_says_which_reason_it_is(study, name, why) -> None:
    """Interface §2.1 R7: a thing a view cannot take and a view this study never prepared
    are two failures, and each says so. A page offers only what its own views take. In the
    conversation any name can be asked for, so there the figure tool gives the reason."""
    from panoscope.agents.desk import Desk
    from panoscope.agents.evidence import Book, UnknownEvidence
    from panoscope.agents.tools import TOOLS, Refused
    from panoscope.data.study import Study

    s = Study.open(study)
    with pytest.raises((Refused, UnknownEvidence), match=why):
        TOOLS["show_figure"].fn(Desk("case_lead", s, Book(s), subject="c1"), figure="gene_map", gene=name)


@pytest.mark.req("ARCH-9.5-04")
def test_a_gene_given_to_no_cluster_was_measured_so_its_map_is_drawn() -> None:
    from panoscope.agents.desk import Desk
    from panoscope.agents.evidence import Book
    from panoscope.agents.tools import TOOLS
    from panoscope.data.study import Study

    s = Study.open(DEMO_ID)
    said = TOOLS["show_figure"].fn(Desk("case_lead", s, Book(s), subject="c7"), figure="gene_map", gene="PPARG")
    assert said.startswith("Now showing where one gene's signal sits in the tissue: PPARG.") and "gave it to no cluster" in said


@pytest.mark.req("SKE-S4-01")
def test_the_enrichment_skill_promises_no_confidence() -> None:
    """No band on characterisation, so the skill's opening promises no confidence."""
    text = (PKG / "skills" / "enrichment-interpretation" / "SKILL.md").read_text()
    assert "a confidence" not in text.split("\n## ")[0]


@pytest.mark.req("ARCH-12-02")
def test_the_export_header_names_the_reference_that_was_used(app_tree) -> None:
    """The band's canonical list came from the study's reference view, so the report
    header names that view's sources and releases."""
    from panoscope.data.study import Study
    from panoscope.reference import view
    from panoscope.ui import report

    used = view.for_study(Study.open(DEMO_ID)).releases
    assert used, "the demo's view names no release"
    assert report._provenance(DEMO_ID)["reference_releases"] == tuple(
        f"{n} {r}" for n, r in used)


# --------------------------------------------------------------------------- #
# Operations and packaging
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-18-04")
def test_a_comparison_of_two_builds_names_the_cause_and_every_call_it_moved(study_builder, tmp_path, capsys) -> None:
    """ARCH §17.2 and §18: the same files give the same build, and a difference is traced to the file, the reference
    release or the code it comes from."""
    import pandas as pd

    from panoscope import cli

    study = study_builder("s", clusters=["c1", "c5"])
    assert cli.main(["build", "--study", "s"]) == 0
    earlier = str(shutil.copytree(study, tmp_path / "earlier"))
    assert cli.main(["build", "--study", "s"]) == 0
    capsys.readouterr()
    assert cli.main(["diff", earlier, "s"]) == 0 and "The same calls and the same records" in capsys.readouterr().out
    # Built in another folder it must be the same too, so nothing written may name this one.
    assert not [p for p in study.rglob("*.json") if str(study_builder.root) in p.read_text("utf-8")]

    # A study's name stands in every line of the records, and may also be a word of them.
    for name in ("same_data", "Tumor", "c1", "ERBB2", "s.two"):
        study_builder(name, clusters=["c1", "c5"])
        with pytest.raises(SystemExit, match="has not been built yet"):
            cli.main(["diff", name, "s"])
        assert cli.main(["build", "--study", name]) == 0
        capsys.readouterr()
        assert cli.main(["diff", name, "s"]) == 0, capsys.readouterr().out[:600]
        assert "The same calls and the same records" in capsys.readouterr().out

    shutil.copytree(study_builder.root / "studies" / "c1", study_builder.root / "studies" / "c1 copy")       # as the Finder does it
    m = study_builder.root / "studies" / "c1 copy" / "manifest.json"
    m.write_text(m.read_text().replace('"dataset_id": "c1"', '"dataset_id": "c1 copy"'))
    with pytest.raises(SystemExit, match="'c1 copy' needs another name"):
        cli.main(["diff", "c1 copy", "s"])

    records = study / "interp" / "records"                   # each table of a comparison has a folder of its own
    deeper = shutil.copytree(records / "assignment", records / "comparison" / "de_edger")
    assert cli.main(["diff", earlier, "s"]) == 1
    said = capsys.readouterr().out.splitlines()              # nobody has asked to see a call yet
    assert said[:2] == ["c1: differs", "c5: differs"] and len(said) == 3 and said[2].startswith("What differs is left out")
    from panoscope.cases import view
    from panoscope.data.study import Study

    assert view.hidden_now(Study(id="s", data_root=study.parents[1])) == {"c1", "c5"}
    assert cli.main(["diff", earlier, "s", "--reveal"]) == 1 and "c1 comparison/de_edger " in capsys.readouterr().out
    assert not view.hidden_now(Study(id="s", data_root=study.parents[1]))        # its record says that somebody asked
    shutil.rmtree(deeper.parent)

    table = study / "inputs" / "markers_top.csv"
    rows = pd.read_csv(table)
    rows.loc[rows["top_cluster"] == "c5", ["glm_coef", "pearson"]] *= 0.3
    rows.to_csv(table, index=False)
    assert cli.main(["build", "--study", "s"]) == 0
    capsys.readouterr()
    assert cli.main(["diff", earlier, "s"]) == 1
    said = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"input markers_top.csv: \w{12} -> \w{12}", said[0])
    [moved] = [x for x in said if x.startswith("c5 confidence: ")]
    was, now = moved.removeprefix("c5 confidence: ").split(" -> ")
    assert was != now and not [x for x in said if x.startswith("c1 confidence")]
    assert any(x.startswith("c5 assignment ") for x in said) and not [x for x in said if x.startswith("c1 assignment ")]
    assert not re.search(r"sha256|digest", "\n".join(said)) and any(re.match(r"c5 \w+ pearson: 0\.\d+ -> 0\.\d+$", x) for x in said)

    # What the manifest does not list is a cause too: a cell more, a call supplied otherwise, a sample's own table.
    for file, text in (("viz/cells.csv", "cell_id,x,y,cluster\n"), ("interp/annotation.json", "{}\n"), ("inputs/samples/S2/markers_top.csv", "gene\n")):
        put = study / file
        put.parent.mkdir(parents=True, exist_ok=True)
        put.write_text(text)
        cli.main(["diff", earlier, "s"])
        assert f"input {file.removeprefix('inputs/')}: " in capsys.readouterr().out
    with pytest.raises(SystemExit, match="neither a study nor the folder of one"):
        cli.main(["diff", earlier, "no_such_study"])
    next((study / "interp" / "records").rglob("*.json")).write_text('{"unit": "c1", ')
    with pytest.raises(SystemExit, match="is damaged, so nothing can be compared"):
        cli.main(["diff", earlier, "s"])


@pytest.mark.req("IMPL-8-03", gap=True)
def test_an_install_without_the_repository_has_a_study_to_open() -> None:
    """IMPLEMENTATION §8: a small fixture study ships in the package, and ``fetch-demo``
    gets the demo by its DOI and checks it. A plain install has neither."""
    assert "fetch-demo" in _commands()
    assert list(PKG.rglob("manifest.json"))


@pytest.mark.req("ARCH-18-03")
def test_the_manifest_and_a_lab_note_carry_a_spec_version() -> None:
    """ARCH §18: a note is read for years after the version that wrote it. The cluster files keep the first version's
    form, byte for byte, so the manifest that lists them carries theirs."""
    from panoscope.agent import memory

    manifest = json.loads((DEMO / "manifest.json").read_text())
    assert "spec_version" in manifest
    assert {f"interp/clusters/{p.name}" for p in (DEMO / "interp" / "clusters").glob("*.json")} <= set(manifest["artifacts"])
    note = memory.create_note(claim="EPCAM marks epithelial cells", scope="lab", basis="convention",
                              note_type="marker_meaning", subject_markers=("EPCAM",), literature_search=lambda _q: ())
    [saved] = memory.corrections_dir(None).glob(f"{note.id}.json")
    assert "spec_version" in json.loads(saved.read_text())


@pytest.mark.req("IMPL-9-05")
def test_ci_lints_and_installs_once_without_the_extras() -> None:
    """IMPLEMENTATION §9 names seven jobs. The suite's own job covers spatial, reference
    and licence, and lint, core, wheel size and out-of-tree have theirs."""
    import yaml

    jobs = yaml.safe_load((PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]
    runs = [step.get("run", "") for job in jobs.values() for step in job["steps"]]
    assert any(re.search(r"\bruff\b", r) for r in runs)
    assert any(re.search(r"""pip install (-e )?["']?\.["']?(\s|$)""", r) for r in runs)
