"""Operational and platform rows (ARCH §5-§7, §9.5, §11.2, §12, §18; llm-access §5;
IMPLEMENTATION §8), each by the outcome that somebody using the app would see.
"""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import pytest

from tests.conftest import DATASETS_ROOT, DEMO_ID, MINI_ID, clear_all_caches

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "panoscope"


# --------------------------------------------------------------------------- #
# ARCH §7: reference data resolves, it never retrieves at question time
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-7-01")
def test_a_chat_turn_that_reads_reference_data_opens_no_connection(
        app_tree, fake_model, no_network) -> None:
    """The model asks for the panel, the markers and a rival test (all of which read the
    reference view); the turn completes with zero internet connects and nothing new in
    the reference cache."""
    from panoscope.agent import loop
    from tests.fixtures.fake_model import reply, tool_use

    fake_model.script(
        reply(tool_use("panel_lookup", {"gene": "CD4"}),
              tool_use("marker_lookup", {"cluster": "c3"}),
              tool_use("discriminate_call", {"cluster": "c3", "alt_cell_type": "T cells"})),
        "c3 reads as Macrophages.")
    r = loop.chat("is c3 really macrophages?", cluster="c3")
    assert len(fake_model.calls) == 2, "the tools ran and the model was asked again"
    tool_results = fake_model.calls[1]["messages"][-1]["content"]
    assert len(tool_results) == 3 and r.text
    assert no_network == []
    assert list(Path(os.environ["PANOSCOPE_REFERENCE_DIR"]).rglob("*.*")) == []


# --------------------------------------------------------------------------- #
# ARCH §11.2 / llm-access §5: the client, caching, credentials, dependencies
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-11.2-03")
def test_anthropic_base_url_is_honoured(monkeypatch) -> None:
    pytest.importorskip("anthropic")
    from panoscope.agent import loop

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9/gateway")
    client = loop.PanoscopeAgent(api_key="sk-test")._get_client()
    assert str(client.base_url).startswith("http://127.0.0.1:9/gateway")


@pytest.mark.req("ARCH-11.2-03")
def test_each_agent_can_go_through_a_gateway_or_to_another_provider(monkeypatch) -> None:
    """A bare model name is Anthropic's, through the gateway when one is set. "provider:name" is
    any other provider LangChain knows, and then no Anthropic key is asked for."""
    chat_models = pytest.importorskip("langchain.chat_models")
    from langchain_core.language_models import FakeListChatModel

    from panoscope.agents import models as M

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9/gateway")
    model, _ = M.Models().get("case_lead")
    assert str(model._client.base_url).startswith("http://127.0.0.1:9/gateway")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert "ANTHROPIC_API_KEY" in M.Models().why_not()
    for role in M.config()["roles"]:
        monkeypatch.setenv(f"PANOSCOPE_MODEL_{role.upper()}", "openai:some-model")
    other = FakeListChatModel(responses=[""])
    monkeypatch.setattr(chat_models, "init_chat_model",
                        lambda name, **kw: other if name == "openai:some-model" else None)
    # the spending limit holds only for a model whose price is known
    assert "openai:some-model has no price" in M.Models().why_not()
    monkeypatch.setitem(M.config()["prices"], "openai:some-model", [1, 1, 1, 1])
    assert M.Models().why_not() == "" and M.Models().get("investigator")[0] is other


@pytest.mark.req("ARCH-11.2-03")
def test_a_provider_that_is_not_installed_ends_the_run_with_a_sentence(monkeypatch) -> None:
    """Whoever asked gets an answer from the evidence and the reason, never a traceback."""
    from panoscope.agents import models as M
    from panoscope.agents.build import run_agent
    from panoscope.agents.desk import Desk

    monkeypatch.setenv("PANOSCOPE_MODEL_CLAIM_CHECKER", "nobody:their-model")
    monkeypatch.setitem(M.config()["prices"], "nobody:their-model", [0, 0, 0, 0])
    run = run_agent("claim_checker", Desk("claim_checker"), "Is it so?", M.Models())
    assert not run.finished and run.ended.startswith("nobody:their-model cannot be used here")
    assert run.record()["calls"] == 0


# --------------------------------------------------------------------------- #
# ARCH §18 / harness-design §7: what a reply, and a study's setup, leave on record
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-18-05")
def test_a_reply_keeps_its_steps_its_model_and_its_cost_in_one_record(app_tree) -> None:
    from panoscope.cases.session import Session
    from panoscope.data.study import Study
    from tests.agents.fakes import models, scripted, use
    from tests.cases.test_session import fact, say, yes

    lead = scripted(use(("query_evidence", {"about": "c8", "names": ["TCL1A"]})),
                    say(fact("measured", "TCL1A@c8")))
    s = Session(Study.open(DEMO_ID), models(case_lead=lead, claim_checker=yes()), by="Ana")
    s.say("what about TCL1A?", unit="c8")
    asked, reply = map(json.loads, s.log.path.read_text().splitlines())
    assert [(r["n"], r["who"]) for r in (asked, reply)] == [(0, "biologist"), (1, "panoscope")]
    run = reply["run"]
    [step] = run["steps"]
    assert (step["tool"], step["inputs"]["names"]) == ("query_evidence", ["TCL1A"])
    assert "TCL1A" in step["result"]
    assert (run["role"], run["ended"], run["calls"]) == ("case_lead", "finished", 2)
    assert run["model"] and run["usd"] > 0 and sum(run["tokens"].values()) == 220
    assert run["started"] and run["seconds"] >= 0 and run["sent_back"] == []


@pytest.mark.req("ARCH-18-07")
def test_what_proposing_the_cell_types_cost_is_kept_with_the_study(app_tree, fake_model) -> None:
    """The third step of a setup that asks a model: "Propose cell types with the model". It counts towards the
    study's limit as every agent does, and at the limit nothing more is asked."""
    from types import SimpleNamespace as NS

    from panoscope import cli
    from panoscope.agents.models import Ledger, OverBudget, cost
    from panoscope.cases.store import cases_dir
    from panoscope.pipeline.stages import annotate
    from tests.fixtures.fake_model import reply, text

    answer = reply(text(json.dumps({"cell_type": "Tumor", "cell_type_short": "Tumor", "category": "Epithelial",
                                    "lineage": "Epithelial"})))
    answer.usage = NS(input_tokens=43210, output_tokens=987, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    fake_model.script(*[answer] * 40)
    assert len(annotate.run_annotate(DEMO_ID, force=True)) == 9
    each = cost("claude-sonnet-4-6", {"input_tokens": 43210, "output_tokens": 987})
    kept = json.loads((app_tree / DEMO_ID / "interp" / "annotation.json").read_text())["asked"]
    assert kept["model"] == "claude-sonnet-4-6" and kept["usd"] == pytest.approx(9 * each, abs=1e-3)
    ledger = Ledger(cases_dir(DEMO_ID) / "spend.jsonl")
    assert ledger.spent == pytest.approx(9 * each)
    ledger.set_limit(ledger.spent, "now")
    asked = len(fake_model.calls)
    with pytest.raises(OverBudget, match="spending limit"):
        annotate.run_annotate(DEMO_ID, force=True)
    assert len(fake_model.calls) == asked
    with pytest.raises(SystemExit, match="stopped: this study's spending limit"):
        cli.main(["annotate", "--study", DEMO_ID, "--force"])


@pytest.mark.req("CLAUDE-AG-01")
def test_the_older_loop_sends_no_study_name_and_no_address(app_tree, fake_model) -> None:
    """It proposes cell types and writes notes. A lab note it reads names its study and its author."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory
    from panoscope.agent.tools import memory_base_dir
    from panoscope.pipeline.stages import annotate
    from tests.fixtures.fake_model import reply, tool_use

    with cfg.use_study(DEMO_ID):
        memory.create_note(claim=f"ERBB2 is lost in {DEMO_ID}", scope="dataset", basis="own_validation", dataset=DEMO_ID,
                           subject_markers=["ERBB2"], attributed_to="ana@example.org", literature_search=lambda _q: (),
                           base_dir=memory_base_dir())
    fake_model.script(*[reply(tool_use("memory_read", {})), "{}"] * 9)
    annotate.run_annotate(DEMO_ID, force=True)
    sent = json.dumps([{k: v for k, v in c.items() if k in ("system", "messages")} for c in fake_model.calls], default=str)
    assert "left out: a study, sample or patient name" in sent and "own_validation" in sent       # the note was read
    assert DEMO_ID not in sent and "ana@example.org" not in sent


@pytest.mark.req("ARCH-18-07")
def test_what_the_data_converter_cost_is_kept_with_the_study(tmp_path, monkeypatch) -> None:
    """The other bill of a setup, for reading papers, is in the version of the papers
    (test_corpus_build.py)."""
    pytest.importorskip("anndata")
    from tests.agents.fakes import models
    from tests.convert import test_load as T

    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(tmp_path / "root"))
    agent = T.converter([T.EXPR, T.META], T.cosmx_mapping())
    p = T.propose(T.cosmx(tmp_path / "raw", patients=("Hoang Mai",)),
                  models=models(data_converter=agent), platform="CosMx")
    study, _ = T.load(p, T.Confirmed(4, 2, "pixel", {"Hoang Mai": "P1"}, um_per_pixel=0.12),
                      stated={"tissue": "human lung"}, study_id="lung", **T.SAID)
    bill = json.loads((study.inputs / "conversion.json").read_text())["run"]
    assert bill["calls"] == len(agent.seen) > 1
    assert sum(bill["tokens"].values()) == 110 * bill["calls"]     # what a scripted call reports
    assert bill["model"] and bill["usd"] > 0


_CLOUD_CREDENTIALS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                      "GOOGLE_APPLICATION_CREDENTIALS", "AZURE_CLIENT_SECRET",
                      "AZURE_OPENAI_API_KEY", "VERTEX_API_KEY")


@pytest.mark.req("LLM-5-01")
def test_nothing_asks_the_biologist_to_paste_a_cloud_credential() -> None:
    """The SDK's own credential chain owns cloud credentials: no shipped string, and no
    line of .env.example, names one."""
    shipped = [p for p in PKG.rglob("*") if p.suffix in (".py", ".md")]
    offenders = [f"{p.relative_to(REPO)}: {c}" for p in [*shipped, REPO / ".env.example"]
                 for c in _CLOUD_CREDENTIALS if c in p.read_text(errors="ignore")]
    assert offenders == []
    assert "ANTHROPIC_API_KEY" in (REPO / ".env.example").read_text()   # the file is read


def _pyproject() -> dict:
    with (REPO / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


@pytest.mark.req("LLM-5-02")
def test_no_gateway_library_is_a_dependency() -> None:
    proj = _pyproject()["project"]
    deps = [*proj["dependencies"], *(d for ds in proj["optional-dependencies"].values()
                                     for d in ds)]
    assert any(d.startswith("anthropic") for d in deps)               # the list is real
    assert [d for d in deps if d.lower().startswith(("litellm", "openrouter"))] == []


# --------------------------------------------------------------------------- #
# IMPLEMENTATION §8: the study store never ships; the wheel stays small
# --------------------------------------------------------------------------- #
@pytest.mark.req("IMPL-8-02")
def test_the_wheel_excludes_the_study_store_and_its_package_is_under_5_mb() -> None:
    """The CI wheel job builds and measures the real wheel; this is its offline floor:
    only panoscope/ is packaged, the exclude list names the store, and everything under
    panoscope/ adds up to under 5 MB."""
    build = _pyproject()["tool"]["hatch"]["build"]
    assert build["targets"]["wheel"]["packages"] == ["panoscope"]
    assert {"studies", "tests"} <= set(build["exclude"])
    assert not (PKG / "studies").exists()
    size = sum(p.stat().st_size for p in PKG.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts)
    assert size < 5 * 1024 * 1024, size


def _commands() -> dict:
    import argparse

    from panoscope.cli import build_parser

    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    return sub.choices


# --------------------------------------------------------------------------- #
# ARCH §12: source, version and licence per claim; --official-sources-only
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-12-02")
def test_every_reference_edge_names_its_source_release_and_licence() -> None:
    from panoscope.agent import config as cfg
    from panoscope.reference import view

    v = view.for_study(cfg.current_study())
    releases = dict(v.releases)
    assert releases and all(releases.values())                     # a version per source
    edges = v.graph.edges
    assert edges
    for e in edges:
        assert e.source.partition("@")[2] in releases.values() and e.licence, e


@pytest.mark.req("CORP-A10")
def test_a_study_can_keep_to_official_sources_until_it_is_told_otherwise(study_builder, tmp_path, monkeypatch) -> None:
    """Every source is a column on its edges, with its licence. The choice is kept with the study, so that its pages and
    its next build read the same sources, and the page says which were not read."""
    from panoscope import cli
    from panoscope.data.study import Study
    from panoscope.reference import view
    from tests.test_reference_view import _kidney_cache

    monkeypatch.setenv("PANOSCOPE_REFERENCE_DIR", str(tmp_path / "ref"))
    _kidney_cache(tmp_path / "ref")                          # an invented PanglaoDB, with one breast row
    built = study_builder("s", tissue="UBERON:0000310")

    def read() -> tuple[set[str], str]:
        clear_all_caches()
        v = view.for_study(Study(id=built.name, data_root=study_builder.root))
        return {e.source.split("@")[0] for e in v.graph.edges if e.predicate == "marks"}, " ".join(v.scope)

    everything, _ = read()
    assert "panglaodb" in everything
    for flag, now in (["--official-sources-only"], False), ([], False), (["--no-official-sources-only"], True):
        assert cli.main(["build", "--study", built.name, *flag]) == 0
        used, scope = read()
        assert ("panglaodb" in used, "keeps to official sources" in scope) == (now, not now), (flag, used, scope)
    assert used == everything


# --------------------------------------------------------------------------- #
# What a study keeps, and what several donors, samples or studies add
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-6.4-03")
def test_a_lab_convention_given_at_setup_can_be_recalled(app_tree) -> None:
    """It is kept in the manifest and as a lab note, once, whole, and under the name of who gave it."""
    from panoscope import platforms
    from panoscope.agent import config as cfg
    from panoscope.agent.intake import derive
    from panoscope.data.study import Study
    from panoscope.knowledge.recall import recall
    from panoscope.ui import onboarding

    study = Study.open(DEMO_ID)
    said = "we call FAP+ cells CAFs, in tumour and beside it"
    for _again in range(2):
        assert onboarding._apply(study, derive(platforms.for_study(study), study), {"lab_conventions": said}) == []
        clear_all_caches()
    [got] = recall(Study.open(DEMO_ID), subject="FAP").items
    assert (got.text, got.level, got.basis) == (said, "study", "convention") and cfg.actor() in got.said_by


@pytest.mark.req("ARCH-9.5-06")
def test_an_abundance_change_from_two_donors_a_side_is_underpowered_as_a_whole(demo) -> None:
    """Two donors a side cannot carry a comparison, however small its p-value. That is true of the
    whole result, so no row of it shows a number: not to a reader, not to an agent, not on the page."""
    from panoscope.agents.evidence import Book
    from panoscope.analyses.compare import compare
    from panoscope.results.package import _groups
    from panoscope.ui import results_page
    from tests.analyses.planted import holding, planted

    def study(donors: int, method: str = "abundance_propeller") -> Book:
        who = [{"sample": f"{c}{i}", "donor": f"{c}{i}", "condition": c}
               for c in ("treated", "control") for i in range(donors if c == "treated" else 3)]
        rows = [dict(cell_type=t, contrast="treated vs control", Tstatistic=s, logFC=s, FDR=0.001, SpatialFDR=0.001)
                for t, s in (("T cell", 5.25), ("B cell", -4.25))]
        return holding(Book(demo), *(planted(m, rows, groups=who, contrast=["treated", "control"])
                                     for m in ("abundance_propeller", "abundance_milo")))

    def page(book: Book) -> str:
        return results_page.table_html(book, "differential-abundance", "", book.row_ids("differential-abundance"), [])

    enough, few = study(3), study(2)
    assert {f.state for f in enough.rows_about("differential-abundance")} == {"observed"}
    assert "5.25" in page(enough) and "clear results: 4" in page(enough)
    facts = few.rows_about("differential-abundance")
    assert len(facts) == 4 and {(f.state, f.values) for f in facts} == {("underpowered", ())}
    assert "treated has only 2 donors. That is too few to judge a change" in facts[0].text
    seen = page(few) + compare(few, "differential-abundance", "") + " ".join(f.text for f in facts)
    assert "not judged: too few donors: 4" in seen and "0 conflict" not in seen
    assert not [n for n in ("5.25", "4.25", "0.001", "▲", "more common") if n in seen]

    told: list[tuple[str, str]] = []                     # and whoever signs it is told before they do
    p = few.packages[0]
    _groups(p.info, p.spec, p.groups, lambda severity, text: told.append((severity, text)))
    assert ("warns", "condition 'treated' has 2 donor(s); 3 are needed to judge a change, so no number of this "
                     "result will be shown") in told


@pytest.mark.req("ARCH-5.2-02")
def test_the_confirmed_calls_can_be_taken_out_cell_by_cell(app_tree) -> None:
    """squidpy and napari need the call of each cell. A call that nobody has confirmed is not among them."""
    import io

    import pandas as pd

    from panoscope.agent import config as cfg
    from panoscope.cases.session import Session
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da
    from tests.agents.fakes import models

    study = Study.open(DEMO_ID)
    s = Session(study, models(), by="Ana")
    s.reveal("c8")
    s.decide("c8", "accept")
    s.decide("c2", "override", label="CAF", basis="our FAP stain")
    s.decide("c3", "override", label="Debris", basis="our image", exclude=True)
    s.decide("c5", "defer")
    with cfg.use_study(study):
        out = pd.read_csv(io.StringIO(da.cells_csv()), keep_default_na=False, dtype={"cell_id": str})
        cells = da.cells_df()
    assert set(out.loc[out["exclude"], "cluster"]) == {"c3"}
    assert list(out.columns) == ["cell_id", "cluster", "call", "exclude"] and list(out["cell_id"]) == list(cells["cell_id"])
    said = out.groupby("cluster")["call"].unique().map(list).to_dict()
    assert said.pop("c8") == ["Dendritic"] and said.pop("c2") == ["CAF"] and said.pop("c3") == ["Debris"]
    assert set(map(tuple, said.values())) == {("",)}


@pytest.mark.req("UI-4.5-02")
def test_a_marker_the_call_rests_on_that_differs_between_samples_asks_for_a_re_check(
        tmp_path) -> None:
    """SYNG03 is a reference marker of c1's type. One sample gives it to c1 and the other to c2.
    Enough markers were compared, so nothing else asks for a re-check here. The band stays."""
    from panoscope.agents.evidence import Book
    from panoscope.pipeline import records
    from panoscope.pipeline.decisions import assessments
    from panoscope.ui import evidence_table
    from tests.test_concordance_wired import _one_unit_built_two_ways

    study = _one_unit_built_two_ways(tmp_path, "rich", dropout=False, canonical=(1, 2, 3))
    built = records.build_all(study)["c1"]
    said = {d.rule: (d.outcome, d.because) for d in built.record.decisions if "differ" in d.rule or "diverg" in d.rule}
    assert said == {"concordance:divergent": ("gene|g=gene:SYNG03", said["concordance:divergent"][1]),
                    "verify:samples_differ": ("re-check", ("SYNG03",))}
    assert (built.verdict.band, built.verdict.verify, built.assignment.verify) == ("Very High", True, True)
    assert "The samples do not agree on SYNG03." in Book(study).band("c1").text
    [row] = [i for i in built.evidence.items if i.subject.display() == "SYNG03"]
    assert "reads differently between the samples" in evidence_table._chips(row, built.canonical)

    class Other:                             # a type of the biologist's own, whose markers the samples agree on
        def canonical(self, label): return ("SYNG01", "SYNG02")
        def reads_as(self, label): return label
    assert not assessments(built, "Synthetic Type B", Other()).biologist.verify


# --------------------------------------------------------------------------- #
# ARCH §5.3 / memory-design §4, §9: where a note is compared, and where it is not
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-5.3-02")
def test_a_note_is_compared_with_every_study_but_its_own(app_tree) -> None:
    """The demo does not say how its tissue was fixed. At home that stops nothing. In another
    study it is said."""
    from panoscope.agent import config as cfg
    from panoscope.agent import memory
    from panoscope.knowledge.recall import recall

    with cfg.use_study(DEMO_ID):
        memory.create_note(claim="ERBB2 bleeds in dense stroma", scope="lab",
                           basis="own_validation", dataset=DEMO_ID, attributed_to="Ana",
                           note_type="marker_convention", subject_markers=["ERBB2"],
                           literature_search=lambda _q: ())
        [home], [away] = (recall(x, subject="ERBB2").items for x in (DEMO_ID, MINI_ID))
    assert (home.verdict, home.reason) == ("applies", "it was noted in this study")
    assert away.verdict == "cannot_tell"
    assert "disease, fixation and segmentation are not recorded for either study" in away.reason


# --------------------------------------------------------------------------- #
# Implementation plan, minor: a cluster's own measurement is OBSERVED
# --------------------------------------------------------------------------- #
@pytest.mark.req("PLAN-MINOR-01")
def test_every_cluster_reads_its_own_measurement_as_observed() -> None:
    """Every cluster that jazzPanda reported rows for (markers_top.csv top_cluster) is
    OBSERVED in its own frame in both of its records, never TESTED_ABSENT."""
    import csv

    from panoscope.types.subject import subject, unit

    study = DATASETS_ROOT / DEMO_ID
    with (study / "inputs" / "markers_top.csv").open() as f:
        clusters = {r["top_cluster"] for r in csv.DictReader(f)} - {"NoSig", ""}
    assert len(clusters) == 9
    for c in sorted(clusters):
        key = subject("unit", u=unit(c)).key
        for kind in ("assignment", "characterisation"):
            rec = json.loads((study / "interp" / "records" / kind / f"{c}.json").read_text())
            own = [d["outcome"] for d in rec["decisions"] if d.get("refs") == [key] and d["rule"].startswith("measure:")]
            assert own == ["observed"], (c, kind, own)
