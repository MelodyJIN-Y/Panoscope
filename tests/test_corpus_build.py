"""The corpus build entry: D2 scope, fresh / resume / top-up versions, refusal without a
key, the header's staleness, and a literature-off build that is byte-identical.
Stubbed vocabulary, retrieval and reader; no network, no model."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from panoscope.corpus import build as B
from panoscope.corpus.channels import _Run
from panoscope.corpus.read import Receipt
from panoscope.corpus.retrieve import key_state
from panoscope.corpus.store import (
    Corpus, CorpusDamaged, CorpusUnavailable, CorpusVersion, QueryRun, SourceRecord, corpus_path, held, load,
    none_held, save,
)
from panoscope.corpus.window import CellTypeEntry
from panoscope.data.study import Study
from tests.conftest import DEMO_ID
from tests.test_corpus_read import ABSTRACT, FULL, MARK, POSTN, Stub, _ctx

TODAY = date(2026, 11, 8)


@pytest.fixture
def stubbed(monkeypatch):
    """The demo study read-only, with every network stage stubbed; returns the call log."""
    calls: list[str] = []
    monkeypatch.setattr(B, "context_for", lambda study: _ctx(study=study.id))
    monkeypatch.setattr(B, "_context", B.context_for)
    monkeypatch.setattr(B, "scope", lambda study, types: ("POSTN",))
    monkeypatch.setattr(B, "panel", lambda study: ())      # the light depth: test_corpus_light

    def vocabulary(gene, tissue):
        calls.append(f"vocab {gene}")
        return POSTN, (QueryRun(f"hgnc {gene}", "vocab:hgnc", gene, total=1, retrieved=1),
                       QueryRun(f"census {gene}", "census", gene, total=1))

    def retrieve(ctx, gene, terms, *, today, tissue_terms, path, papers_of_interest):
        calls.append(f"retrieve {gene}")
        try:
            run = _Run(load(path), path, 0, today.isoformat())
        except CorpusUnavailable:
            run = _Run(Corpus(), path, 0, today.isoformat())
        run.log(QueryRun(f"q {gene}, basal cells", "C1", gene, "Myoepithelial"))
        if gene != "POSTN":
            run.log(QueryRun(f"q {gene}", "C1", gene, "Fibroblasts"))
            return run.corpus
        rec = SourceRecord(uri="pmid:1", title="POSTN in breast", abstract=ABSTRACT,
                           full_text=FULL, via="Europe PMC", year=2026)
        run.log(QueryRun("q POSTN", "C1", gene, "Fibroblasts", total=1, retrieved=1,
                         ids=(rec.uri,)), [rec])
        run.log(QueryRun("prefilter gate for POSTN", "gate", gene, total=1, retrieved=1,
                         ids=(rec.uri,)))
        return run.corpus

    monkeypatch.setattr(B.vocab, "vocabulary", vocabulary)
    monkeypatch.setattr(B, "retrieve", retrieve)
    monkeypatch.setattr(B, "refresh_notes", lambda study: calls.append("notes"))  # never data/
    return calls


def _build(**kw):
    receipt = Receipt()
    corpus = B.build(Study.open(DEMO_ID), today=TODAY, receipt=receipt,
                     reader=kw.pop("reader", Stub([MARK])), **kw)
    return corpus, receipt


@pytest.mark.req("ARCH-18-07")
def test_a_build_reads_its_scope_and_writes_a_dated_version_with_its_receipt(stubbed):
    lines: list[str] = []
    corpus, receipt = _build(progress=lambda i, n, line: lines.append(f"{i}/{n} {line}"))
    v = corpus.version
    assert [s.gene for s in corpus.statements] == ["POSTN"]
    assert (v.built_at, v.stale_after) == ("2026-11-08", "2027-05-07")
    assert v.cost == receipt.text and receipt.calls == 2 and v.study == DEMO_ID
    assert ("tissue_id", "UBERON:0000310") in v.conditions
    assert lines[-1].startswith("1/1 version ") and load(corpus_path(DEMO_ID)) == corpus


def test_a_search_carries_the_uberon_label_and_only_the_reader_matches_the_stated_prose(
        stubbed, monkeypatch):
    from panoscope.data import study as S

    real, seen = S._manifest, []
    monkeypatch.setattr(S, "_manifest", lambda s: {**real(s), "tissue_label": "breast"})
    monkeypatch.setattr(B, "context_for", lambda s: _ctx(
        study=s.id, tissue="human breast cancer", tissue_label="breast"))
    monkeypatch.setattr(B, "retrieve", lambda *a, tissue_terms, **k: seen.append(tissue_terms))
    monkeypatch.setattr(B, "read", lambda *a, tissue_terms, **k: seen.append(tissue_terms))
    _build()
    assert seen == [("breast",), ("breast", "human breast cancer")]


@pytest.mark.req("PLAN-P3.1-01")
def test_resume_keeps_what_is_built_and_a_fresh_build_starts_over(stubbed):
    save(Corpus(queries=(QueryRun("old", "C1", "OLD", "Fibroblasts"),)), corpus_path(DEMO_ID))
    resumed, _ = _build(resume=True)
    assert any(q.gene == "OLD" for q in resumed.queries)
    fresh, _ = _build()
    assert not any(q.gene == "OLD" for q in fresh.queries)


def test_a_fresh_build_keeps_the_version_it_replaces_even_one_nobody_kept_yet(stubbed):
    p = corpus_path(DEMO_ID)
    save(Corpus(queries=(QueryRun("old", "C1", "OLD", "Fibroblasts"),),
                version=CorpusVersion(DEMO_ID, (), (), "stub", "h", built_at="2026-01-01")), p)
    old = load(p)
    _build()
    assert load(p.parent / "versions" / f"{old.version.content_hash}.sqlite") == old


@pytest.mark.req("ARCH-8.1-02")
def test_top_up_writes_a_new_version_and_refuses_without_a_built_corpus(stubbed):
    with pytest.raises(CorpusUnavailable, match="top-up refused"):
        _build(genes=("ACTA2",))
    first, _ = _build()
    topped, _ = _build(genes=("ACTA2",))
    assert topped.version.content_hash != first.version.content_hash
    assert {q.gene for q in topped.queries} >= {"POSTN", "ACTA2"}
    assert topped.statements == first.statements
    assert "retrieve ACTA2" in stubbed and stubbed.count("retrieve POSTN") == 1


def test_no_model_key_refuses_before_any_lookup(stubbed, monkeypatch):
    from panoscope import cli
    from panoscope.agent import loop

    monkeypatch.setattr(loop, "has_model_key", lambda: False)
    with pytest.raises(SystemExit, match="no model key"):
        cli.main(["corpus", "build", "--study", DEMO_ID])
    assert stubbed == [] and not corpus_path(DEMO_ID).exists()


@pytest.mark.req("PLAN-P3.1-01")
@pytest.mark.parametrize("flags, genes", [([], 1), (["--resume"], 0), (["--top-up", "ACTA2", "KRT14"], 2)])
def test_the_command_says_what_a_build_may_cost_before_it_starts(stubbed, monkeypatch, capsys, flags, genes):
    """A build that starts over pays again for what was read before, so that counts too."""
    from panoscope import cli

    _build()                                                    # the stand-in study's one gene has been read
    said = []
    monkeypatch.setattr(B, "build", lambda *a, **kw: said.append(capsys.readouterr().out))
    assert cli.main(["corpus", "build", "--study", DEMO_ID, *flags]) == 0
    assert said == [f"[panoscope] {B.expected(genes, 0)}\n"]


@pytest.mark.parametrize("depth, document", [("both", "harness-design"), ("light", "harness-design"), ("full", "project-plan")])
def test_the_documents_give_the_estimate_that_the_command_prints(depth, document):
    low, high = B.estimate(*B.left(Study.open(DEMO_ID), depth))
    text = (Path(__file__).parents[1] / "docs" / f"{document}.md").read_text(encoding="utf-8")
    assert f"US${low:.0f} to {high:.0f}" in text


def test_the_limit_in_the_readme_is_enough_for_what_its_example_starts():
    """Whole papers come first, so US$10 for everything reads about 7 to 14 of the demo's 293 genes."""
    from panoscope import cli

    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    example = next(x for x in readme.splitlines() if x.startswith("panoscope corpus build"))
    args = cli.build_parser().parse_args(example.split("#")[0].split()[1:])
    assert B.estimate(*B.left(Study.open(DEMO_ID), args.depth))[0] <= args.limit


@pytest.mark.req("CORP-A23")
@pytest.mark.req("ARCH-8.3-01")
def test_the_header_says_not_built_incomplete_current_or_stale():
    assert B.header(DEMO_ID) == B.NOT_BUILT
    p = corpus_path(DEMO_ID)
    save(Corpus(), p)
    assert "was interrupted" in B.header(DEMO_ID) and B.header(DEMO_ID).endswith("cannot settle anything")
    v = CorpusVersion(DEMO_ID, (), (), "stub", "h", built_at="2026-11-08",
                      stale_after="2027-05-07")
    save(Corpus(version=v), p)
    assert B.header(DEMO_ID, date(2027, 5, 6)).endswith("current until 2027-05-07")
    assert B.header(DEMO_ID, date(2027, 5, 7)).endswith("STALE since 2027-05-07")
    assert v.content_hash == CorpusVersion(DEMO_ID, (), (), "stub", "h").content_hash


def test_doctor_reports_each_studys_corpus(capsys):
    from panoscope import cli

    cli.main(["doctor"])
    assert B.NOT_BUILT in capsys.readouterr().out


@pytest.mark.req("ARCH-8.1-01", "ARCH-8.1-02")
def test_scope_is_the_canonical_markers_plus_each_clusters_top_ten():
    import pandas as pd

    from panoscope.reference import view as ref_view

    study = Study.open(DEMO_ID)
    labels = tuple(dict.fromkeys(v["cell_type"] for v in study.unit_labels.values()))
    genes = B.scope(study, labels)
    t = pd.read_csv(study.inputs / "markers_top.csv")
    c1 = t[t.top_cluster == "c1"].sort_values("glm_coef", ascending=False).gene.tolist()
    view = ref_view.for_study(study)
    canon = {g for lab in labels for g in view.canonical(lab)}
    assert canon and canon <= set(genes) and len(genes) == len(set(genes))
    assert set(c1[:10]) <= set(genes) and not (set(c1[10:]) - canon) & set(genes)


@pytest.mark.req("ARCH-11.2-01", "CORP-A3", "PLAN-P3C-01")
def test_a_literature_off_build_is_byte_identical_with_a_corpus_present(tmp_path):
    from panoscope.pipeline import run as pipeline_run

    def tree(root):
        out = {p.relative_to(root).as_posix(): p.read_bytes()
               for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}
        man = json.loads(next(root.rglob("manifest.json")).read_text())
        return out, man["artifacts"]

    pipeline_run.run(DEMO_ID, root=tmp_path / "off")
    save(Corpus(version=CorpusVersion(DEMO_ID, (), (), "stub", "h", built_at="B")),
         corpus_path(DEMO_ID))
    pipeline_run.run(DEMO_ID, root=tmp_path / "on")
    off, on = tree(tmp_path / "off"), tree(tmp_path / "on")
    assert off[0] and off == on


def test_the_review_page_cannot_settle_a_cell_type_until_the_corpus_covers_it():
    from panoscope.ui.review import card_lines

    assert card_lines(DEMO_ID, ("Fibroblasts",)) == [B.NOT_BUILT]
    save(Corpus(version=CorpusVersion(DEMO_ID, (), (), "stub", "h")), corpus_path(DEMO_ID))
    (line,) = card_lines(DEMO_ID, ("Fibroblasts",))         # built, but not for this type
    assert line.startswith("Fibroblasts: ") and "cannot settle" in line


@pytest.mark.req("ARCH-8.3-01", "CORP-B6")
def test_the_export_header_carries_the_corpus_staleness():
    from panoscope.ui import report

    save(Corpus(version=CorpusVersion(DEMO_ID, (), (), "stub", "h", stale_after="2000-01-01")),
         corpus_path(DEMO_ID))
    assert report._provenance(DEMO_ID)["corpus_status"].endswith("STALE since 2000-01-01")


# --------------------------------------------------------------------------- #
# What was paid for is kept, and everybody else reads a finished version
# --------------------------------------------------------------------------- #
class Cut(Stub):
    """The app is closed at the second question."""

    def __call__(self, system, user):
        if self.calls:
            raise KeyboardInterrupt
        return super().__call__(system, user)


def _cut(**kw):
    with pytest.raises(KeyboardInterrupt):
        _build(reader=Cut([MARK]), **kw)


@pytest.mark.req("ARCH-8.3-03")
def test_the_same_command_after_a_stop_does_not_throw_away_what_was_paid_for(stubbed):
    _cut()
    kept = load(corpus_path(DEMO_ID))
    with pytest.raises(CorpusUnavailable, match=r"stopped before its end, and US\$0.00 has been spent.*--resume"):
        _build()
    assert load(corpus_path(DEMO_ID)) == kept and kept.version is None and kept.settings
    corpus, _ = _build(resume=True)
    assert [s.gene for s in corpus.statements] == ["POSTN"] and held(DEMO_ID) == corpus


@pytest.mark.req("ARCH-8.3-02")
def test_while_a_later_collection_is_unfinished_everybody_reads_the_last_finished_one(stubbed):
    first, _ = _build()
    _cut()                                                  # it starts from nothing, and is stopped
    assert held(DEMO_ID) == first and first.statements and not load(corpus_path(DEMO_ID)).statements
    said = B.header(DEMO_ID, TODAY)
    assert first.version.content_hash in said and said.endswith("not in use yet: continue it")
    second, _ = _build(resume=True)
    assert held(DEMO_ID) == second and "not in use yet" not in B.header(DEMO_ID, TODAY)


def _change(path, table="statements"):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"UPDATE {table} SET data = replace(data, 'POSTN', 'POSTM')")


@pytest.mark.req("ARCH-8.3-02")
def test_a_papers_file_that_was_changed_or_damaged_is_never_read_as_the_version_it_names(stubbed):
    first, _ = _build()
    store = corpus_path(DEMO_ID)
    copy = store.parent / "versions" / f"{first.version.content_hash}.sqlite"
    store.write_bytes(b"not a database")
    assert held(DEMO_ID) == first and "is damaged, so this is the newest copy" in B.header(DEMO_ID)
    _change(copy)
    with pytest.raises(CorpusDamaged):
        held(DEMO_ID)
    assert none_held(DEMO_ID) == "The file with this study's papers is damaged"
    from panoscope.ui.review import card_lines

    assert card_lines(DEMO_ID, ("Fibroblasts",)) == [B.header(DEMO_ID)] and "no other copy is kept" in B.header(DEMO_ID)
    with pytest.raises(CorpusDamaged):                      # and no build writes over it
        _build(resume=True)
    assert store.read_bytes() == b"not a database"


@pytest.mark.req("ARCH-8.3-02")
def test_papers_collected_for_another_tissue_are_not_this_studys(stubbed, monkeypatch):
    from panoscope.data import study as S

    first, _ = _build()
    real = S._manifest
    monkeypatch.setattr(S, "_manifest", lambda s: {**real(s), "tissue_id": "UBERON:0002113", "tissue_label": "kidney"})
    why = "The papers held were collected for breast, and this study now says kidney"
    assert none_held(DEMO_ID) == why and why[1:] in B.header(DEMO_ID)
    with pytest.raises(CorpusUnavailable, match="top-up refused: the papers held were collected for breast"):
        _build(genes=("ACTA2",))
    assert B.left(Study.open(DEMO_ID), "both") == (1, 0)    # what was read does not count
    monkeypatch.setattr(B, "context_for", lambda s: _ctx(study=s.id, tissue="kidney", tissue_id="UBERON:0002113"))
    second, _ = _build(resume=True)
    assert stubbed.count("retrieve POSTN") == 2 and none_held(DEMO_ID) == ""
    assert (corpus_path(DEMO_ID).parent / "versions" / f"{first.version.content_hash}.sqlite").is_file()


def test_a_cell_type_that_is_named_later_is_still_to_be_looked_up(stubbed, monkeypatch):
    _build()
    assert B.left(Study.open(DEMO_ID), "both") == (0, 0)
    more = lambda s: _ctx(study=s.id, cell_types=(*_ctx().cell_types, CellTypeEntry("Pericytes", None, (("pericyte", "lab"),))))  # noqa: E731
    monkeypatch.setattr(B, "_context", more)
    assert B.left(Study.open(DEMO_ID), "both") == (1, 0)


@pytest.mark.req("IMPL-6.1-10")
def test_a_kept_version_can_be_taken_into_use_again(stubbed):
    first, _ = _build()
    second, _ = _build(genes=("ACTA2",))
    study = Study.open(DEMO_ID)
    B.use_again(study, first.version.content_hash, TODAY)
    assert held(DEMO_ID) == first
    B.use_again(study, second.version.content_hash, TODAY)  # nothing is lost on the way
    assert held(DEMO_ID) == second
    with pytest.raises(CorpusUnavailable):
        B.use_again(study, "0" * 16, TODAY)
    assert held(DEMO_ID) == second


class Refusing(Stub):
    def __init__(self, code, text):
        super().__init__([MARK])
        self.error = RuntimeError(text)
        self.error.status_code = code

    def __call__(self, system, user):
        self.calls.append("refused")
        raise self.error


@pytest.mark.req("ARCH-8.3-03")
@pytest.mark.parametrize("code, text, why", [
    (401, "invalid x-api-key", "the model key was refused"),
    (400, "Your credit balance is too low", "the account behind the model key has no credit left")])
def test_a_refused_key_or_an_empty_account_ends_the_build_with_the_reason(stubbed, code, text, why):
    lines, reader = [], Refusing(code, text)
    corpus, _ = _build(reader=reader, progress=lambda i, n, line: lines.append(line))
    assert reader.calls == ["refused"]                      # not one refusal for every paper
    assert f"; stopped: {why}" in lines[-1] and text in lines[-1] and lines[-1].endswith("Put that right and resume")
    assert "found but not read" in key_state(corpus, "POSTN", "Fibroblasts").reads_as
    corpus, _ = _build(resume=True)
    assert corpus.statements


def test_a_reading_that_failed_is_counted_and_a_busy_provider_does_not_end_the_build(stubbed):
    lines = []
    _build(reader=Refusing(529, "overloaded"), progress=lambda i, n, line: lines.append(line))
    assert "1 reading(s) failed, and are tried again when you resume" in lines[-1] and "stopped" not in lines[-1]
