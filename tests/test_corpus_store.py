"""The corpus store v2: SQLite round trip, span binding, ledger, version, per-key states.

All records here are SYNTHETIC ("1000000x" is not a PubMed id); nothing is fetched.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sqlite3

import pytest

from panoscope.corpus.retrieve import Support, coverage, key_state, search
from panoscope.corpus.store import (
    Corpus, CorpusVersion, Disposition, QueryRun, QueryStatus, SourceRecord,
    Statement, UnboundSpan, load, log_hash, save,
)

ABSTRACT = "GENEX is expressed by fibroblasts in human breast tissue samples."
REC = SourceRecord(uri="pmid:10000001", title="A synthesised record", abstract=ABSTRACT,
                   via="FakeConnector", retrieved="2026-11-08",
                   publication_type=("Journal Article",))
SPAN = "GENEX is expressed by fibroblasts"
STMT = Statement(uri=REC.uri, gene="GENEX", cell_type="Fibroblasts", tissue="breast",
                 predicate="expressed_in", stance="supports", span=SPAN, start=0,
                 end=len(SPAN), section="abstract", rung="W0*", written_by="model/route")
RUN = QueryRun(query='"GENEX"[tiab] AND "breast"[tiab] AND "fibroblast"[tiab]',
               channel="C1", gene="GENEX", cell_type="Fibroblasts", total=1, retrieved=1,
               ids=(REC.uri,))
HGNC = QueryRun(query="hgnc symbol GENEX", channel="vocab:hgnc", gene="GENEX",
                total=1, retrieved=1)
CENSUS = QueryRun(query='"GENEX"[tiab] AND ("breast"[tiab])', channel="census",
                  gene="GENEX", total=12)
GATE = QueryRun(query="prefilter gate for GENEX", channel="gate", gene="GENEX")
VERSION = CorpusVersion(study="s1", conditions=(("tissue", "breast"),),
                        reference=(("lab", "abc"),), generator="model/route",
                        query_log_hash=log_hash((RUN,)), built_at="2026-11-08")


@pytest.mark.req("PLAN-P3.4-01")
def test_the_store_round_trips_every_table_through_sqlite(tmp_path):
    c = Corpus(records=(REC,), statements=(STMT,), queries=(CENSUS, RUN),
               ledger=(Disposition(REC.uri, "READ:1:0"),), version=VERSION, built="x")
    assert load(save(c, tmp_path / "corpus.sqlite")) == c


def test_a_corpus_written_before_there_were_two_depths_reads_as_full(tmp_path):
    c = Corpus(records=(REC,), statements=(STMT,))
    p = save(c, tmp_path / "corpus.sqlite")
    with sqlite3.connect(p) as db:
        ((row,),) = db.execute("SELECT data FROM statements").fetchall()
        old = json.loads(row)
        assert old.pop("depth") == "full"
        db.execute("UPDATE statements SET data = ?", (json.dumps(old),))
    assert load(p) == c


def test_a_statement_not_verbatim_at_its_offsets_is_refused():
    with pytest.raises(UnboundSpan):
        Corpus(records=(REC,), statements=(dataclasses.replace(STMT, start=1),))
    with pytest.raises(UnboundSpan):
        Corpus(statements=(STMT,))            # no record held


@pytest.mark.req("SKC-R10-01")
def test_the_ledger_names_every_returned_id_without_a_disposition():
    assert Corpus(records=(REC,), queries=(RUN,)).unclosed == (REC.uri,)
    assert Corpus(queries=(RUN,), ledger=(Disposition(REC.uri, "PREFILTER_NO_ALIAS"),)
                  ).unclosed == ()
    with pytest.raises(ValueError):
        Disposition(REC.uri, "LOOKED_FINE")
    with pytest.raises(ValueError):
        Corpus(ledger=(Disposition("a", "RETRACTED"), Disposition("a", "NON_TISSUE")))


def test_a_partial_retrieval_must_say_truncated_and_a_query_must_be_exact():
    with pytest.raises(ValueError):
        dataclasses.replace(RUN, total=300, retrieved=200)
    dataclasses.replace(RUN, total=300, retrieved=200, status=QueryStatus.TRUNCATED)
    with pytest.raises(ValueError):
        dataclasses.replace(RUN, query='"{GENE}"[tiab]')


def test_built_at_is_outside_the_version_content_hash():
    assert dataclasses.replace(VERSION, built_at="later",
                               genes=(("full", 3),)).content_hash == VERSION.content_hash
    assert dataclasses.replace(VERSION, generator="other").content_hash != VERSION.content_hash


def test_full_text_is_licence_bearing_and_retraction_comes_from_publication_type():
    meta = SourceRecord(uri="pmid:10000002", title="t", via="X")
    assert meta.redistributable and meta.is_real and not meta.retracted
    assert not dataclasses.replace(meta, full_text="body").redistributable
    assert dataclasses.replace(meta, publication_type=("Retracted Publication",)).retracted


@pytest.mark.req("SKC-R6-01")
def test_each_key_resolves_to_one_of_three_states_and_reads_without_novelty():
    built = Corpus(records=(REC,), queries=(CENSUS, RUN), statements=(STMT,))
    found = key_state(built, "GENEX", "Fibroblasts")
    assert found.state is Support.FOUND and found.statements == (STMT,)

    rival = dataclasses.replace(RUN, cell_type="T cells", ids=())
    thin = key_state(Corpus(queries=(HGNC, CENSUS, rival, GATE)), "GENEX", "T cells")
    assert key_state(Corpus(queries=(HGNC, CENSUS, rival, GATE)), "GENEX", "T_Cells").state is thin.state     # one type, two spellings
    assert thin.state is Support.NONE_FOUND and "literature is thin" in thin.reads_as

    failed = dataclasses.replace(CENSUS, status=QueryStatus.FAILED)
    partial = key_state(Corpus(queries=(HGNC, failed, rival, GATE)), "GENEX", "T cells")
    assert partial.state is Support.NOT_BUILT and partial.gaps == ("census failed",)
    assert "incomplete search" in partial.reads_as
    assert not re.search(r"\bthin\b", partial.reads_as)

    cut = dataclasses.replace(rival, total=300, retrieved=200, status=QueryStatus.TRUNCATED)
    assert key_state(Corpus(queries=(HGNC, CENSUS, cut, GATE)), "GENEX", "T cells"
                     ).gaps == ("C1 truncated",)
    assert key_state(Corpus(queries=(rival,)), "GENEX", "T cells"
                     ).gaps == ("vocab:hgnc not run", "census not run", "gate not run")

    unbuilt = key_state(Corpus(queries=(CENSUS,)), "GENEX", "B cells")
    assert unbuilt.state is Support.NOT_BUILT and "cannot settle" in unbuilt.reads_as

    for s in (found, thin, partial, unbuilt):
        assert not re.search(r"novel|not previously reported", s.reads_as, re.I)


def test_a_checkpoint_rewrites_only_what_changed_in_place(tmp_path):
    from panoscope.corpus.channels import _Run

    p = tmp_path / "corpus.sqlite"
    save(Corpus(records=(REC,), queries=(HGNC, CENSUS)), p)
    held = load(p)
    inode, run = p.stat().st_ino, _Run(held, p, 0, "", held)
    run.log(dataclasses.replace(RUN, status=QueryStatus.FAILED, retrieved=0))
    run.log(RUN)                                  # replaces the FAILED row for the request
    run.commit(statements=(STMT,))
    assert p.stat().st_ino == inode               # the file was not rewritten wholesale
    assert load(p) == run.corpus and load(p).queries == (HGNC, CENSUS, RUN)


def test_notes_from_a_corpus_build_of_a_study_in_the_checkout_go_to_the_user_root(
        tmp_path, monkeypatch):
    from panoscope.agent import config as cfg
    from panoscope.data import layout
    from panoscope.pipeline import paths
    from panoscope.pipeline.stages import notes

    monkeypatch.setattr(layout, "user_data_root", lambda: tmp_path)
    repo = layout._package_repo_root() / "data" / "studies"
    written = []
    monkeypatch.setattr(notes, "_save", lambda path, got: written.append(path))  # never data/
    monkeypatch.setattr(notes, "_corpus", lambda ds: Corpus())
    notes.run_celltype_notes(cfg.DATASET_ID, repo)
    assert written and all(tmp_path in w.parents for w in written)
    committed = paths.notes_json(cfg.DATASET_ID, "gene_notes.json", repo)
    assert repo in committed.parents                         # no user copy yet: read the repo's
    mine = paths.notes_json(cfg.DATASET_ID, "gene_notes.json", repo, write=True)
    mine.parent.mkdir(parents=True)
    mine.write_text("{}")
    assert paths.notes_json(cfg.DATASET_ID, "gene_notes.json", repo) == mine
    assert paths.notes_json("s", "gene_notes.json", tmp_path / "other").parent == \
        tmp_path / "other" / "s" / "interp"                  # outside the checkout: unchanged


def test_a_paper_is_found_by_what_was_read_in_it_under_any_name_of_the_gene():
    """KRT14 stands only in the full text, and KARS is what an older panel calls KARS1. Neither is thin literature."""
    body = "K14 marks basal cells. Lysyl-tRNA synthetase was high in basal cells."
    paper = SourceRecord(uri="pmid:10000003", title="The epithelium", abstract="Breast samples were profiled.", full_text=body,
                         via="FakeConnector", open_access=True)
    other = SourceRecord(uri="pmid:10000004", title="KRT14 in skin", abstract="KRT14 and KRT14.", via="FakeConnector")

    def said(gene, span):
        a = body.index(span)
        return Statement(uri=paper.uri, gene=gene, cell_type="Myoepithelial", tissue="breast", predicate="MARKS", stance="supports",
                         span=span, start=a, end=a + len(span), section="full_text")
    rows = [QueryRun(f"{ch} {g}", ch, g, cell, total=n, retrieved=n, ids=(paper.uri,) * n) for g in ("KRT14", "KARS") for ch, cell, n in (
        ("vocab:hgnc", "", 0), ("census", "", 0), ("C1", "Myoepithelial", 1), ("gate", "", 1), ("read", "", 1))]
    held = Corpus(records=(other, paper), queries=tuple(rows), statements=(
        said("KRT14", "K14 marks basal cells."), said("KARS", "Lysyl-tRNA synthetase was high in basal cells.")))
    for asked in (["KRT14"], ["KARS"], ["KARS1"]):
        got = search(held, asked).value
        assert got.state is Support.FOUND and got.hits[0].record is paper, asked       # what was read in it comes first
        assert key_state(held, asked[0], "Myoepithelial").state is Support.FOUND and coverage(held, asked)[asked[0]] == "full"
    assert "never searched for" in search(held, ["KRT5"]).value.reads_as


def test_a_checkpoint_leaves_the_file_as_a_whole_save_would(tmp_path):
    """Rows change in place, leave, and come, in every mix; the file is read back in the same order each time."""
    import random

    from panoscope.corpus.channels import _Run

    dice, n = random.Random(7), 0
    p = tmp_path / "corpus.sqlite"
    save(Corpus(), p)
    run = _Run(load(p), p, 0, "", load(p))
    for _ in range(120):
        rows = list(run.corpus.ledger)
        for i in dice.sample(range(len(rows)), min(len(rows), dice.choice((0, 1, 2, 9)))):
            rows[i] = Disposition(rows[i].id, f"READ:{dice.randrange(99)}:0")
        for i in sorted(dice.sample(range(len(rows)), min(len(rows), dice.choice((0, 0, 1, 5)))), reverse=True):
            del rows[i]
        for _ in range(dice.choice((0, 1, 7))):
            n += 1
            rows.append(Disposition(f"pmid:{n}", "RETRACTED"))
        run.commit(ledger=tuple(rows))
        assert load(p) == run.corpus
