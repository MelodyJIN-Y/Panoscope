"""Notes stage: the confident-floor guard on the deterministic fallback.

The adversarial review confirmed a grounding-floor violation: when the model's
prose is unusable and the note falls back to a deterministic clause, the note
must NOT keep the model's top search citation. Stapling a real PMID onto a
fallback clause the paper does not support is a mismatched citation — worse than
none, per the project's core principle. ``_resolve_note`` is the single point
that both note-builders (cell-type and per-gene) route through; these tests pin
its behavior so the violation cannot regress.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from panoscope.pipeline.stages.notes import (
    _balance_parens,
    _fallback_summary,
    _looks_meta,
    _resolve_note,
    _shorten,
)


def _cite(pmid: str = "12345", abstract: str = ""):
    return SimpleNamespace(pmid=pmid, title="A real paper", authors="Doe J", year=2021, abstract=abstract)


def test_first_person_process_prose_is_meta_not_a_finding():
    """The model narrating what it is about to do is never a note.

    All five of these were written into the committed pathway notes and two
    reached the exported document, where "Let me try one more targeted search."
    appeared as the cited biology of an enriched program with a PMID attached --
    on a sentence that says the papers do not support the claim.
    """
    for prose in (
        "I'll look up the literature on hypoxia in myoepithelial cells.",
        "Let me try one more targeted search.",
        "None of the resolved papers directly support a claim about this program.",
        "The fetched paper is about ROS, not directly about allograft rejection.",
        "I will search more specifically.",
    ):
        assert _looks_meta(prose), f"process prose accepted as a finding: {prose!r}"

    # ...and the guard stays narrow: a real negative finding is not meta.
    for finding in (
        "None of the driving genes are canonical myoepithelial markers.",
        "The Angiogenesis signal here is driven by stromal genes, not endothelial.",
    ):
        assert not _looks_meta(finding), f"a true finding was rejected: {finding!r}"


def test_no_committed_note_reads_as_process_prose():
    """The artifact, not just the guard. ``_looks_meta`` existed and these got in.

    The notes stage is a LIVE pass; it cannot be re-run offline, so a note that
    slips through is frozen into a committed artifact and exported from there.
    This reads the files a reviewer actually gets.
    """
    import json

    from panoscope.agent import config as cfg
    from panoscope.data.study import Study

    study = Study.open(cfg.BUNDLED_DEMO_ID)
    read = {f: json.loads((study.interp / f"{f}_notes.json").read_text()) for f in ("gene", "pathway", "celltype")}
    every = [(f"{f} {c} {n.get('gene') or n.get('gene_set') or ''}", n) for f, by in read.items() for c, d in by.items()
             for n in ([d] if f == "celltype" else d.values())]
    assert len(every) > 280
    assert not (bad := [f"{i}: {n['summary']!r}" for i, n in every if _looks_meta(n["summary"])]), (
        "committed notes carry model meta-commentary, which the export renders as cited biology:\n  " + "\n  ".join(bad))
    # A paper stands under a sentence with the passage that carries it, word for word, and with its own title and year.
    assert not [i for i, n in every if n["pmid"] and not (len(n["citation"]["quote"].split()) >= 4 and n["citation"]["title"]
                                                          and n["citation"]["year"] > 1900 and n["citation"]["pmid"] == n["pmid"])]
    assert not [i for i, n in every if not n["pmid"] and n["citation"]]


def test_keeps_citation_when_model_text_survives():
    summary, pmid, citation, used_fb = _resolve_note(
        "KRT7 is a luminal epithelial keratin marking glandular identity.",
        _cite("33416175"),
        "fallback clause",
    )
    assert not used_fb
    assert summary.startswith("KRT7")
    assert pmid == "33416175"
    assert citation["pmid"] == "33416175"


def test_drops_citation_on_meta_fallback():
    # Meta-commentary about the citation choice -> deterministic fallback -> the
    # real-but-unrelated PMID must be dropped, not stapled to the fallback clause.
    fb = _fallback_summary("Stromal", ["LUM", "POSTN", "DCN"])
    summary, pmid, citation, used_fb = _resolve_note(
        "Neither paper is a strong fit; this citation resolves cleanly but is off-topic.",
        _cite("999"),
        fb,
    )
    assert used_fb
    assert summary == fb
    assert pmid is None
    assert citation is None


def test_drops_citation_on_empty_text():
    summary, pmid, citation, used_fb = _resolve_note("", _cite("111"), "Fallback.")
    assert used_fb and pmid is None and citation is None and summary == "Fallback."


def test_no_model_citation_is_fine():
    summary, pmid, citation, used_fb = _resolve_note(
        "EPCAM is an epithelial adhesion molecule marking carcinoma identity.",
        None,
        "fallback",
    )
    assert not used_fb and pmid is None and citation is None and summary.startswith("EPCAM")


def test_shorten_drops_dangling_paren():
    # The word cap can slice mid-parenthetical; the summary must not end on '('.
    out = _shorten(
        "Tissue-resident immune cells that store and release proteases (CPA3 is a "
        "mast-cell carboxypeptidase highly specific to this lineage)."
    )
    assert "(" not in out and out.endswith(".")
    assert out == "Tissue-resident immune cells that store and release proteases."


def test_balance_parens_leaves_matched_text_untouched():
    assert _balance_parens("expressing LYZ (an antimicrobial enzyme)") == (
        "expressing LYZ (an antimicrobial enzyme)"
    )
    assert _balance_parens("proteases (CPA3") == "proteases"


def test_looks_meta_catches_review_examples():
    assert _looks_meta("Neither paper is a strong fit for stromal identity.")
    assert _looks_meta("The PubMed connector is returning no hits.")
    assert not _looks_meta("LUM is a small leucine-rich proteoglycan in stroma.")


def test_manifest_cell_count_reads_the_built_tree():
    """n_cells in the manifest comes from the tree the run just built.

    Replaces a test for pipeline_run._read_tree_frame, a private workaround that
    existed only because agent.data froze its paths at import -- to the legacy
    location, before collect_viz moved the frames -- causing two confirmed
    first-run manifest bugs. The readers now resolve against the current study at
    call time, so the pipeline scopes itself to the tree it is writing and reads
    through the normal loader. What matters is the invariant, not the helper.
    """
    import json

    from panoscope.agent import config as cfg, data

    manifest = json.loads(
        (cfg.DATA_DIR_PATH / "studies" / cfg.BUNDLED_DEMO_ID / "manifest.json").read_text()
    )
    assert manifest["n_cells"] == len(data.load_cells())


@pytest.mark.req("SKM-O4-01", "SKE-O-01")
def test_a_note_restating_a_number_score_or_q_is_refused():
    """marker Output 4 / enrichment Outputs: no jazzPanda number, score or q restated.
    Such prose falls back, and its citation goes with it."""
    for prose, sentences in (
        ("ERBB2 marks HER2-amplified tumour cells here (glm 21.4).", 1),
        ("ERBB2 is a tumour marker with coefficient 21.40 in this cluster.", 1),
        ("Hypoxia response in tumour cells, q = 0.003. It reflects low oxygen.", 2),
        ("Interferon signalling in T cells with NES: 2 across the set.", 2),
        ("Angiogenesis program; its q-value marks it as strong.", 2),
    ):
        summary, pmid, citation, used_fb = _resolve_note(
            prose, _cite("33416175"), "Fallback.", max_sentences=sentences)
        assert used_fb and summary == "Fallback." and pmid is None and citation is None, prose
    # Narrow: gene names carrying digits are biology, not statistics.
    summary, pmid, _, used_fb = _resolve_note(
        "CD8A and p53 signalling mark cytotoxic T cells.", _cite("33416175"), "Fallback.")
    assert not used_fb and pmid == "33416175" and summary.startswith("CD8A")


@pytest.mark.req("SKM-O4-01", "SKE-O-01")
def test_a_note_never_carries_an_em_or_en_dash():
    for prose in ("KRT7 — a luminal keratin — marks glandular epithelium.",
                  "KRT7 – a luminal keratin – marks glandular epithelium."):
        summary, pmid, _, used_fb = _resolve_note(prose, _cite("1"), "Fallback.")
        assert not used_fb and pmid == "1"
        assert "—" not in summary and "–" not in summary and summary.startswith("KRT7")


@pytest.mark.req("SKE-S3-01")
def test_a_pathway_note_that_reinforces_the_call_falls_back(tmp_path, monkeypatch):
    """enrichment Step 3: concordant never 'reinforces' the call. In a new note (the pathway stage, model faked at its
    boundary) such prose falls back. A marker note is not a program: its biology may say a gene reinforces tissue and
    keep its citation."""
    from panoscope.pipeline.stages import notes as N

    asked = []
    prose = "KIT is concordant with mast cell identity, reinforcing the c9 call."
    monkeypatch.setattr(N.agent_loop, "chat", lambda q, **k: asked.append(q) or SimpleNamespace(
        text=prose + " PMID:1", citations=[_cite("1", "KIT and CXCR4 in mast cells")], verify=False))
    written = [n for sets in N.run_pathway_notes(root=tmp_path).values() for n in sets.values()]
    assert written, "the demo surfaces programs; nothing was generated"
    for n in written:
        assert "reinforc" not in n["summary"] and n["pmid"] is None and n["citation"] is None
    assert any("In tension with Mast Cells: the reference markers that drive it are those of other cell types" in q for q in asked)
    marker = "POSTN encodes a matrix protein that reinforces connective tissue architecture."
    summary, pmid, _, used_fb = _resolve_note(marker, _cite("1"), "Fallback.")
    assert not used_fb and pmid == "1" and summary == marker


@pytest.mark.req("SKE-S3-01")
def test_a_pathway_note_never_contradicts_its_row():
    """Whether a program fits the call is decided by code, by whose reference markers drive it. A note that says otherwise is
    corrected both when it is written and when it is read, because notes are kept and the rows are calculated anew."""
    from panoscope.pipeline.stages.notes import checked
    from panoscope.types.measured import MeasuredState

    row = SimpleNamespace(gene_set="HALLMARK_UV_RESPONSE_DN", leading_edge=("CAV1", "KIT"), measured_state=MeasuredState.OBSERVED)
    note = {"cell_type": "Mast_Cells", "leading_edge": ["CAV1", "KIT"], "pmid": "1", "citation": {"pmid": "1"}}

    def shown(said, stands="coherent", **changed):
        return checked({**note, "summary": said, **changed}, row, stands)

    plain = {**note, "summary": "KIT sustains mast cell survival."}
    assert checked(plain, row, "coherent") is plain
    assert shown("KIT sustains mast cells. It is concordant with the cell type.") == {**plain, "summary": "KIT sustains mast cells."}
    own = {**note, "summary": "UV response down program in Mast Cells; driving genes CAV1, KIT.", "pmid": None, "citation": None}
    assert shown("KIT is concordant with mast cells, reinforcing the call.") == own
    assert shown("A program concordant with mast cells.") == own                                  # nothing is left of it
    assert shown("CXCR4 and KIT drive it.", leading_edge=["CXCR4", "KIT"]) == {**own, "leading_edge": ["CXCR4", "KIT"]}
    assert shown("KIT sustains mast cell survival.", "in tension") == own                         # silent about the tension
    kept = "KIT marks progenitors, not mast cells alone, so this may reflect infiltration."
    assert shown(kept, "in tension")["summary"] == kept
    row.measured_state = MeasuredState.TESTED_ABSENT
    assert checked(plain, row, "not comparable") == {}


@pytest.mark.req("CLAUDE-HR-03")
def test_a_note_cites_the_paper_that_its_answer_names_never_the_first_hit():
    """The first hit of a search used to be stapled to the note, whichever paper the answer cited. The paper must be one that
    this run looked up, and its title or abstract must name the subject."""
    from panoscope.agent import config as cfg
    from panoscope.agents.evidence import Book
    from panoscope.agents.words import genes_in
    from panoscope.pipeline.stages.notes import _cited

    book = Book(cfg.current_study())
    found = [_cite("1", "Melanophilin in pigment cells"), _cite("2", "HER2 in breast cancer"), _cite("3")]

    def cited(said):
        got = _cited(SimpleNamespace(text=said, citations=found), lambda text: "ERBB2" in genes_in(text, book).values())
        return got and got.pmid

    assert cited("ERBB2 is a receptor (PMID:2).") == "2" and cited("ERBB2 is a receptor. PMID: 2") == "2"
    assert cited("ERBB2 is a receptor.") is None                    # it names no paper
    assert cited("ERBB2 is a receptor. PMID:1") is None             # about another gene
    assert cited("ERBB2 is a receptor. PMID:3") is None             # nobody read what it says
    assert cited("ERBB2 is a receptor. PMID:4") is None             # never looked up


def test_a_note_that_is_cut_says_so_and_a_range_stays_a_range():
    long = "CCL5 is a T cell-secreted chemokine that recruits and retains effector T cells at sites of chronic inflammation and in tumours"
    assert _shorten(long) == "CCL5 is a T cell-secreted chemokine that recruits and retains effector T cells at sites of…"
    assert _shorten("AR is found in 60\u201380% of breast tumours, by staining.") == "AR is found in 60-80% of breast tumours, by staining."
    summary, pmid, citation, used_fb = _resolve_note("The literature on ITM2C is thin.", _cite("1"), "Fallback.")
    assert summary == "The literature on ITM2C is thin." and pmid is None and citation is None and not used_fb
