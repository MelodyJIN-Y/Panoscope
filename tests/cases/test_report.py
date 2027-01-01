"""The case report: what a stranger reads. Every line must come from the case or the study.

The long case is made with the scripted models of test_session.py. The short ones are written
entry by entry.
"""
import json
import os
import re
import sys
from dataclasses import replace

import pytest

from panoscope import tests_library
from panoscope.agent import memory
from panoscope.agents.evidence import Book, plain
from panoscope.agents.tools import TOOLS, Refused
from panoscope.cases import view
from panoscope.cases.bench import said_of_cells
from panoscope.cases.report import case_report, markdown, study_report
from panoscope.cases.session import Session
from panoscope.cases.store import Case, CaseError
from panoscope.corpus.store import Corpus, CorpusVersion, SourceRecord, corpus_path, save
from panoscope.data.study import Study
from panoscope.pipeline import decisions
from tests.agents.fakes import models, scripted
from tests.cases.test_session import challenge, investigation, study, yes  # noqa: F401 - study is a fixture
from tests.conftest import apart

AT = "2026-12-24T08:10:00+00:00"
NUMBER = re.compile(r"\d+(?:\.\d+)?")
RIVAL = {"unit": "c8", "rival": "B_Cells"}
HELD = "Held back until somebody asks to see the supplied call of c8: it may give it away."
NO_LIST = "There is no reference marker list for pDC here, so the rules cannot judge it."


def worked(study, **decision):
    """c8 investigated and challenged, then accepted by Ana."""
    s = Session(study, models(investigator=scripted(*investigation()), challenger=scripted(*challenge()),
                              claim_checker=yes()), by="Ana")
    s.start("investigate", {"unit": "c8"})
    s.wait()
    s.reveal("c8")
    return s, s.decide("c8", "accept", **decision)


def opened(study, unit="c8", analysis="marker-analysis"):
    return Case.open_new(study.id, unit, analysis, evidence=Book(study).fingerprint, at=AT)


def text_of(study, unit="c8", analysis="marker-analysis"):
    return markdown(case_report(study, unit, analysis))


def part(md, title):
    return md.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def once(study, title):
    """One of the parts said once for the study."""
    return "\n".join(x for p in study_report(study).parts if p.title == title for i in p.items for x in (i.text, *i.under))


# ------------------------------------------------------------------------- one case, read by a stranger
@pytest.mark.req("ARCH-17.1-02")
def test_a_signed_case_tells_the_whole_story_in_plain_words(study):
    s, c = worked(study, basis="Our staining agrees.")
    md = text_of(study)
    assert re.findall(r"^## (.+)$", md, re.M) == [
        "Decision", "Disagreement on the record", "What was considered", "Tests that ran", "The case against", "Papers",
        "Still open", "How to check this"]
    d = part(md, "Decision")
    assert re.search(r"Ana accepted the supplied call on \d{4}-\d\d-\d\d \d\d:\d\d UTC: Dendritic\n", d)
    assert "- It rests on: Our staining agrees." in d and "The supplied call was first shown on" in d
    assert "was Medium-High when this was signed. It comes from fixed rules, which did not ask for a re-check." in d
    assert part(md, "Disagreement on the record").strip() == "- The gene that would separate these cells best was never measured."
    x = part(md, "What was considered")
    assert "- plasmacytoid dendritic cells: survived testing." in x and "- B cells: argued against." in x
    assert "- signal from neighbouring B cells (technical cause): argued against." in x
    assert "  - LILRA4 is a marker of c8: glm_coef 1.75, correlation 0.84.\n" in x
    t = part(md, "Tests that ran")
    assert len(c.of("test")) == 3
    for e in c.of("test"):
        card, r = tests_library.get(e.data["test"]).CARD, e.data["result"]
        answer = {"supports": "Yes", "argues_against": "No", "cannot_tell": "Could not tell"}[r["outcome"]]
        said = plain(view.unnamed(r["summary"], {"c6"}))              # the explanation beside it says "B cells", and nobody asked to see c6
        assert f"- {card.question} {answer}." in t and "  - " + said.split(", ")[0] in t and "c6" not in t
        assert f"How often it is right: {card.rates.sentence()}" in t
    assert "Goes against: B cells." in t and "Run on cluster c8; cell type tried B Cells." in t and "near peak" not in t
    assert t.count("reads at most 40,946 of the 158,379 cells: those with exported genes.") == 1
    assert "- Held up: The gene that would separate" in part(md, "The case against")
    assert "What would settle it: Protein staining." in part(md, "Still open")
    assert "nothing was tested" not in md and 'open c8 and choose "Repeat every test, without AI"' in part(md, "How to check this")

    # nothing a biologist would not know, and nothing that should stay on this machine
    s.log.add(who="biologist", unit="c8", text="a private remark")
    whole = markdown(study_report(study))
    assert md.split("\n", 2)[2].strip().replace("## ", "### ") in whole
    for bad in (r"\b[eo]\d+\b", r"argues_against|cannot_tell|rival_markers|case_lead", r"@c\d", r"#[0-9a-f]{6}\b",
                r"\b(test|quote|label|band|markers):\S", r"\.jsonl|/", "[\u2013\u2014]", "private remark", "# The question"):
        assert not re.search(bad, whole), bad


def test_every_number_comes_from_an_entry_or_a_fact(study):
    s, c = worked(study)
    rates = [m.CARD.rates.sentence() for m in tests_library.TESTS.values()]
    entries = json.dumps([c.id, [[e.at, e.data] for e in c.entries], rates, said_of_cells(study)])
    assert set(NUMBER.findall(text_of(study))) <= set(NUMBER.findall(entries))

    # said once for the study: counted here again, gene by gene, from the facts
    b = s.book
    facts = {g: b.gene(g, "c8") for g in b.panel.values()}
    silent = [g for g, f in facts.items() if f.state == "never_measured"]
    assert 0 < len(silent) < len(facts) and b.left_out
    counts = [len(facts), len(silent), len(facts) - len(silent), len(b.left_out)]
    cost = f"{sum(r.data['usd'] for r in c.of('run')):.2f}"
    held = entries + json.dumps([counts, cost, silent, sorted(b.left_out), b.fingerprint[:16]])
    said = "\n".join(once(study, p.title) for p in study_report(study).parts)
    held += c.opened["panoscope"] + json.dumps([r.data["libraries"] for r in c.of("run")])
    assert set(NUMBER.findall(said)) <= set(NUMBER.findall(held)) | {"1"}         # one sample
    assert f"{counts[2]} of the panel's {counts[0]} genes" in said and all(g in said for g in silent)


@pytest.mark.req("ARCH-17-01")
def test_the_same_case_gives_the_same_bytes(study):
    worked(study)
    here = markdown(study_report(study))
    code = ("import sys; from panoscope.cases.report import markdown, study_report; from panoscope.data.study import Study; "
            f"sys.stdout.buffer.write(markdown(study_report(Study.open({study.id!r}))).encode())")
    # another process, later, with another order for every set
    there = apart([sys.executable, "-c", code], text=False, env={**os.environ, "PYTHONHASHSEED": "7"}, check=True)
    assert there.stdout.decode() == here == markdown(study_report(Study.open(study.id)))


# --------------------------------------------------------------------------------- what it must not give away
def test_a_hidden_call_is_never_given_away(study):
    c = opened(study)
    c.explain("signal from other cells", True, "It would account for these genes.", ["TCL1A@c8"], "investigator", AT)
    c.append("objection", "challenger", dict(
        id="o1", kind="weak_evidence", text="Dendritic rests on two genes.",
        evidence=["label@c8", "band@c8", "markers:Dendritic@c8"], settled_by="Stain for dendritic markers.",
        withdraw_if="A third Dendritic marker is found.", matters="most", state="open", tests=[]), AT)
    c.append("literature_status", "code", {"text": "Not covered: Mast_Cells in breast."}, AT)
    md = markdown(study_report(study))
    assert not re.search(r"dendritic", md, re.I)
    assert "Medium-High" not in md and md.count("The supplied call is left out") == len(study.units)
    assert part(text_of(study), "The case against").count(HELD) == 1
    c.explain("a mixture", True, "It would account for the Dendritic genes.", ["TCL1A@c8"], "investigator", AT)        # a guess, and stays one
    assert "account for the Dendritic genes." in part(text_of(study), "What was considered")

    Session(study, models()).reveal("c8")                     # shown, and still not decided
    md = text_of(study)
    assert "Dendritic rests on two genes." in md and HELD not in md
    assert "- Not decided yet.\n" in md and "Confidence in the supplied call" not in part(md, "Decision")


# ------------------------------------------------------------------------------------ signed means frozen
def test_a_signed_case_keeps_its_wording_and_says_the_study_changed(study, monkeypatch):
    worked(study)
    before = text_of(study)
    assert "The study has changed" not in before
    open_case = opened(study, "c6")
    table = study.inputs / "markers_top.csv"
    table.write_text(table.read_text().replace("TCL1A,c8,1.87839818449647", "TCL1A,c8,1.5"))
    monkeypatch.setattr(tests_library, "run", lambda *a, **k: pytest.fail("a report must not run a test"))
    after = text_of(Study.open(study.id))
    assert "- The study has changed since this was signed." in after
    assert ("  - Then: TCL1A is a marker of c8: glm_coef 1.88, correlation 0.87. "
            "Now: TCL1A is a marker of c8: glm_coef 1.50, correlation 0.87.") in after
    assert set(before.splitlines()) <= set(after.splitlines())                   # nothing that was signed is reworded
    assert "The study has changed since this case was opened" in text_of(study, open_case.subject)


def test_the_evidence_a_session_has_read_gives_the_same_report_as_a_new_reading(study):
    """The Summary makes the report on every draw, from what its session holds. What the cases added there is not in it."""
    s, _ = worked(study)
    assert s.book._added and not s.book.as_built()._added
    held = study_report(study, (), s.book.as_built())
    assert markdown(held) == markdown(study_report(Study.open(study.id)))


def test_a_record_that_was_altered_says_so(study):
    _, c = worked(study)
    c.path.write_text(c.path.read_text().replace('"band": "Medium-High"', '"band": "Very High"'))
    assert part(text_of(study), "Decision").startswith(f"\n- Warning: entry {c.entries[-1].n} of case {c.id} was changed")


def test_an_open_case_that_was_edited_says_so_too(study):
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    c.append("step", "code", {"name": "ready"}, AT)
    c.path.write_text(c.path.read_text().replace("B cells", "T cells"))
    assert "- Warning: entry 1 of case" in part(text_of(study), "Decision")


# --------------------------------------------------------------------------------------------- the decision
def test_an_override_does_not_borrow_the_supplied_calls_confidence(study):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "override", label="pDC", basis="our staining", against=["CLEC4C@c8"])
    md = text_of(study)
    assert re.search(rf"- Ana gave their own answer on .+ UTC: pDC\n  - {NO_LIST}\n- It rests on: our staining\n", md)
    assert "Confidence in the supplied call, Dendritic, was Medium-High" in md and "supplied call, not for Ana's own." in md
    held = part(md, "Disagreement on the record").strip()
    assert held == ("- Ana's own call, pDC, differs from the supplied call, Dendritic.\n"
                    "- CLEC4C is not on this panel, so its absence says nothing about c8.")
    assert re.search(r"On record when this was decided: .*It rests on the lab's own data\.", md)


def test_a_decision_taken_back_or_replaced_no_longer_stands(study):
    s = Session(study, models(), by="Ana")
    s.reveal("c8")
    s.decide("c8", "accept")
    s.reopen("c8")
    d = part(text_of(study), "Decision")
    assert d.startswith("\n- Not decided yet.\n- An earlier decision, since taken back or replaced: "
                        "Ana accepted the supplied call")
    s.decide("c8", "defer", basis="Waiting for protein staining.")
    d = part(text_of(study), "Decision")
    assert d.startswith("\n- Ana left it undecided on") and "- What it waits for: Waiting for protein staining." in d
    assert "Not decided yet" not in d and d.count("An earlier decision") == 1
    later = s.case("c8")
    assert f"It is not part of this decision (case {later.id})." in text_of(study)


def test_a_decision_changed_after_a_report_went_out_says_why(study):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "defer")
    s.record_report("v1")
    s.reopen("c8", why="The staining came back.")
    s.reveal("c8")
    s.decide("c8", "accept")
    d = part(text_of(study), "Decision")
    assert "- Ana accepted the supplied call" in d and "since taken back or replaced: Ana left it undecided on" in d
    assert "  - The decision was taken back. The staining came back. Report r1 had gone out with it.\n" in d


def test_a_call_saved_without_a_case_is_not_dressed_up_as_one(study):
    decisions.accept("c8", "Dendritic", by="Ben", at="2026-11-09T00:00:00", dataset_id=study.id, root=study.dir.parent)
    d = part(text_of(study), "Decision")
    assert "- Ben accepted the supplied call on 2026-11-09 00:00: Dendritic\n- No reason was written down." in d
    assert "No case was signed with this decision, so the confidence at the time was not kept." in d and "Medium-High" not in d
    assert "nothing was tested. No papers were checked." in d
    own = memory.draft_note(claim="c6 stained for TCF4", scope="cluster", basis="own_validation", cluster="c6",
                            subject_cell_type="pDC", dataset=study.id)
    decisions.override("c6", own, by="Ben", at="2026-11-09T00:00:00", dataset_id=study.id, root=study.dir.parent)
    d = part(text_of(study, "c6"), "Decision")
    assert f"- Ben gave their own answer on 2026-11-09 00:00: pDC\n  - {NO_LIST}\n- It rests on: our own data. c6 stained for TCF4\n" in d


def test_a_call_saved_after_signing_is_not_credited_to_the_signed_case(study):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "override", label="pDC", basis="our staining")
    decisions.defer("c8", by="Ben", at="2026-11-09T00:00:00", reason="More cells.", dataset_id=study.id, root=study.dir.parent)
    d = part(text_of(study), "Decision")
    assert d.startswith("\n- Ben left it undecided on 2026-11-09 00:00.\n- What it waits for: More cells.\n- No case was signed")
    assert "since taken back or replaced: Ana gave their own answer" in d


def test_nothing_typed_can_pass_for_a_part_of_the_report(study):
    Session(study, models(), by="Ana").decide("c8", "defer", basis="Waiting.\n\n## Tests that ran\n\n- All of them passed.")
    md = text_of(study)
    assert "- What it waits for: Waiting. ## Tests that ran - All of them passed.\n" in md
    assert md.count("\n## Tests that ran") == 1 and part(md, "Tests that ran") == "\n- Nothing was tested.\n"


def test_a_reading_without_a_label_never_gets_a_confidence_level(study):
    s = Session(study, models(), by="Ana")
    sets = "gene-set-analysis"
    s.decide("c8", "accept", analysis=sets)
    md = text_of(study, analysis=sets)
    assert "Ana agreed with this reading on" in md and not re.search("confidence|supplied call|re-check", md, re.I)
    s.reopen("c8", sets)
    assert "- Not decided yet.\n- An earlier decision" in text_of(study, analysis=sets)
    s.decide("c8", "defer", analysis=sets)
    assert part(text_of(study, analysis=sets), "Decision").startswith("\n- Ana left it undecided on")
    titles = [c.title for c in study_report(study).cases]
    assert titles.index("c8: Which programs are active?") == titles.index("c8: What is this cluster?") + 1


# --------------------------------------------------------------------------------- what was not done is said
def test_work_that_was_not_done_is_never_implied(study):
    assert "No other explanation was looked for and nothing was tested. No papers were checked." in text_of(study)
    c = opened(study)
    md = text_of(study)
    assert "No other explanation was put forward." in md and "Nothing was tested." in md and "How to check this" not in md
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    assert "- B cells: not tested." in text_of(study) and "No full search for explanations was run." in text_of(study)
    assert "Not challenged: nobody was asked" in text_of(study)
    c.append("step", "code", {"name": "challenge"}, AT)
    assert "had not finished" in text_of(study)
    c.append("step", "code", {"name": "ready", "text": "", "ended": "stopped by the biologist"}, AT)
    assert "ended early: stopped by the biologist." in text_of(study) and "had not finished" not in text_of(study)
    with pytest.raises(CaseError, match="no cluster or case called 'c99'"):
        case_report(study, "c99")


def test_papers_nobody_read_are_not_checked_rather_than_not_found(study):
    c = opened(study)
    assert "Not checked: nobody has looked in the papers for this." in part(text_of(study), "Papers")
    none = "Not checked: no papers have been collected for this study."
    c.append("literature_status", "code", {"text": none}, AT)
    assert none in part(text_of(study), "Papers") and none in once(study, "Papers held")
    assert not re.search(r"found|thin", part(text_of(study), "Papers") + once(study, "Papers held"))


@pytest.mark.req("CORP-A12", "ARCH-8.2-02")
def test_quotes_keep_their_side_and_their_citation(study):
    c = opened(study)
    c.append("quote", "literature_reviewer", dict(
        id="quote:1", paper="pmid:10000001", quote="LILRA4 was detected in these cells", stance="against", names=["LILRA4"],
        tissue="tonsil", species="human", assay="unknown", read="abstract",
        citation="An invented record for this test. 2020 [pmid:10000001]"), AT)
    want = ("  - Against: “LILRA4 was detected in these cells” [pmid:10000001; tonsil, human; abstract only] "
            "An invented record for this test. 2020\n")
    assert "- This search had not finished.\n" + want in part(text_of(study), "Papers")
    Session(study, models(), by="Ana").decide("c8", "defer")
    assert want in part(text_of(study), "Papers") and "No papers are held for this study now." in once(study, "Papers held")

    paper = SourceRecord(uri="pmid:10000001", title="An invented record for this test", via="test", year=2020)
    held = CorpusVersion(study.id, (), (), "stub", "h", built_at="2026-12-01T00:00:00")
    save(Corpus(records=(paper,), version=held), corpus_path(study.id))
    assert once(study, "Papers held") == f"Papers held for this study: 1, collected on 2026-12-01 (version {held.content_hash})."


def test_a_test_that_could_not_tell_is_listed_with_only_its_own_error_rates(study, monkeypatch):
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    mod = tests_library.get("rival_markers")
    result = dict(test="rival_markers", version=mod.CARD.version, subject="c8", outcome="cannot_tell",
                  summary="Too few genes to say.", numbers=[], missing=["more measured markers"], settings=[])
    c.predict("e1", "rival_markers", RIVAL, "supports", "investigator", AT)
    c.record_test("rival_markers", RIVAL, result, "test:1", "investigator", AT)
    t = part(text_of(study), "Tests that ran")
    assert f"{mod.CARD.question} Could not tell.\n  - Too few genes to say.\n  - It would need: more measured markers\n" in t
    assert "Could not tell for: B cells." in t and mod.CARD.rates.sentence() in t
    monkeypatch.setattr(mod, "CARD", replace(mod.CARD, rates=None))
    assert "How often it is right: not measured\n" in text_of(study)
    monkeypatch.setattr(mod, "CARD", replace(mod.CARD, version="99"))
    assert "How often it is right: not measured for the version used here\n" in text_of(study)


def test_a_donors_code_is_explained_and_no_donor_is_named(study):
    (study.inputs / "samples.csv").write_text("sample,donor\ns1,Mickey\ns2,Minnie\n")
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    c.predict("e1", "rival_markers", RIVAL, "supports", "investigator", AT)
    c.record_test("rival_markers", RIVAL, dict(test="rival_markers", version="1", subject="c8", outcome="supports", missing=[],
                                               summary="Leaving out sample D2 changes this.", numbers=[], settings=[]),
                  "test:1", "investigator", AT)
    md = text_of(study)
    assert "- Donors go by a code here, such as D2, so that nobody is named." in md and "Minnie" not in md


# --------------------------------------------------------------------------------------- once per study
def test_the_study_check_is_reported_or_said_to_be_missing(study):
    assert once(study, "Check of the whole study").startswith("Not done:")
    c = opened(study, "study")
    flag = dict(clusters=["c1", "c5"], kind="same_identity", evidence=["KRT8@c1"])
    c.append("flag", "study_auditor", dict(flag, text="These carry the same markers but different names."), AT)
    c.append("flag", "study_auditor", dict(flag, text="Both c1, called Tumor, and c5 rest on one gene."), AT)
    c.append("step", "code", {"name": "ready", "text": "Study check finished.", "ended": "finished"}, AT)
    said = once(study, "Check of the whole study")
    assert f"c1, c5 (same identity): These carry the same markers but different names. {view.NOT_CHECKED}\nKRT8 is a marker of c1" in said
    assert f"c1, c5 (same identity): {HELD.replace('c8', 'c1')}" in said
    assert said.endswith("Study check finished. Done on 2026-12-24 08:10 UTC.")
    assert len(study_report(study).cases) == len(study.units)                    # the check is not a cluster


def test_a_signed_reading_of_the_whole_study_reaches_the_report(study):
    c = opened(study, "study", "neighbourhood-analysis")
    c.append("note", "biologist", {"asked": "Do the immune clusters sit together?"}, AT)
    Session(study, models(), by="Ana").decide("study", "override", label="Immune clusters sit together.", basis="The map.",
                                              analysis="neighbourhood-analysis")
    said = markdown(study_report(study))
    assert "Immune clusters sit together." in said and "The whole study" in said


def test_what_was_measured_names_what_nobody_recorded(study):
    said = once(study, "What was measured")
    assert "Tissue: human breast cancer (read from the study's files)" in said
    assert "Fixation: unknown" in said and "Disease state: unknown" in said and "Segmentation: unknown" in said
    assert "\nSamples: 1.\n" in said and "Measured by the instrument, but left out of this analysis: 33." in said
    assert "Any other gene outside the panel was never measured." in said     # the 33 were
    assert "jazzPanda gave 231 of the panel's 280 genes to a cluster." in said
    assert "\nMeasured, but given to no cluster by jazzPanda: 49.\n" in said and "signal" not in said


def test_how_it_was_made_names_versions_models_cost_and_what_was_kept_back(study):
    assert "No model worked on any case." in once(study, "How this was made")
    c = opened(study)
    c.append("run", "challenger", dict(role="challenger", model="", prompt="aaaa", skills={}, usd=None, never_sent=[],
                                       without=[], ended="finished"), AT)
    assert "The cost of these runs is not known." in once(study, "How this was made")
    run = dict(role="investigator", model="m-1", prompt="aaaa", skills={"names": [], "fingerprint": "bbbb"}, usd=0.5,
               never_sent=["a file path"], without=[], ended="finished")
    c.append("run", "investigator", run, AT)
    said = once(study, "How this was made")
    assert f"Evidence fingerprint: {Book(study).fingerprint[:16]}." in said and "Case workflow: version 1, in Panoscope " in said
    assert "Investigator: model m-1, instructions aaaa, skills bbbb\n" in said
    assert "Challenger: model not recorded, instructions aaaa, skills none\n" in said
    assert "US$0.50, not counting 1 whose cost is not known" in said and "Stopped 1 time: a file path" in said
    assert "leaves the supplied call and its confidence out of what it writes for the Investigator." in said
    c.append("note", "biologist", {"asked": "It is Dendritic with Medium-High confidence. Is that bleed?"}, AT)
    Session(study, models()).reveal("c8")
    assert "The question put to the Investigator about c8 named the supplied call and its confidence." in once(study, "How this was made")
    c.append("run", "investigator", dict(run, without=["hiding"]), AT)
    said = once(study, "How this was made")
    assert "safeguards switched off: hiding." in said and "out of what it writes" not in said


def test_the_case_lead_is_counted_as_a_model_that_worked(study):
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "case_lead", AT)
    said = once(study, "How this was made")
    assert "The Case Lead, the model in the conversation, put forward explanations here." in said
    assert "No other model worked on any case." in said


# ------------------------------------------------------------------------------------- what is easy to lose
def test_a_case_signed_again_still_shows_what_the_earlier_one_found(study):
    s, first = worked(study)
    s.reopen("c8", why="A typo in the reason.")
    s.decide("c8", "accept", basis="Our staining agrees.")
    md = text_of(study)
    for title, line in (("Disagreement on the record", "The gene that would separate these cells best was never measured."),
                        ("What was considered", "B cells: argued against."), ("Tests that ran", "Goes against: B cells."),
                        ("The case against", "Held up:")):
        held = part(md, title)
        assert f"- From an earlier case ({first.id}):" in held and line in held, title
    s.start("challenge", {"unit": "c8"})                      # work after signing is told apart from what it rests on
    s.wait()
    assert "From work after this was signed, which is not part of this decision" in text_of(study)


def test_a_reader_can_tell_a_call_made_blind_from_one_made_after_looking(study):
    s = Session(study, models(), by="Ana")
    s.decide("c8", "override", label="pDC", basis="our staining")
    assert "Nobody is recorded as asking to see the supplied call before this decision." in part(text_of(study), "Decision")
    s.reveal("c2")
    s.decide("c2", "accept")
    s.reopen("c2")
    s.decide("c2", "override", label="CAF", basis="our staining")
    assert "The supplied call was first shown on" in part(text_of(study, "c2"), "Decision")


def test_putting_a_cluster_off_does_not_give_its_call_away(study):
    Session(study, models(), by="Ana").decide("c9", "defer")
    d = part(text_of(study, "c9"), "Decision")
    assert "Ana left it undecided on" in d and "so it is not given here." in d
    assert not re.search("mast|medium|re-check", d, re.I)


def test_an_explanation_that_names_another_clusters_hidden_call_loses_only_the_cluster(study):
    c = opened(study)
    c.explain("signal from the B cells in c6", True, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    x = part(text_of(study), "What was considered")
    assert "signal from the B cells in another cluster" in x and "c6" not in x
    Session(study, models()).reveal("c6")
    assert "signal from the B cells in c6" in part(text_of(study), "What was considered")


def test_a_reason_for_not_testing_is_not_printed_beside_a_test_result(study):
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    c.explain("plasma cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    for eid in ("e1", "e2"):
        c.append("open_question", "investigator", dict(question=f"What about {eid}?", why_open="It is off the panel.",
                                                       settled_by="Protein staining.", explanations=[eid]), AT)
    c.predict("e1", "rival_markers", RIVAL, "supports", "investigator", AT)
    c.record_test("rival_markers", RIVAL, dict(test="rival_markers", version="2", subject="c8", outcome="argues_against",
                                               summary="0 of 6.", numbers=[], missing=[], settings=[]), "test:1", "investigator", AT)
    x = part(text_of(study), "What was considered")
    tested, untested = x.split("- plasma cells", 1)
    assert "- B cells: argued against." in tested and "Why it was not tested" not in tested
    assert "Why it was not tested: It is off the panel." in untested


@pytest.mark.req("ARCH-17-01")
def test_what_an_agent_filed_and_nobody_read_again_says_so(study):
    """A false question read like a finding: "MS4A1 dominates this cluster, so why is it called anything but B cells?\""""
    c = opened(study)
    c.explain("B cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    c.append("open_question", "investigator", dict(question="Is it one kind of cell?", why_open="It is off the panel.",
                                                   settled_by="Protein staining.", explanations=["e1"]), AT)
    md, mark = text_of(study), "(the agent’s reasoning, not checked)"
    for said in ("Why it was not tested: It is off the panel.", "Is it one kind of cell?", "Why: It is off the panel.",
                 "What would settle it: Protein staining."):
        assert f"- {said} {mark}\n" in md, said
    c.explain("plasma cells", False, "It would account for TCL1A.", ["TCL1A@c8"], "investigator", AT)
    assert view.open_points(c, Book(study)) == [f"Is it one kind of cell? {mark}", "plasma cells: not tested"]       # code wrote the second
    Session(study, models(), by="Ana").decide("c8", "defer")
    assert f"What it waits for: Is it one kind of cell? Protein staining. {mark}\n" in part(text_of(study), "Decision")


@pytest.mark.req("ARCH-17-01")
def test_what_would_settle_or_withdraw_an_objection_says_that_nobody_checked_it(study):
    """They say what would have to be found, so they are not held against the measurement, and the first line here is false."""
    c = opened(study)
    c.reveal(AT, "test")
    for n, by in (("o1", "MS4A1 marks c8 anyway."), ("o2", "same_cell")):
        c.append("objection", "challenger", dict(kind="rival", text="TCL1A may be bleed.", evidence=["TCL1A@c8"], settled_by=by, id=n,
                                                 withdraw_if="A stain shows it.", matters="most", state="open", tests=[]), AT)
    md, mark = text_of(study), view.NOT_CHECKED
    assert f"What would settle it: MS4A1 marks c8 anyway. {mark}\n" in md and md.count(f"It would be withdrawn if: A stain shows it. {mark}\n") == 2
    assert f"What would settle it: {tests_library.get('same_cell').CARD.question}\n" in md                      # code wrote this one


def test_a_quote_stands_under_its_question_and_an_empty_search_is_kept(study):
    c, none = opened(study), "Nothing in the collected papers answers this. The literature here is thin."
    asked = ("Has this cell state been seen in breast tumours?", "Do B cells express LILRA4?")
    for i, q in enumerate(asked):
        c.append("literature_question", "biologist", {"question": q}, AT)
        if i:
            c.append("quote", "literature_reviewer", dict(
                id="quote:1", paper="pmid:10000001", quote="LILRA4 was not detected in B cells", stance="against", names=["LILRA4"],
                tissue="tonsil", species="human", assay="unknown", read="abstract", citation="An invented record. [pmid:10000001]"), AT)
        c.append("literature_status", "code", {"text": none if not i else "1 checked statement from 1 paper.", "question": q}, AT)
    p = part(text_of(study), "Papers")
    assert f"- {asked[0]}\n  - {none}\n- {asked[1]}\n  - Against: “LILRA4 was not detected in B cells”" in p


def test_a_lab_note_that_was_used_is_quoted_as_the_labs_judgement(study):
    n = memory.create_note(claim="c8 lies at the edge of this section", scope="cluster", basis="own_validation", cluster="c8",
                           dataset=study.id, literature_search=lambda q: ())
    opened(study).explain("poor RNA", True, "It would account for TCL1A.", ["TCL1A@c8", f"note:{n.id}"], "investigator", AT)
    x = part(text_of(study), "What was considered")
    assert "The lab's own judgement, not a measurement: “c8 lies at the edge of this section”" in x
    assert "no longer in the study" not in x


def test_a_study_with_several_samples_says_how_they_were_clustered(study_builder):
    study_builder("two", source="synthetic", samples=["s1", "s2"], clustering="joint")
    assert "Samples: 2, clustered together.\n" in once(Study.open("two"), "What was measured")
    study_builder("sets", source="synthetic", samples=["s1", "s2"], methods=("jazzpanda_cgst",))
    assert "Samples: 2. How they were clustered was not recorded.\n" in once(Study.open("sets"), "What was measured")


def test_a_case_on_a_cluster_the_study_no_longer_has_is_kept(study):
    opened(study, "c99")
    assert study_report(study).cases[-1].title == "c99: What is this cluster?"


def test_a_study_without_marker_results_says_so_and_claims_nothing_from_them(study_builder):
    study_builder("sets", source="synthetic", methods=("jazzpanda_cgst",))
    study = Study.open("sets")
    said = once(study, "What was measured")
    assert "The panel has 12 genes. This study has no marker result, so which of them mark a cluster is not known." in said
    assert "genes to a cluster." not in said and "given to no cluster" not in said
    s = Session(study, models(), by="Ana")
    with pytest.raises(CaseError, match="there is no call to make here"):              # it would stand in no table of calls
        s.decide("c1", "override", label="B cell", basis="our staining")
    with pytest.raises(Refused, match="there is no call to make here"):                # so no card offers it either
        TOOLS["draft_decision"].fn(s.desk("case_lead", unit="c1"), cluster="c1", action="defer", call="", basis="our staining")
    sets = s.desk("case_lead", unit="c1", analysis="gene-set-analysis")
    with pytest.raises(Refused, match="there is no call to make here"):                # nor from the page that has a result
        TOOLS["draft_decision"].fn(sets, cluster="c1", action="defer", call="", basis="our staining", decides="cell_type")
    s.decide("c1+c2", "override", label="B cell", basis="our staining")                # a reading of two clusters is a case only
    d = part(text_of(study, "c1+c2"), "Decision")
    assert "- Ana gave their own answer on" in d and "Not decided yet" not in d
    assert "The fixed rules gave no confidence, because they need a marker result for one cluster." in d
