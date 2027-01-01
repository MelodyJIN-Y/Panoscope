"""Submitting: an agent's findings, one typed entry at a time. Code checks each and stores it."""

from __future__ import annotations

import hashlib
from typing import Annotated, Any, Literal

from panoscope import tests_library
from panoscope.agents import words as W
from panoscope.agents.answer import entry_problem
from panoscope.agents.desk import Desk
from panoscope.agents.evidence import UnknownEvidence
from panoscope.agents.tools import Refused, say, tool
from panoscope.cases.bench import now, quote_fact, units_of
from panoscope.cases.store import test_key

MAX_EXPLANATIONS = 6


def _resolved(desk: Desk, ids: list[str]) -> list[str]:
    """The IDs as the book writes them. Raises on one that does not exist."""
    return list(dict.fromkeys(desk.book.get(i).id for i in ids))


def _sound(desk: Desk, *texts: str, papers: bool = False) -> None:
    """The rules for a reply hold for what is filed: a reader of the case sees these words as they are."""
    for t in texts:
        if why := entry_problem(t, desk.book, units_of(desk.subject) if desk.subject else (), papers=papers):
            raise Refused(why)


@tool
def propose_explanation(
        desk: Desk,
        name: Annotated[str, say("a few words, such as 'mixed with c6' or a cell type")],
        technical: Annotated[bool, say("true for an artefact, such as bleed, a mixture or one sample")],
        explains: Annotated[str, say("one sentence: what it would account for. No values")],
        evidence: Annotated[list[str], say("IDs of the evidence it would explain")],
) -> str:
    """Put forward one explanation of the result, with the evidence it would explain."""
    if len(desk.case.explanation_ids) >= MAX_EXPLANATIONS:
        raise Refused(f"there are already {MAX_EXPLANATIONS} explanations; test those")
    _sound(desk, name, explains)
    e = desk.case.explain(name, technical, explains.strip(), _resolved(desk, evidence), desk.role, now())
    desk.emit({"step": "explanation", "text": f"Considering: {name}", "about": desk.subject})
    return f"Stored as {e.data['id']}."


@tool
def state_prediction(
        desk: Desk,
        explanation: Annotated[str, say("its ID, such as e1")],
        test: Annotated[str, say("an approved test")],
        settings: Annotated[dict[str, Any], say("the test's settings, such as {'unit': 'c8'}")],
        expects: Annotated[Literal["supports", "argues_against"],
                           say("what the test would say about its doubt if this explanation were true")],
) -> str:
    """State what one explanation expects from a test, before the test runs. Do this for every explanation it bears on.

    If they all expect the same result, the test cannot separate them, and passing it will count for nothing."""
    params = desk.bench.clean(test, settings)
    if test not in {c.id for c in tests_library.for_analysis(desk.analysis)}:
        raise Refused(f"{test} is not approved for {desk.analysis}")
    desk.case.predict(explanation.strip(), test, params, expects, desk.role, now())
    return f"Stored: {explanation} expects {test_key(test, params)} to say {expects.replace('_', ' ')}."


@tool
def note_open_question(
        desk: Desk,
        question: Annotated[str, say("the question, in one sentence")],
        why_open: Annotated[str, say("why it cannot be settled here")],
        settled_by: Annotated[str, say("the measurement or experiment that would settle it")],
        explanations: Annotated[list[str], say("IDs of explanations that cannot be tested because of this")] = [],  # noqa: B006
        tests_not_run: Annotated[list[str], say("predicted tests you will not run, written as test(setting=value)")] = [],  # noqa: B006
        for_papers: Annotated[bool, say("true when published work could answer it")] = False,
) -> str:
    """Record a question the data cannot settle, with the reason and what would settle it."""
    if not why_open.strip() or not settled_by.strip():
        raise Refused("say why it is open and what would settle it")
    _sound(desk, question, why_open, settled_by, papers=for_papers)
    if bad := [x for x in explanations if x not in desk.case.explanation_ids]:
        raise Refused(f"no explanation {', '.join(bad)}")
    d = dict(question=question.strip(), why_open=why_open.strip(), settled_by=settled_by.strip(),
             explanations=explanations, tests_not_run=tests_not_run)
    desk.case.append("open_question", desk.role, d, now())
    if for_papers:
        desk.case.append("literature_question", desk.role, {"question": question.strip()}, now())
    return "Stored." + (" The Literature Reviewer will look at it." if for_papers else "")


@tool
def request_finish(desk: Desk) -> str:
    """Ask to stop. You may stop once every explanation has been tested or has a stated reason why it cannot be."""
    left = desk.case.unfinished()
    if left:
        raise Refused("not yet: " + "; ".join(left))
    desk.may_finish = True
    return "You may finish. Give your final output."


@tool
def submit_quote(
        desk: Desk,
        paper: Annotated[str, say("the paper's ID, as search_corpus gave it")],
        quote: Annotated[str, say("one or two sentences, copied exactly")],
        stance: Annotated[Literal["for", "against", "qualifies"], say("how it bears on the question you were asked")],
        names: Annotated[list[str], say("genes and cell types the quote is about")],
        tissue: Annotated[str, say("the tissue studied, in the paper's own words, or 'unknown'")],
        species: Annotated[str, say("the species studied, in the paper's own words, or 'unknown'")],
        assay: Annotated[str, say("the assay used, in the paper's own words, or 'unknown'")],
) -> str:
    """Submit a quote that answers the question. Code finds it word for word in the paper, or refuses it, and stores the
    whole sentence it stands in."""
    from panoscope.corpus.channels import whole
    from panoscope.corpus.read import DENIAL, _locate

    rec = next(iter(desk.corpus.find(paper)), None) if desk.corpus else None
    if rec is None:
        raise Refused(f"{paper} is not in this study's corpus")
    if paper not in desk.opened:
        raise Refused(f"open {paper} with read_paper before quoting it")
    if rec.retracted:
        raise Refused(f"{paper} has been retracted")
    if len(quote.split()) < 5:
        raise Refused("quote a whole statement, not a few words")
    if len(quote) > 1000:
        raise Refused("quote one or two sentences, not a passage")
    if not (W.genes_in(quote, desk.book) or W.kinds_in(quote, desk.book)):      # an order printed in a paper is no finding
        raise Refused("quote a sentence that names a gene or a cell type")
    at = _locate(rec, quote)
    if at is None:
        raise Refused("those words are not in the paper; copy them exactly")
    section, start = at
    body, end = rec.text(section), start + len(quote)
    a, b = whole(body, start, end)                        # cut short, a sentence can say the opposite
    verbatim = body[a:b].strip()
    if DENIAL.search(f"{body[a:start]} {body[end:b]}"):
        raise Refused(f"part of that sentence is left out, and it denies something. Quote it whole, and judge that: “{verbatim}”")
    said = verbatim.lower()
    if missing := [n for n in names if n.lower().rstrip("s") not in said]:
        raise Refused(f"the quote does not name {', '.join(missing)}")
    where = {f: desk.corpus.setting(rec.uri, f) or (said if _locate(rec, said) else "unknown")        # the paper's words, or none
             for f, said in (("tissue", tissue.strip()), ("species", species.strip()), ("assay", assay.strip()))}
    if had := next((q.data["id"] for q in desk.case.of("quote") if (q.data["paper"], q.data["quote"]) == (paper, verbatim)), ""):
        desk.quoted.setdefault(had, stance)
        return "That quote is already in the case. It counts for this question too."
    d = dict(id="quote:" + hashlib.sha256(f"{desk.case.id}|{paper}|{verbatim}".encode()).hexdigest()[:8], paper=paper, quote=verbatim,
             stance=stance, names=names, **where, read="full_text" if rec.full_text else "abstract", citation=rec.citation,
             label=rec.label)
    desk.book.add(quote_fact(d, units_of(desk.case.subject)))
    desk.case.append("quote", desk.role, d, now())
    desk.quoted[d["id"]] = stance                         # last: a quote that was not stored must not count as found
    desk.emit({"step": "quote", "text": f"Found a statement in {paper}", "about": desk.subject})
    return f"Stored as {d['id']}."


@tool
def flag_conflict(
        desk: Desk,
        clusters: Annotated[list[str], say("the clusters concerned")],
        kind: Annotated[Literal["same_identity", "opposite_use", "uneven_judgement", "follows_neighbours",
                                "missing_type", "rests_on_doubt", "results_disagree"], say("what kind of problem it is")],
        text: Annotated[str, say("the problem in one or two sentences. No values")],
        evidence: Annotated[list[str], say("evidence IDs, at least one from every cluster named")],
) -> str:
    """Flag something that does not fit together across the study. It changes no call."""
    b = desk.book
    for c in clusters:
        b.known(c)
    _sound(desk, text)
    ids = _resolved(desk, evidence)
    seen = {u for i in ids for u in b.get(i).units}
    if bare := [c for c in clusters if c not in seen]:
        raise Refused(f"cite evidence from {', '.join(bare)} too")
    if kind != "missing_type" and not clusters:
        raise Refused("name the clusters concerned")
    if kind == "missing_type" and not any(i.startswith("markers:") for i in ids):
        raise Refused("before calling a cell type missing, cite its reference markers, to show the panel could detect it")
    if any(set(f["clusters"]) == set(clusters) and f["kind"] == kind for f in desk.flags):
        return "That is already flagged."
    desk.flags.append(dict(id=f"f{len(desk.flags) + 1}", clusters=clusters, kind=kind, text=text.strip(), evidence=ids))
    desk.case.append("flag", desk.role, desk.flags[-1], now())         # at once, so that closing the app costs nothing found
    return f"Flagged as f{len(desk.flags)}."


__all__ = ["UnknownEvidence"]
