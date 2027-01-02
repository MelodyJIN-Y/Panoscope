"""One turn of the conversation: what the biologist typed in, what may be shown out.

The words typed are stored first, so a failed reply cannot lose them. The Case Lead's draft
passes the four checks in ``answer.py``, with one repair. What still fails is removed with a
visible note. When nothing useful is left, or no model can be reached, code writes the
answer from the evidence and says so.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Sequence

from panoscope.agents import answer, briefs
from panoscope.agents.build import claim_checker, run_agent
from panoscope.agents.outputs import Reply
from panoscope.agents.tools import TOOLS, Refused
from panoscope.agents.words import kinds_in, own_work
from panoscope.cases.bench import now
from panoscope.cases.store import STUDY, Case
from panoscope.cases.view import open_points

if TYPE_CHECKING:
    from panoscope.cases.session import Session

RECENT = 8         # turns given in full; older ones reduce to the biologist's own words
OLDER = 30


def turn(s: "Session", said: str, *, unit: str = "", analysis: str = "marker-analysis", screen: str = "") -> dict[str, Any]:
    """Answer one message. Returns the stored row, which is all the screen needs."""
    rows = list(s.log.rows)
    s.log.add(who="biologist", by=s.by, text=said, unit=unit)
    shows: list[dict[str, Any]] = []
    reading: list[str] = []                   # papers are being read for this answer
    did: list[str] = []                       # so that no reply says "done" when nothing was

    def emit(event: dict[str, Any]) -> None:
        if "show" in event or "revealed" in event:
            shows.append(event)
        if "card" in event or event in shows:
            did.append(event.get("text") or "a draft is on screen for the biologist to confirm; nothing is saved yet")
        s.emit(event)

    def start(what: str, brief: dict[str, Any]) -> str:
        did.append(s.start(what, brief))
        if what == "literature" and did[-1].startswith("Started"):
            reading.append(what)
        return did[-1]

    subject = unit or ("" if analysis == "marker-analysis" else STUDY)       # a cell type is always one cluster's
    case = Case.latest(s.study.id, subject, analysis) if subject else None
    desk = s.desk("case_lead", case, unit=unit, analysis=analysis, said=said, emit=emit)
    desk.start = start
    answers = [r for r in rows if r["who"] == "panoscope"]
    desk.told = " ".join([*(r["text"] for r in rows if r["who"] == "biologist" and r["by"] == s.by), said])     # not a colleague's words
    desk.offered = bool(answers) and (any(n["action"] == "show_label" for n in answers[-1]["next"])
                                      or "supplied" in _text(answers[-1]).lower())
    used = [i for r in answers for x in r["shown"] for i in x["evidence"]]
    ctx = answer.Context(
        desk.book, None if "claim_check" in s.without else claim_checker(s.models, s.guard, s.ledger),
        their_words=(*(r["text"] for r in rows if r["who"] == "biologist"), said), discussed=frozenset(used),
        last_answer=_text(answers[-1]) if answers else "", unit=unit, analysis=analysis, did=did, reading=reading,
        named_types=frozenset(t for x in (case.standing() if case else ()) for t in kinds_in(x["name"], desk.book)))

    checked: list[answer.Checked] = []

    def review(out: Reply) -> list[str]:
        checked.append(answer.check(out, ctx, checked[-1] if checked else None))
        return checked[-1].to_repair

    run, why = None, s.models.why_not()
    if not why:
        run = run_agent("case_lead", desk, briefs.turn(desk, said, screen=screen, before=_before(rows, s.by), used=used,
                                                       running=s.running(), unit=unit),
                        s.models, review=review, guard=s.guard, ledger=s.ledger)
        why = "" if run.finished or checked else run.ended          # what has passed the checks is shown, whatever ended the rest

    still = open_points(desk.case, desk.book) if desk.case else []
    if why or not checked:
        shown, note = answer.written(ctx, said, unit or None, still), f"{answer.WRITTEN}: {why or run.ended}."
    else:
        shown, note = answer.finish(checked[-1], ctx, said, unit or None, still)
    if reading:                                # no model may speak of papers before there is a quote, so code does
        if note.startswith(answer.WRITTEN):
            shown = [x for x in shown if x.kind == "measured"]
        shown = [*shown, answer.Shown("talk", "The papers collected for this study are being read for this. What they say will appear here.")]
    if run and (kind := s.guard.finds(said)):
        note = f"{note} Part of your message was not sent to the AI, because it held {kind}.".strip()

    if not desk.cards and (told := own_work(said)):       # what they know from their own work is never lost to a bare "noted"
        try:
            TOOLS["draft_memory"].fn(desk, claim=told, basis="own_validation", cluster=unit)
        except Refused:
            pass

    out = run.output if run and run.finished else None
    if out and out.position_change and desk.case and not desk.case.signed:
        desk.case.append("note", "case_lead", {"position": out.position_change.model_dump()}, now())
        desk.worked_on[desk.case.id] = desk.case
    for c in desk.worked_on.values() if run else ():      # a reader of the case must see that a model worked on it
        if not c.signed:
            c.append("run", "case_lead", run.record(without=sorted(s.without)), now())
    return s.log.add(who="panoscope", unit=unit, analysis=analysis, shown=[asdict(x) for x in shown], note=note, shows=shows,
                     next=[n.model_dump() for n in checked[-1].steps] if out else [],
                     ended=run.ended if run else why, run=run.record() if run else None, evidence=s.book.fingerprint)


def _text(row: dict[str, Any]) -> str:
    return row.get("text") or " ".join(x["text"] for x in row["shown"])


def _before(rows: Sequence[dict[str, Any]], by: str) -> list[tuple[str, str]]:
    talk = [r for r in rows if r["who"] in ("biologist", "panoscope")]

    def line(r: dict[str, Any], when: str = "") -> tuple[str, str]:
        who = "You" if r["who"] == "panoscope" else "The biologist" if r["by"] == by else "Another biologist"       # never by name
        return f"{who}{when}{' (on ' + r['unit'] + ')' if r['unit'] else ''}", _text(r)
    return [*[line(r, ", earlier") for r in talk[:-RECENT] if r["who"] == "biologist"][-OLDER:],
            *map(line, talk[-RECENT:])]
