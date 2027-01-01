"""The case workflow: the order of one case, run in the background.

    investigate -> coverage -> literature -> challenge -> respond -> ready
         ^------------'  once, when something was left untested

LangGraph keeps the order and remembers the last finished step, so a run survives the app
closing. The case file keeps what was found: a step reads the case, does its work and adds
entries, so a step that runs twice repeats nothing already there. A step never raises for
what a model did; it records what is missing, and the case goes on.

Nothing here decides. Code runs the tests, sets each objection's state from an outcome, and
stops at "ready". The biologist's decision is taken outside this workflow.
"""

from __future__ import annotations

import hashlib
import queue
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from panoscope.agents import answer, briefs
from panoscope.agents.build import claim_checker, run_agent
from panoscope.agents.desk import Desk
from panoscope.agents.evidence import UnknownEvidence
from panoscope.agents.harness import SAYS_NO, Run
from panoscope.agents.models import Guard, Ledger, Models, setting
from panoscope.agents.outputs import AuditFlags, Objections, Reply, Statement
from panoscope.agents.registry import agents
from panoscope.analyses import ANALYSES
from panoscope.cases import view
from panoscope.cases.bench import now, units_of
from panoscope.cases.store import FLOW_VERSION, Case, test_key
from panoscope.corpus.store import evidence_hash, none_held

STEPS = {"investigate": "Proposing explanations and testing them",
         "coverage": "Checking that nothing was left untested",
         "literature": "Reading the study's papers, for and against",
         "challenge": "Asking for the strongest case against the call",
         "respond": "Running the tests the challenge asked for",
         "ready": "Ready for you"}
#: Reaching a limit gives a partial result, so it earns no second round. These do:
SENT_BACK = frozenset({"its answer failed the checks twice", "it kept repeating the same step"})
WENT_ON = SENT_BACK | {"finished", "out of time", "it used all its steps"}


@dataclass
class Work:
    """What one run may use. Made by the session; none of it goes into a checkpoint."""

    case: Case
    desk: Callable[[str], Desk]                       # role -> what that role may see of this case
    models: Models
    guard: Guard
    ledger: Ledger
    emit: Callable[[dict[str, Any]], None]
    stop: threading.Event = field(default_factory=threading.Event)
    inbox: "queue.SimpleQueue[str]" = field(default_factory=queue.SimpleQueue)
    without: frozenset[str] = frozenset()             # parts left out, for the evaluation only

    def run(self, role: str, desk: Desk, brief: str, review: Any = None, **asked: str) -> Run:
        """``asked`` is kept with the start: signing a case, or closing the app, cuts a run short before its record."""
        if not self.models.why_not():
            self.case.append("started", role, {"model": setting(role).model, "prompt": agents()[role].fingerprint[:16], **asked}, now())
        r = run_agent(role, desk, brief, self.models, review=review, guard=self.guard, ledger=self.ledger,
                      stop=self.stop, inbox=self.inbox if role == "investigator" else None)
        self.case.append("run", role, r.record(without=sorted(self.without)), now())
        return r

    def say(self, kind: str, text: str, **more: Any) -> None:
        self.case.append(kind, "code", {"text": text, **more}, now())
        self.emit({"step": kind, "text": text, "about": self.case.subject})

    def begin(self, step: str) -> None:
        if self.case.step != step:
            self.case.append("step", "code", {"name": step}, now())
        self.emit({"step": step, "text": STEPS[step], "about": self.case.subject})


class State(TypedDict):
    explanation: str          # one the biologist raised, or empty
    again: bool               # sent back once already
    ended: str                # how the investigation ended


# ------------------------------------------------------------------------------ the steps
def investigate(state: State, runtime: Runtime[Work]) -> dict[str, Any]:
    w = runtime.context
    w.begin("investigate")
    desk = w.desk("investigator")
    rule = None if "coverage" in w.without else lambda _out: [f"not finished: {x}" for x in w.case.unfinished()]
    r = w.run("investigator", desk, briefs.investigation(desk, state["explanation"]), rule)
    note = r.output.note.strip() if r.finished else ""
    if note and not answer.entry_problem(note, desk.book, units_of(w.case.subject)):
        w.case.append("note", "investigator", {"text": note}, now())
    return {"ended": r.ended}


def coverage(state: State, runtime: Runtime[Work]) -> Command[Literal["investigate", "literature", "ready"]]:
    w = runtime.context
    w.begin("coverage")
    if state["ended"] not in WENT_ON:                 # stopped, no model, or no money: keep what there is
        return Command(goto="ready")
    if w.case.unfinished() and not state["again"] and state["ended"] in SENT_BACK and "coverage" not in w.without:
        return Command(goto="investigate", update={"again": True})
    return Command(goto="literature")


def literature(state: State, runtime: Runtime[Work]) -> None:
    w = runtime.context
    if "literature" not in w.without:
        w.begin("literature")
        look_up(w)


def challenge(state: State, runtime: Runtime[Work]) -> None:
    w = runtime.context
    if "challenge" not in w.without:
        w.begin("challenge")
        raise_objections(w)


def respond(state: State, runtime: Runtime[Work]) -> None:
    w = runtime.context
    if w.case.untested():
        w.begin("respond")
        answer_objections(w)


def ready(state: State, runtime: Runtime[Work]) -> None:
    w = runtime.context
    why = state["ended"] if state["ended"] != "finished" else ""
    for kind, word in (("literature_status", "checked"), ("challenge_status", "challenged")):
        if not w.case.of(kind):
            left_out = kind.split("_")[0] in w.without
            w.say(kind, f"Not {word}: {'left out of this run' if left_out else why or 'the run ended first'}.")
    w.case.append("step", "code", {"name": "ready", "text": view.outcome(w.case), "ended": state["ended"]}, now())
    w.emit({"step": "ready", "text": view.outcome(w.case) + (f" The investigation ended early: {why}." if why else ""),
            "about": w.case.subject})


# ------------------------------------------------------- the specialists, also asked alone
def question_for(case: Case, desk: Desk) -> str:
    """What the Literature Reviewer is asked when nobody asks: about each explanation, and whatever else was left to ask. A case that
    continues a signed one asks what that one left. What these papers were asked before is not asked again. Code writes it, so it
    favours no answer."""
    book, line = desk.book, case.line()
    held = next((c.standing() for c in reversed(line) if c.of("explanation") and c.opened["evidence"] == book.fingerprint), [])
    xs = [x for x in held if not x["technical"]]
    names: dict[str, None] = {}
    for i in [i for x in xs for i in x["evidence"]] or [f.id for f in book.leading(units_of(case.subject), case.analysis, 8)]:
        try:
            names |= dict.fromkeys(book.get(i).names[:1])
        except UnknownEvidence:
            pass
    seen = ", ".join(list(names)[:10])
    ask = [f"For each of these explanations, do published studies support or contradict it, given {seen}? "
           f"In alphabetical order: {'; '.join(sorted(x['name'] for x in xs))}. Judge each on its own." if xs else
           f"What do published studies report about {seen or case.subject}?"]
    ask = list(dict.fromkeys([*ask, *(q.data["question"] for c in line for q in c.of("literature_question"))]))
    had = _searched(case, desk)
    left = [q for q in ask if not any(x.covers(q) for _, x in had)]
    return "\n".join(view.ALSO + q if n else q for n, q in enumerate(left or ask))


def _nothing_found(searches: list[Any]) -> str:
    """What finding nothing means. Literature is thin only when the search for every word ran to its end, and no paper has one."""
    from panoscope.corpus.retrieve import Support

    gaps = list(dict.fromkeys(n for s in searches for n in s.notes))
    if searches and not gaps:
        named = any(s.state is Support.FOUND for s in searches)
        return "Nothing in the collected papers answers this" + (
            ", although some of them mention what was looked for." if named else ". The literature here is thin.")
    why = "; ".join(gaps[:3]) + (f"; and {len(gaps) - 3} more like this" if len(gaps) > 3 else "") or "no search was made"
    return f"Nothing in the collected papers answers this. But {why}, so this cannot settle it either way."


def _same(desk: Desk, *questions: str) -> list[str]:
    """What makes a search the same one: the question, the study's setting and the papers. New papers make it a new question."""
    v = desk.corpus.version                       # a first collection that is still growing has no name yet
    papers = v.known_as if v else evidence_hash(desk.corpus)
    return [_digest(briefs.literature(desk, q) + papers) for q in questions]


def _searched(case: Case, desk: Desk) -> list[tuple[Case, view.Search]]:
    """Every search of these same papers that ran to its end, in all the cases on this question, the latest first."""
    if desk.corpus is None:
        return []
    done = [(c, x) for c in reversed(case.line()) for x in view.searches(c)[0] if x.complete]
    return [cx for cx, same in zip(done, _same(desk, *(x.asked for _, x in done))) if cx[1].end.data.get("of") == same]


def looked_up(case: Case, desk: Desk, question: str) -> str:
    """Which cases hold what these papers say to every line of this. Asking it again only costs money. "" when a line is new."""
    had = _searched(case, desk)
    where = [next((c.id for c, x in had if x.covers(q)), "") for q in view.asks(question)]
    if not all(where):
        return ""
    said = " and ".join("the case" if i == case.id else f"an earlier case, {i}" for i in sorted(set(where), key=lambda i: (i != case.id, i)))
    return f"These papers were already searched for this question. What they say is in {said}."


def look_up(w: Work, question: str = "") -> None:
    """One question to the Literature Reviewer: somebody's, or the case's own. What was found, or why nothing was, goes in the
    case, and is about this question alone."""
    desk = w.desk("literature_reviewer")
    question = question or question_for(w.case, desk)
    if desk.corpus is None:
        why = none_held(desk.study) or "The papers could not be read"
        return w.say("literature_status", f"Not checked: {why[0].lower() + why[1:]}.", question=question)
    from panoscope.corpus.retrieve import coverage

    if said := looked_up(w.case, desk, question):
        if not any(x.covers(question) for x in view.searches(w.case)[0]):             # so a reader of this case knows where to look
            w.say("literature_status", said, question=question)
        return None
    before, [same] = {q.data["id"] for q in w.case.of("quote")}, _same(desk, question)
    desk.quoted = {i: q["stance"] for x in view.searches(w.case)[0] if not x.complete and x.asked == question for i, q in x.quotes.items()}
    papers = desk.corpus.version.known_as if desk.corpus.version else ""
    r = w.run("literature_reviewer", desk, briefs.literature(desk, question), question=question)
    quotes = [q.data for q in w.case.of("quote") if q.data["id"] in desk.quoted]
    n, read = Counter(desk.quoted.values()), len({q["paper"] for q in quotes})
    text = (f"{len(quotes)} checked statement{'s' * (len(quotes) > 1)} from "
            f"{read} paper{'s' * (read > 1)}: {n['for']} for, {n['against']} against, {n['qualifies']} with a condition."
            if quotes else _nothing_found(desk.searches))
    if r.finished:
        gap = r.output.gap.strip()
        text += "" if r.output.looked_for_both_sides else " It did not look for both sides."
        text += (f" Not covered: {gap} {view.NOT_CHECKED}"
                 if gap and not answer.entry_problem(gap, desk.book, units_of(w.case.subject), papers=True) else "")
    else:
        text = f"Not fully checked: {r.ended}. " + (text if quotes else "")
    return w.say("literature_status", text.strip(), of=same, complete=r.finished, question=question, papers=papers,
                 again={i: how for i, how in desk.quoted.items() if i in before},          # already in the case for another question
                 unsearched=[g for g, how in coverage(desk.corpus, desk.sought).items() if not how])


def raise_objections(w: Work) -> None:
    """The Challenger, given the call and its evidence only."""
    a, desk = ANALYSES[w.case.analysis], w.desk("challenger")
    if a.has_label and not any(map(desk.book.supplied, units_of(w.case.subject))):
        return w.say("challenge_status", "Not challenged: there is no call yet.")
    brief = briefs.challenge(desk)
    if _done(w.case, "challenge_status", brief):
        return None
    ctx = answer.Context(desk.book, None if "claim_check" in w.without else claim_checker(w.models, w.guard, w.ledger),
                         analysis=w.case.analysis)
    read = answer.Checked()

    def review(out: Objections) -> list[str]:
        nonlocal read
        read = objection_problems(out, ctx, desk)
        return [f"objection {n + 1}: {why}" if n >= 0 else why for n, why in sorted(read.problems.items())]

    r = w.run("challenger", desk, brief, review)
    out = r.output or r.draft
    if out is None:
        return w.say("challenge_status", f"Not challenged: {r.ended}.")
    kept = [o for n, o in enumerate(out.objections) if n not in read.problems]
    known = {o.data["text"].removesuffix(f" {view.NOT_CHECKED}") for o in w.case.objections()}
    unread = {x.text for x in read.shown if x.note}                   # the Claim Checker could not be reached
    for o in kept:
        if (said := o.text.strip()) not in known:
            tests = [{"test": t["test"], "settings": t["settings"]} for t in desk.requests if t["test"] in o.settled_by]
            w.case.append("objection", "challenger", dict(
                o.model_dump(), text=f"{said} {view.NOT_CHECKED}" if said in unread else said, id=f"o{len(w.case.objections()) + 1}",
                state="open", tests=tests), now())
    lost = len(out.objections) - len(kept)
    text = f"Challenged: {len(kept)} objection{'s' if len(kept) > 1 else ''}." if kept else \
        "Challenged: no material objection." if not lost else "Challenged, but no objection could be shown."
    if lost:
        text += f" {lost} could not be shown, because the evidence did not support the wording."
    return w.say("challenge_status", text, of=_digest(brief), complete=r.finished)


def objection_problems(out: Objections, ctx: answer.Context, desk: Desk) -> answer.Checked:
    """By position; -1 is the output as a whole. An objection is held to the rules of any inference, and what would
    settle it to the wording rules of whatever an agent files in a case."""
    units = list(units_of(desk.subject))
    read = answer.check(Reply(statements=[
        Statement(kind="inference", text=o.text, direction="against", about=units, evidence=o.evidence, premises=[])
        for o in out.objections], position_change=None, next_steps=[]), ctx) if out.objections else answer.Checked()
    bad = read.problems
    for n, o in enumerate(out.objections):
        for said in (o.settled_by, o.withdraw_if):
            for t in desk.requests:                       # a test it asked for is named with its settings, such as a distance
                said = said.replace(t["key"], " ").replace(t["test"], " ")
            if n not in bad and (why := answer.entry_problem(said, ctx.book, supposed=True)):
                bad[n] = why
    if bool(out.objections) == out.no_material_objection:
        bad[-1] = "either give objections, or say there is no material objection"
    for t in desk.requests:
        if not any(t["test"] in o.settled_by for o in out.objections):
            bad[-1] = f"you asked for {t['key']}; name {t['test']} in the settled_by of the objection it would answer"
    return read


def answer_objections(w: Work) -> None:
    """Run each test an objection asked for. The outcome decides whether it stands; nobody argues."""
    bench = w.desk("investigator").bench
    for o in w.case.untested():
        got, ran = [], []
        for t in o.data["tests"]:
            try:
                key = test_key(t["test"], t["settings"])
                if not any(e.data["key"] == key and (e.kind == "test" or e.data["explanation"] == o.data["id"])      # already ran, or was
                           for e in (*w.case.of("test"), *w.case.of("prediction"))):                  # predicted before the app was closed
                    w.case.predict(o.data["id"], t["test"], t["settings"], "supports", "challenger", now())
                e, _ = bench.run(w.case, t["test"], t["settings"], "code")
                got.append(e.data["result"]["outcome"])
                ran.append(e.data["id"])
            except SAYS_NO as err:
                if not bench.book.stands:             # the test waits, and is offered again beside the results as they are now
                    return
                w.case.append("note", "code", {"text": f"{t['test']}, asked for by the challenge, could not run: {err}"}, now())
        state = "stands" if "supports" in got else "answered" if got and set(got) == {"argues_against"} else "open"
        w.case.append("objection", "code", {**o.data, "state": state, "tests": [], "answered_by": ran}, now())
        w.emit({"step": "respond", "text": {"stands": "An objection held up", "answered": "An objection was answered",
                                            "open": "An objection could not be settled"}[state], "about": w.case.subject})


def audit(w: Work) -> None:
    """The Study Auditor looks across every cluster. It flags what does not fit; it changes no call."""
    desk = w.desk("study_auditor")
    desk.flags += [f.data for f in w.case.of("flag")]        # made before the app was closed

    def review(out: AuditFlags) -> list[str]:
        missed = [u for u in desk.book.units if u not in out.considered]
        return [*([f"you did not say you considered {', '.join(missed)}"] if missed else []),
                *(f"{i.cluster}: {why}" for i in out.review_order
                  if (why := "no such cluster" if i.cluster not in desk.book.units
                      else answer.entry_problem(i.why, desk.book, (i.cluster,))))]

    r = w.run("study_auditor", desk, briefs.audit(desk), review)
    n = len(desk.flags)
    text = f"Study check {'finished' if r.finished else 'incomplete: ' + r.ended}. {n} thing{'s' * (n != 1)} flagged."
    w.case.append("step", "code", {"name": "ready", "text": text, "ended": r.ended, "order":
                                   [i.model_dump() for i in r.output.review_order] if r.finished else []}, now())
    w.emit({"step": "ready", "text": text, "about": w.case.subject})


def _digest(brief: str) -> str:
    return hashlib.sha256(brief.encode()).hexdigest()[:16]


def _done(case: Case, kind: str, brief: str) -> bool:
    """Was exactly this already asked, and answered in full? Then asking again only costs money."""
    return any(s.data.get("of") == _digest(brief) and s.data.get("complete") for s in case.of(kind))


# ------------------------------------------------------------------------------ the graph
def build(checkpoints: Path) -> Any:
    g = StateGraph(State, context_schema=Work)
    for step in (investigate, coverage, literature, challenge, respond, ready):
        g.add_node(step.__name__, step)
    g.add_edge(START, "investigate")
    g.add_edge("investigate", "coverage")             # coverage chooses where next
    g.add_edge("literature", "challenge")
    g.add_edge("challenge", "respond")
    g.add_edge("respond", "ready")
    g.add_edge("ready", END)
    checkpoints.parent.mkdir(parents=True, exist_ok=True)
    return g.compile(checkpointer=SqliteSaver(sqlite3.connect(checkpoints, check_same_thread=False)))


def config(case: Case) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{case.id}@{FLOW_VERSION}"}}


def run(graph: Any, w: Work, explanation: str = "", *, resume: bool = False) -> None:
    """Run a case to "ready". ``resume`` continues after the last finished step, if there is one."""
    waiting = resume and graph.get_state(config(w.case)).next
    graph.invoke(None if waiting else State(explanation=explanation, again=False, ended=""), config(w.case),
                 context=w, durability="sync")
