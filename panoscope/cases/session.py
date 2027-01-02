"""A study open for work. The app, the command line and the evaluation all come through here.

It gives each agent its desk, runs long work in the background, and keeps the conversation.
It is also the only place a decision or a note is saved, always because a person confirmed it.
"""

from __future__ import annotations

import queue
import threading
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from panoscope.agent import config as cfg
from panoscope.agents import lead
from panoscope.agents.desk import Desk
from panoscope.agents.evidence import Book, plain
from panoscope.agents.models import Guard, Ledger, Models, NoModel
from panoscope.agents.words import about, genes_in
from panoscope.analyses import ANALYSES
from panoscope.cases import flow, view
from panoscope.cases.bench import Bench, freeze, now, restore_quotes, units_of, verdict_of
from panoscope.cases.store import ONE_WRITER, OVERTAKEN, STUDY, Case, CaseError, Entry, cases_dir
from panoscope.cases.view import NOT_CHECKED, TAKEN_BACK, calls_now, hidden_now
from panoscope.data import files
from panoscope.data.study import Study

AT_ONCE = 3                 # cases running side by side
_DECIDING = threading.RLock()       # ponytail: one decision at a time in this process; two copies of the app are not kept apart
MARKERS = "marker-analysis"
#: What an evaluation may leave out, one at a time (docs/project-plan.md §12).
QUOTES = 6                  # shown in the conversation; the case holds them all
PARTS = frozenset({"challenge", "literature", "coverage", "claim_check", "hiding", "predictions"})


class Log:
    """The study's conversation: append-only, and it stays on this machine."""

    def __init__(self, path: Path) -> None:
        self.path, self._lock, self._size = path, threading.RLock(), -1
        self._rows: list[dict[str, Any]] = []

    @property
    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            size = self.path.stat().st_size if self.path.is_file() else 0
            if size != self._size:
                self._rows, self._size = files.rows(self.path), size
            return self._rows

    def add(self, **row: Any) -> dict[str, Any]:
        with self._lock:
            files.add_row(self.path, {"n": len(self.rows), "at": now(), **row})
            return self.rows[-1]                      # as it will be read back


def _cut_off(case: Case) -> Entry | None:
    """The last run of an agent in this case that began and never ended, when nobody has put its question again since, alone or along
    with others. Putting it when no papers are held counts: then there is nothing to continue."""
    def asked(e: Entry) -> set[str]:
        return set(view.asks(e.data.get("question") or ""))

    def again(e: Entry) -> bool:
        return any(asked(e) <= asked(x) for x in case.entries if x.n > e.n and (
            (x.kind, x.by) == ("started", e.by) or (x.kind, e.by) == ("literature_status", "literature_reviewer")))
    return next((e for e in reversed(case.cut_short()) if not again(e)), None)


@dataclass
class Job:
    """One piece of background work."""

    what: str                                         # investigate, literature, challenge or audit
    case: Case
    stop: threading.Event = field(default_factory=threading.Event)
    inbox: "queue.SimpleQueue[str]" = field(default_factory=queue.SimpleQueue)
    log: list[dict[str, Any]] = field(default_factory=list)          # one line per step, oldest first
    state: str = "waiting"                            # waiting, running, done or failed
    why: str = ""
    over: threading.Event = field(default_factory=threading.Event)

    @property
    def active(self) -> bool:
        return self.state in ("waiting", "running")


#: The work on each study: its jobs, whose turn it is on a case, how many may run at once, whose turn it is to be answered, and the
#: questions that wait for an answer. A session is made again when the study's results change, and what is running then must stay in
#: sight, be stoppable, and not be started twice.
_WORK: dict[Path, tuple[list[Job], dict[str, threading.Lock], threading.Semaphore, threading.Lock, list[str]]] = {}


class Session:
    def __init__(self, study: Study, models: Models | None = None, *, by: str = "", without: Iterable[str] = ()) -> None:
        if odd := set(without) - PARTS:
            raise ValueError(f"cannot leave out {', '.join(sorted(odd))}; only {', '.join(sorted(PARTS))}")
        self.study, self.by, self.without = study, by or cfg.actor(), frozenset(without)
        self.models = models or Models()
        self.book = Book(study, kept=True)            # sees everything; every agent gets a reader of it
        self.bench = Bench(study, self.book)
        folder = cases_dir(study.id)
        self.ledger, self.log = Ledger(folder / "spend.jsonl"), Log(folder / "conversation.jsonl")
        self.reports = Log(folder / "reports.jsonl")  # which version went out, when, and by whom
        self.read = Log(folder / "notes_read.jsonl")  # lab notes a page has shown, and when
        for held in (self.log, self.reports, self.read):
            held.rows                                 # a damaged file is said now, not after a decision was saved
        self.jobs, self._one_at_a_time, self._slots, self._talk, self._asked = _WORK.setdefault(
            folder, ([], defaultdict(threading.Lock), threading.Semaphore(AT_ONCE), threading.Lock(), []))
        self.events: list[dict[str, Any]] = []        # what happened, for whoever is watching
        self._reply: threading.Thread | None = None
        self._held: dict[str, int] = {}
        self.book.look_again = self._look_again
        self._look_again()

    def _look_again(self) -> bool:
        """Earlier results stay citable, and so does what another session of this study has found since. Was there anything new?"""
        code = self.book.fingerprint                  # first, as part of it is read from the files as they are now
        cases = [c for c in Case.all(self.study.id) if c.opened.get("evidence") == code]
        held = {c.id: len(c.entries) for c in cases}
        if held == self._held:
            return False
        for c in cases:
            self.bench.restore(c)
            restore_quotes(c, self.book)
        self._held = held                             # last: another thread that looks meanwhile reads them too
        return True

    @cached_property
    def graph(self) -> Any:
        return flow.build(cases_dir(self.study.id) / "runs.sqlite")

    @cached_property
    def guard(self) -> Guard:
        return Guard.for_study(self.study, [t for t in (self.bench.cells, *self.bench._groups()) if t is not None])

    @property
    def corpus(self) -> Any:
        from panoscope.corpus.store import CorpusUnavailable, held
        try:
            return held(self.study)
        except CorpusUnavailable:
            return None

    # --------------------------------------------------------------- what each role may see
    def desk(self, role: str, case: Case | None = None, *, unit: str = "", analysis: str = MARKERS, said: str = "",
             emit: Callable[[dict[str, Any]], None] | None = None) -> Desk:
        subject = case.subject if case else unit
        mine = set(units_of(subject))
        unseen = hidden_now(self.study)
        hidden = {"case_lead": unseen,                        # not to anchor the biologist
                  "investigator": mine,                       # never told the call it is testing
                  "challenger": unseen - mine,                # told the call, but not how sure anyone is
                  "literature_reviewer": set(self.book.units),
                  "study_auditor": set()}[role]
        if "hiding" in self.without:
            hidden = set()
        return Desk(role, self.study, self.book.for_reader(hidden, bands=role != "challenger"), self.bench,
                    case.analysis if case else analysis, "" if subject == STUDY else subject, case,
                    corpus=self.corpus if role == "literature_reviewer" else None,
                    start=self.start if role == "case_lead" else None, emit=emit or self.emit, said=said, without=self.without)

    def emit(self, event: dict[str, Any]) -> None:
        """One line for the person watching. A card is kept the moment it is made."""
        if "card" in event:
            event = self.log.add(who="card", id=f"card{sum(r['who'] == 'card' for r in self.log.rows) + 1}", **event)
        self.events.append({"at": now(), **event})

    # --------------------------------------------------------------------- the conversation
    def say(self, text: str, *, unit: str = "", analysis: str = MARKERS, screen: str = "") -> dict[str, Any]:
        if not text.strip():
            raise ValueError("nothing was typed")
        with self._talk:                              # one answer at a time
            return lead.turn(self, text.strip(), unit=unit, analysis=analysis, screen=screen)

    def ask(self, text: str, *, unit: str = "", **where: str) -> None:
        """:meth:`say`, without making the screen wait. The reply is in the log when ``asking`` empties."""
        def go() -> None:
            try:
                with cfg.use_study(self.study):
                    self.say(text, unit=unit, **where)
            except Exception as e:  # noqa: BLE001 - a silent failure would look like no answer
                self.log.add(who="panoscope", unit=unit, shown=[], shows=[], next=[], ended="failed", run=None,
                             note=f"No answer: it stopped unexpectedly ({type(e).__name__}). Your words are kept.")
            finally:
                self._asked.remove(text)

        self._asked.append(text)
        self._reply = threading.Thread(target=go, name="panoscope reply", daemon=True)
        self._reply.start()

    @property
    def asking(self) -> str:
        """What is being answered now."""
        return next(iter(self._asked), "")

    @property
    def busy(self) -> bool:
        return bool(self.asking) or any(j.active for j in self.jobs)

    # ---------------------------------------------------------------------- background work
    def case(self, unit: str, analysis: str = MARKERS, *, by: str = "biologist") -> Case:
        """The open case, or a new one. A signed or out-of-date case is continued, never changed."""
        return replace(self.desk("case_lead", unit=unit, analysis=analysis), role=by).about(unit)

    def keep_view(self, unit: str, shown: Mapping[str, Any], analysis: str = MARKERS) -> None:
        """Keep with the case how its pictures were set, when somebody saw something in them. No picture is kept: the same
        settings over the same evidence draw the same one."""
        case, kept = self.case(unit, analysis), {**shown, "evidence": self.book.fingerprint}
        if kept not in [e.data for e in case.of("view")]:
            case.append("view", "biologist", kept, now())

    def _may_begin(self) -> None:
        """Work that costs money needs a model, and is about the results as they are now."""
        if why := self.models.why_not():
            raise NoModel(why)
        if not self.book.stands:
            raise CaseError(OVERTAKEN)

    def start(self, what: str, brief: Mapping[str, Any]) -> str:
        """Begin work and return at once, with what to tell the biologist."""
        self._may_begin()
        unit, by, analysis = brief.get("unit", STUDY), brief.get("by", "biologist"), brief.get("analysis", MARKERS)
        asked = brief.get("explanation") or brief.get("question") or ""
        if what == "literature" and (last := Case.latest(self.study.id, unit, analysis)):
            desk = self.desk("literature_reviewer", last)             # a signed case is not reopened to ask what it already holds
            if said := flow.looked_up(last, desk, asked or flow.question_for(last, desk)):
                return said
        case = self.case(unit, analysis, by=by)
        busy = [j for j in self.jobs if j.active and j.case.id == case.id]
        name = "the whole study" if unit == STUDY else unit
        if what in ("investigate", "audit") and (same := next((j for j in busy if j.what == what), None)):
            if asked:
                same.inbox.put(f"also consider this explanation: {asked}")
            what = "The study check" if what == "audit" else f"An investigation of {name}"
            return f"{what} is already running." + (" Your point was passed on." if asked else "")
        if what == "audit" and case.step == "ready":      # each check stands alone, so what was put right is gone
            case = replace(self.desk("case_lead", unit=unit), role=by).open(unit, MARKERS, case.id)
        if asked:
            case.append(*(("literature_question", by, {"question": asked}) if what == "literature" else
                          ("note", by, {"asked": asked})), now())
        do = self._doing(what, asked)
        if what == "literature" and by == "case_lead":                # somebody waits for the answer in the conversation
            self._launch(Job(what, case), lambda w: (do(w), self._read_out(case, asked)))
        else:
            self._launch(Job(what, case), do)
        return f"Started on {name}, in the background" + (", after the work already running there." if busy else ".")

    def _read_out(self, case: Case, question: str) -> None:
        """Say in the conversation what the papers say, in their own words. No model writes any of it."""
        found = next((x for x in reversed(view.searches(case)[0]) if x.end and x.covers(question)), None)
        if found is None:
            return
        book = self.desk("case_lead", case).book
        quotes = sorted(found.quotes, key=lambda i: found.quotes[i]["stance"] != "against")[:QUOTES]       # what disagrees is never cut off
        lines = [("talk", found.end.data["text"], ()), *(("literature", book.get(i).text, (i,)) for i in quotes)]
        if more := len(found.quotes) - len(quotes):
            lines.append(("talk", f"{more} more {'is' if more == 1 else 'are'} in the case.", ()))
        self.log.add(who="panoscope", unit="" if case.subject == STUDY else case.subject, analysis=case.analysis, shows=[], next=[],
                     shown=[dict(kind=k, text=view.safe(t, book, case, "code"), evidence=e, premises=(), note="") for k, t, e in lines],
                     note="", ended="finished", run=None, evidence=self.book.fingerprint)

    def _doing(self, what: str, asked: str, resume: bool = False) -> Callable[[flow.Work], Any]:
        graph = self.graph
        return {"investigate": lambda w: flow.run(graph, w, asked, resume=resume),
                "literature": lambda w: flow.look_up(w, asked),
                "challenge": lambda w: (flow.raise_objections(w), flow.answer_objections(w)),
                "audit": flow.audit}[what]

    def _launch(self, job: Job, do: Callable[[flow.Work], Any]) -> None:
        def emit(event: dict[str, Any], by: str = "code") -> None:       # read on screen and by the Case Lead; an agent may know more
            event = {**event, "text": view.safe(event["text"], self.desk("case_lead", job.case).book, job.case, by)}
            job.log.append({"at": now(), **event})
            self.emit(event)

        w = flow.Work(job.case, lambda role: self.desk(role, job.case, emit=partial(emit, by=role)), self.models, self.guard,
                      self.ledger, emit, job.stop, job.inbox, self.without)

        def go() -> None:
            with self._one_at_a_time[job.case.id], self._slots, cfg.use_study(self.study):
                job.state = "running"
                try:
                    if not job.stop.is_set():
                        do(w)
                    job.state = "done"
                except Exception as e:  # noqa: BLE001 - a thread's failure must reach the person watching
                    job.why = "the case was signed" if job.case.signed else f"it stopped unexpectedly ({type(e).__name__})"
                    emit({"step": "stopped", "text": f"{job.why.capitalize()}. What was found is kept.",
                          "about": job.case.subject})
                    job.state = "done" if job.case.signed else "failed"
                finally:
                    job.over.set()

        self.jobs.append(job)
        threading.Thread(target=go, name=f"panoscope {job.what} {job.case.subject}", daemon=True).start()

    def interrupted(self) -> list[Case]:
        """Cases a closed app left half done. Continuing one costs money, so a person starts it."""
        busy, every = {j.case.id for j in self.jobs if j.active}, Case.all(self.study.id)
        past = [c.id for c in every if c.is_study_check][:-1]           # a check that a later one has taken the place of
        return [c for c in every if (c.step not in ("opened", "ready") or _cut_off(c) or c.untested()) and not c.signed
                and c.id not in busy and c.id not in past and c.opened["evidence"] == self.book.fingerprint]

    def resume(self, case: Case) -> None:
        self._may_begin()
        between = case.step not in ("opened", "ready")                             # then the graph knows where it was
        cut = None if between else _cut_off(case)
        what = {"literature_reviewer": "literature", "challenger": "challenge", "study_auditor": "audit"}[cut.by] if cut else \
            "investigate" if between else "challenge"                              # only the test of an objection still waits
        asked = cut.data.get("question", "") if cut else next(
            (n.data["asked"] for n in reversed(case.of("note")) if "asked" in n.data), "")
        self._launch(Job(what, case), self._doing(what, asked, resume=True) if cut or between else flow.answer_objections)

    def tell(self, unit: str, text: str) -> bool:
        """Redirect a running investigation. ``False`` when there is none."""
        for j in self.jobs:
            if j.active and j.what == "investigate" and j.case.subject == unit:
                j.inbox.put(text)
                return True
        return False

    def stop(self, unit: str = "") -> int:
        """Stop work on a cluster, or all of it. What was found is kept."""
        mine = [j for j in self.jobs if j.active and unit in ("", j.case.subject)]
        for j in mine:
            j.stop.set()
        return len(mine)

    def running(self) -> list[str]:
        return [f"{j.what} on {j.case.subject}: {j.log[-1]['text'] if j.log else 'waiting to start'}"
                for j in self.jobs if j.active]

    def wait(self, seconds: float | None = None) -> None:
        if self._reply:                               # first: a reply can start work
            self._reply.join(seconds)
        for j in self.jobs:                           # the live list: work may add work
            j.over.wait(seconds)

    # ----------------------------------------------------------- what only a person can do
    def reveal(self, unit: str, analysis: str = MARKERS, how: str = "tapped to show it") -> None:
        if unit in hidden_now(self.study):
            self.case(unit, analysis).reveal(now(), how)

    def decide(self, unit: str, action: str, **said: Any) -> Case:
        """Save the biologist's decision, then freeze the case with what they saw. Two windows decide one after the other."""
        try:
            with _DECIDING:
                return self._decide(unit, action, **said)
        except OSError as e:
            raise CaseError(f"nothing was saved, because the disk could not be written ({e.strerror or e}). Make room, then decide "
                            "again") from e

    def _decide(self, unit: str, action: str, *, label: str = "", basis: str = "", kind: str = "own_validation",
                against: Iterable[str] = (), analysis: str = MARKERS, exclude: bool = False, why: str = "") -> Case:
        """``why``: the reason for replacing a decision that went out in a report, when ``basis`` does not say it."""
        from panoscope.agent import memory
        from panoscope.agent.tools import memory_base_dir
        from panoscope.pipeline import decisions

        build, named, shown = self.book.builds.get(unit), ANALYSES[analysis].has_label, Case.latest(self.study.id, unit, analysis)
        if named and units_of(unit) == (unit,) and (none := self.book.no_call(unit)):
            raise CaseError(none)
        if not self.book.stands:
            raise CaseError(OVERTAKEN)
        case = self.case(unit, analysis)
        if shown is not None and shown.id != case.id and (bad := shown.fault()):
            raise CaseError(f"{bad}. A new case was opened in its place: look again, then decide")
        given = basis.strip()
        basis = given or (self._would_settle(unit, case) if action == "defer" else "")
        supplied = self.book.supplied(unit) if named else ""
        if action == "accept" and named and unit in hidden_now(self.study):
            raise CaseError("look at the supplied call before accepting it")
        if action == "accept" and named and not supplied:
            raise CaseError(f"{unit} has no supplied call to accept, so give your own")
        if action == "accept" and named and build and build.verdict.verify and not basis:
            raise CaseError("this call is flagged for re-checking, so say what you checked before accepting it")
        if action == "override" and not (label.strip() and basis):
            raise CaseError("an override needs the call and what it rests on")
        if exclude and not (named and action == "override"):
            raise CaseError("to exclude a cluster, give your own call for it, such as doublets or debris")
        if report := self.unexplained(unit, analysis):
            if not (given or why.strip()):
                raise CaseError(f"report {report} went out with the decision this replaces, so say why it changes")
            case.append("note", "biologist", {"text": f"This replaces the decision in report {report}. {why.strip()}".strip(),
                                              "after_report": report}, now())
        against_facts = {i: view.says(i, self.book) for i in against}        # as the card shows them, a withdrawn note too
        for j in self.jobs:
            if j.active and j.case.id == case.id:
                j.stop.set()
        at, codes, papers, draft, was = now(), (), {}, None, decisions.OPEN
        if named and build is not None:
            if action == "override":
                draft = self._note_on(unit, label.strip(), kind, f"{unit} is {plain(label.strip())} (the biologist's call)")
            elif action == "accept" and basis:            # someone looked, so the lab can cite it later
                draft = self._note_on(unit, supplied, kind, f"{unit} is {plain(supplied)}: {basis}", "validation")
            codes = self._codes(unit, action, case, draft)
            if draft and draft.tension.dissent:
                version = getattr(self.corpus, "version", None)
                papers = {"against": memory.cited(draft.tension.dissent), "corpus": version.known_as if version else ""}
            with cfg.use_study(self.study):
                was = decisions.state(decisions.current(self.study.id, self.study.dir.parent), unit)
        label = label.strip() if action == "override" else supplied if action == "accept" else ""
        held = [o.data["text"] for o in case.objections() if o.data["state"] == "stands"]
        # The signed case is the record, so it comes first. If what follows fails, ``view.out_of_step`` says so.
        with ONE_WRITER:                                  # nothing is added between the freeze and the signature
            case.sign(person=self.by, action=action, label=label, basis=basis, at=at,
                      facts=freeze(case, self.bench) | against_facts, verdict=verdict_of(self.book, unit) if named else {},
                      disagreement=[*against_facts.values(), *held], codes=codes,
                      calls=self._calls(unit, analysis), papers=papers, exclude=exclude)
        if named and build is not None:
            where = dict(by=self.by, at=at, dataset_id=self.study.id, root=self.study.dir.parent, base_dir=memory_base_dir())
            try:
                with cfg.use_study(self.study):
                    if was != decisions.OPEN:
                        decisions.reopen(unit, **where)       # a changed mind: the earlier note stops applying
                    if action == "accept":
                        kept = self._keep(draft).id if draft else None
                        decisions.accept(unit, supplied, reason_codes=codes, note_id=kept, **where)
                    elif action == "defer":
                        decisions.defer(unit, reason=basis, reason_codes=codes, **where)
                    else:
                        decisions.override(unit, draft, reason_codes=codes, exclude=exclude, **where)
                self._log_uses(unit, label, at)
            except OSError as e:
                raise CaseError(f"the case was signed, but the rest could not be written to the disk ({e.strerror or e}). Make room "
                                "and reload this page. If the Summary then names this cluster, do what it says there") from e
        return case

    def _calls(self, unit: str, analysis: str) -> dict[str, str]:
        """What a signed reading rests on besides its own result. A gene set is about its own cluster; every other
        analysis compares cell types, so any cluster's call may matter."""
        if not ANALYSES[analysis].depends_on:
            return {}
        mine = units_of(unit) if analysis == "gene-set-analysis" else self.book.units
        return {u: c for u, c in calls_now(self.book).items() if u in mine}

    def _codes(self, unit: str, action: str, case: Case, draft: Any) -> tuple[str, ...]:
        """What was on record when this was decided, in ``decisions.REASON_CODES``. No model and no person picks them."""
        found = {e.data["test"] for e in case.of("test") if e.data["result"]["outcome"] == "supports"}
        stuck = action == "defer" and self._off_panel(unit, case)
        on = {"OFFPANEL_CANON": any(self.book.symbol(g) and self.book.gene(g, unit).state == "never_measured"
                                    for g in self.book.reference.get(self.book.listed(self.book.supplied(unit)), ())),
              "MIXED_CELLS": "mixture" in found, "SPILLOVER": "neighbour_bleed" in found,
              "OWN_VALIDATION": bool(draft) and draft.basis == "own_validation",
              "LAB_CONVENTION": bool(draft) and draft.basis == "convention",
              "LIT_CONTRADICTS": bool(draft) and bool(draft.tension.dissent),
              "THIN_EVIDENCE": self.book.builds[unit].verdict.verify, "NEEDS_ASSAY": stuck}
        return tuple(code for code, yes in on.items() if yes)

    @property
    def next_report(self) -> str:
        return f"r{len(self.reports.rows) + 1}"

    def report_file(self, which: str, kind: str) -> Path:
        """Where one file of a report is kept, under the name it is downloaded with."""
        return cases_dir(self.study.id) / "reports" / which / f"panoscope_{self.study.id}_{which}.{kind}"

    def record_report(self, version: str, made: Mapping[str, str | bytes] | None = None, which: str = "", at: str = "") -> dict[str, Any]:
        """``made``: its files by kind. They are saved before the report counts as made, so one on record can be read.
        ``which`` and ``at``: the number and the time that are printed in them."""
        if not self.book.stands:                              # the files were made meanwhile, so they may hold both
            raise CaseError(OVERTAKEN)
        with _DECIDING:                                       # two windows never write under one number
            if which not in ("", self.next_report):
                raise CaseError(f"another report was made at the same moment and has the number {which}. Make this one again")
            which = self.next_report
            for kind, content in (made or {}).items():
                files.write_whole(self.report_file(which, kind), content)
            return self.reports.add(id=which, at=at or now(), by=self.by, version=version, evidence=self.book.fingerprint)

    def reported(self, unit: str, analysis: str = MARKERS) -> str:
        """The last report that carried this cluster's present decision, or nothing."""
        signed = max((c.entries[-1].at for c in Case.all(self.study.id)
                      if c.signed and c.analysis == analysis and unit in (c.subject, *units_of(c.subject))), default="")
        return next((r["id"] for r in reversed(self.reports.rows) if signed and r["at"] >= signed), "")

    def unexplained(self, unit: str, analysis: str = MARKERS) -> str:
        """The report that went out with the decision a new one would replace, until somebody has said why it changes."""
        if not self.reports.rows:
            return ""
        case = Case.latest(self.study.id, unit, analysis)
        told = case is not None and not case.signed and any("after_report" in e.data for e in case.of("note"))
        return "" if told else self.reported(unit, analysis)

    def reopen(self, unit: str, analysis: str = MARKERS, *, why: str = "") -> Case:
        """Take a decision back. The signed case stays as it is; the new one continues it."""
        from panoscope.agent.tools import memory_base_dir
        from panoscope.pipeline import decisions

        where, named = dict(dataset_id=self.study.id, root=self.study.dir.parent), ANALYSES[analysis].has_label
        try:
            with _DECIDING, cfg.use_study(self.study):
                if (report := self.reported(unit, analysis)) and not why.strip():
                    raise CaseError(f"report {report} went out with this decision, so say why it is reopened")
                if named and unit not in decisions.current(**where):
                    raise CaseError(f"{unit} has no decision to reopen")
                case = self.case(unit, analysis)          # the case first, as in a decision
                case.append("note", "biologist", {"text": f"{TAKEN_BACK} {why.strip()}".strip(), "after_report": report}, now())
                if named:
                    decisions.reopen(unit, by=self.by, at=now(), base_dir=memory_base_dir(), **where)
                return case
        except OSError as e:
            raise CaseError(f"the disk could not be written ({e.strerror or e}). Make room, then reopen it again") from e

    def _rivalry(self, unit: str) -> Any:
        """The supplied call against its nearest rival. None while the call is hidden, and when nothing rivals it."""
        from panoscope.agent.discriminate import discriminate

        if unit not in self.book.builds or not self.book.supplied(unit) or unit in hidden_now(self.study):
            return None
        with cfg.use_study(self.study):
            found = discriminate(unit)
        return found if found.alt_B else None

    def _off_panel(self, unit: str, case: Case) -> bool:
        """Does something on record need a gene that could not be used here?"""
        asked = " ".join(f"{q.data['question']} {q.data['settled_by']}" for q in case.of("open_question"))
        d = self._rivalry(unit)
        return any(self.book.where(g) in ("off_panel", "no_signal") for g in genes_in(asked, self.book).values()) \
            or d is not None and not d.settleable_on_panel

    def _would_settle(self, unit: str, case: Case) -> str:
        """What a deferral waits for: the case's own open questions, else what the panel can separate."""
        from panoscope.agent.discriminate import settle_line

        if asked := [f"{q.data['question']} {q.data['settled_by']}" for q in case.of("open_question")]:
            return f"{' '.join(asked)} {NOT_CHECKED}"
        if unit in hidden_now(self.study):
            return "Somebody to look at the supplied call. It was put off before anybody asked to see it."
        d = self._rivalry(unit)
        return settle_line(d).strip() if d else "A marker or a test that is not on record yet."

    def _note_on(self, unit: str, label: str, kind: str, claim: str, note_type: str = "celltype_override") -> Any:
        """A call as a lab note, checked against the papers held, for and against."""
        from panoscope.agent import memory
        genes = self.book.reference.get(self.book.listed(label), ())
        with cfg.use_study(self.study):                        # the clusters it may name are this study's
            return memory.draft_note(
                claim=claim, scope="cluster", basis=kind, cluster=unit, note_type=note_type,
                subject_cell_type=label, dataset=self.study.id, lookup_markers=genes,
                subject_markers=tuple(g for g in genes if self.book.symbol(g) and self.book.gene(g, unit).state == "observed"))

    def _keep(self, draft: Any) -> Any:
        from panoscope.agent import memory
        from panoscope.agent.tools import memory_base_dir
        return memory.save_draft(draft, attributed_to=self.by, base_dir=memory_base_dir())

    def notes_shown(self, ids: Iterable[str]) -> None:
        """A page has put these lab notes on screen. A call made after that is no independent support for them."""
        if new := sorted(set(ids) - {i for r in self.read.rows for i in r["notes"]}):
            self.read.add(notes=new, by=self.by)

    def _log_uses(self, unit: str, label: str, at: str) -> None:
        """How notes from other studies fared against this call (docs/memory-design.md §7)."""
        from panoscope.agent.tools import memory_base_dir
        from panoscope.knowledge import levels, track
        from panoscope.knowledge.recall import recall

        base, genes = memory_base_dir(), {n for f in self.book.top_markers(unit, 20) for n in f.names}
        shown = {i.removeprefix("note:") for r in self.log.rows if r["who"] == "panoscope" and r["unit"] == unit
                 for x in r["shown"] for i in x["evidence"] if i.startswith("note:")} | {i for r in self.read.rows for i in r["notes"]}
        for i in recall(self.study, topic=" ".join(sorted(genes)), base_dir=base).items:
            n = levels.find(i.claim_id, base)
            if i.usable and n.subject_cell_type and n.scope_ref.dataset != self.study.id and genes & set(n.subject_markers):
                outcome = "undecided" if not label else "upheld" if self.book.same_type(label, n.subject_cell_type) else "overridden"
                track.log_use(i.claim_id, self.study.id, unit, shown_before_call=i.claim_id in shown, outcome=outcome,
                              at=at, by=self.by, base_dir=base)

    def cards(self) -> list[dict[str, Any]]:
        """Drafts still waiting for the biologist."""
        closed = {r["id"] for r in self.log.rows if r["who"] == "card_closed"}
        return [r for r in self.log.rows if r["who"] == "card" and r["id"] not in closed]

    def confirm(self, card_id: str, **changed: Any) -> Any:
        """The biologist's tap on a draft, with anything they changed first."""
        card = self._card(card_id) | changed
        if card["card"] == "decision":
            out = self.decide(card["cluster"], card["action"], label=card["label"], basis=card["basis"],
                              kind=card.get("kind", "own_validation"), against=card["against"], analysis=card["analysis"],
                              exclude=card.get("exclude", False))
        else:
            out = self._save_note(card)
        self.log.add(who="card_closed", id=card_id, outcome="saved")
        return out

    def discard(self, card_id: str) -> None:
        self._card(card_id)
        self.log.add(who="card_closed", id=card_id, outcome="discarded")

    def _card(self, card_id: str) -> dict[str, Any]:
        for c in self.cards():
            if c["id"] == card_id:
                return c
        raise CaseError(f"there is no open draft {card_id!r}")

    def _save_note(self, card: Mapping[str, Any]) -> Any:
        from panoscope.agent.tools import memory_base_dir
        from panoscope.knowledge.levels import draft_memory

        with cfg.use_study(self.study):
            return self._keep(draft_memory(card["claim"], study=self.study, cluster=card["cluster"] or None, basis=card["basis"],
                                           base_dir=memory_base_dir(), **about(card["claim"], self.book)).draft)
