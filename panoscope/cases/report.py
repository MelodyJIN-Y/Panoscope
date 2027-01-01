"""The case report: what was decided, what it rests on, and what was tried against it.

Code builds it from stored entries. No model writes any of it, no test is run for it and no
clock is read, so the same entries always give the same text. A signed case is told in the
wording it was signed with. Work in the other cases on a cluster is told too, and marked. A call
nobody has asked to see is never given away.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from panoscope import platforms, tests_library
from panoscope.agent import memory, tools
from panoscope.agent.types import Citation, Note
from panoscope.agents.evidence import Book, Hidden, UnknownEvidence, no_list, plain, pretty_set
from panoscope.agents.words import kinds_in
from panoscope.analyses import ANALYSES
from panoscope.analyses.spec import codes
from panoscope.cases import store, view
from panoscope.cases.bench import Bench, quote_fact, said_of_cells, units_of, verdict_of, when
from panoscope.cases.store import OPEN_POINT, STUDY, Case, CaseError, Entry
from panoscope.claims.notes import lookup_state
from panoscope.corpus.store import NONE_COLLECTED, CorpusUnavailable, Resolution, held, none_held
from panoscope.data.study import Study
from panoscope.knowledge.applies import FIELDS, conditions_for
from panoscope.pipeline import decisions
from panoscope.types.conditions import Provenance
from panoscope.types.contracts import UndeclaredClustering

MARKERS = "marker-analysis"
_safe = view.safe
GONE = "One thing this rests on is no longer in the study."
#: Every test asks about a possible problem, so "yes" is always the worrying answer.
ANSWER = {"supports": "Yes", "argues_against": "No", "cannot_tell": "Could not tell"}
MARK = {"as predicted": "Fits", "against prediction": "Goes against", "did not separate": "Does not separate",
        "could not tell": "Could not tell for"}
OBJECTION = {"stands": "Held up", "answered": "Answered by a test", "open": "Not settled"}
STANCE = {"for": "For", "against": "Against", "qualifies": "With a condition"}
BASIS = {"own_validation": "our own data", "paper": "a paper", "convention": "lab convention"}
ACTION = {decisions.ACCEPTED: "accept", decisions.OVERRIDDEN: "override", decisions.DEFERRED: "defer"}
KNOWN_BY = {Provenance.READ: "read from the study's files", Provenance.STATED: "stated by a person",
            Provenance.INFERRED: "proposed, then confirmed by a person"}
CONDITION = {"assay": "Platform", "disease": "Disease state", "method": "Method stated with the results"}
CLUSTERED = {"joint": "clustered together", "independent": "clustered one by one",
             "integrated": "integrated, then clustered together"}
#: What a run was given, in words. A test's fixed thresholds are not here: they belong to its version.
SETTING = {"unit": "cluster", "other": "compared with", "rival": "cell type tried", "gene_set": "gene set",
           "cell_type": "cell type", "domain": "region", "source": "sending cluster", "target": "receiving cluster",
           "reference": "compared with condition", "distance_um": "distance in micrometres"}
#: What code leaves out of the request it writes for each role (docs/agent-specs.md). Said only of a role that ran.
LEFT_OUT = {"investigator": "the supplied call and its confidence", "challenger": "the confidence and everyone's reasoning",
            "literature_reviewer": "the supplied call and which answer was hoped for"}
GIVEN_WORDS = ("investigator", "literature_reviewer")          # these also get a question as someone wrote it


@dataclass(frozen=True, slots=True)
class Item:
    text: str
    under: tuple[str, ...] = ()          # the details, one line each


@dataclass(frozen=True, slots=True)
class Part:
    title: str
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class Report:
    title: str
    parts: tuple[Part, ...]
    unit: str = ""                       # the cluster a case is listed under
    cases: tuple["Report", ...] = ()     # in the study's report only


@dataclass(frozen=True, slots=True)
class Records:
    """What the report is built from, read once."""

    book: Book                           # with every call hidden that must not be given away
    cases: list[Case]
    decided: Mapping[str, Any]           # the study's list of calls
    notes: list[Note]                    # the lab's, oldest first
    unread: tuple[str, ...]              # IDs of case files too damaged to read
    lost: Mapping[tuple[str, str], str]  # signed cases that can no longer be relied on (``Case.lost``)
    busy: frozenset[str] = frozenset()   # cases that a model is working on now


def case_report(study: Study, subject: str, analysis: str = MARKERS) -> Report:
    """One cluster, or a pair such as "c8+c6", and what its cases hold."""
    return _cluster(_read(study), subject, analysis)


def study_report(study: Study, busy: Iterable[str] = (), book: Book | None = None) -> Report:
    """Every cluster in the study's order, with or without a case, then what is said once. ``busy``: the cases that a model
    is working on while the report is made. ``book``: the evidence, when it has been read already."""
    r = _read(study, busy, book)
    asked = [(u, MARKERS) for u in r.book.units] + [(c.subject, c.analysis) for c in r.cases if not c.is_study_check]
    first = {k: (units_of(k[0]) or k)[0] for k in asked}             # the whole study, or a cluster since removed, comes last
    order = sorted(first, key=lambda k: (*r.book.units, first[k]).index(first[k]))
    return Report(f"Case report: {study.id}", (
        Part("What was measured", _measured(r.book)), Part("Check of the whole study", _check(r)),
        Part("Papers held", _papers_held(study, r.cases)), Part("How this was made", _made(r))),
        cases=tuple(_cluster(r, *k) for k in order))


def markdown(r: Report, level: int = 1) -> str:
    out = [f"{'#' * level} {r.title}", *(markdown(c, level + 1).rstrip() for c in r.cases)]
    for p in r.parts:
        out += [f"{'#' * (level + 1)} {p.title}",
                "\n".join(x for i in p.items for x in (f"- {i.text}", *(f"  - {u}" for u in i.under)))]
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- one cluster
def _read(study: Study, busy: Iterable[str] = (), book: Book | None = None) -> Records:
    book, cases, decided = book or Book(study), Case.all(study.id), decisions.current(study.id, study.dir.parent)
    # Leaving a cluster undecided is not asking to see its call, although the app stops hiding it then.
    asked = {u for c in cases if c.of("revealed") or (_called(c) and c.decision["action"] != "defer")
             for u in units_of(c.subject)}
    unseen = {u for u, d in decided.items() if d["state"] == decisions.DEFERRED and u not in asked and book.supplied(u)}
    unread = [m[0] for said in Case.damaged(study.id) if (m := re.search(r"[A-Za-z0-9-]+--[A-Za-z0-9-]+--\d{3}", said))
              and m[0] not in {c.id for c in cases}]
    return Records(book.for_reader(view.hidden_now(study) | unseen), cases, decided,
                   memory.read_notes(tools.memory_base_dir()), tuple(unread), Case.lost(study.id), frozenset(busy))


def _called(case: Case) -> bool:
    """Is this a signed decision on a supplied call?"""
    return case.signed and ANALYSES[case.analysis].has_label


def _cluster(r: Records, subject: str, analysis: str) -> Report:
    book, a, units = r.book, ANALYSES[analysis], units_of(subject)
    mine = [c for c in r.cases if (c.subject, c.analysis) == (subject, analysis)]
    lost = _lost(r, subject, analysis)
    if not mine and not lost and subject not in book.units:
        raise CaseError(f"this study has no cluster or case called {subject!r}")
    signed = [c for c in mine if c.signed and not c.fault()]         # what a changed case says is no decision
    last = signed[-1] if signed else None
    if analysis == MARKERS and subject in book.builds:
        saved = r.decided.get(subject)
    else:                                    # in no list of calls: it stands unless a later case took it back
        saved = {"at": _at(last)} if last and not _taken_back(last, mine) else None
    own = bool(last and saved and saved.get("at") == _at(last))
    main = last if own else mine[-1] if mine else None               # what the decision rests on, else the latest work
    d, at = last.decision if own else _from_list(saved) if saved else None, saved.get("at", "") if saved else ""
    note = _lab_note(r, subject, d, at, saved.get("note_id", "")) if d and a.has_label else None

    what = [_item(f"Warning: case {i} could not be read, so what it holds is missing here.") for i in lost]
    what += [x for c in mine for x in _altered(c)]
    if d:
        unjudged = a.has_label and d["label"] and subject in book.builds and not book.listed(d["label"])
        rests = _rests(d) if d["action"] != "defer" else view.waits_for(units[0] if units else subject, _rests(d), book, last if own else None)
        what += [_item(_did(d, at), f"{no_list(d['label'])}." if unjudged else ""), _item(rests)] + [_item(
            "They excluded this cluster. Every number here was made with it, and none has been changed.")] * bool(d.get("exclude"))
        what += _signed(last, book) if own else [
            _item("The case it was signed in can no longer be relied on, so the confidence at the time is missing here."
                  if (f"{analysis}--{store.slug(subject)}", at) in r.lost else
                  "No case was signed with this decision, so the confidence at the time was not kept.")]
        what += _seen(r, subject, at, main if own else None) if a.has_label and (own or d["action"] != "accept") else []
        what += _on_record(last, book) if own else []
        what += _changed(last, book) if own else []
    else:
        what.append(_item("Not decided yet.", "The supplied call is left out, because nobody has asked to see it."
                          if a.has_label and set(units) & book.hidden else ""))
    what += [_item(f"An earlier decision, since taken back or replaced: {_did(c.decision, _at(c))}", _taken_back(c, mine),
                   f"It is kept in case {c.id}.") for c in signed if not (own and c is last)]
    if own and mine[-1] is not last:
        what.append(_item(f"More work was started after this was signed. It is not part of this decision (case {mine[-1].id})."))
    what += [_item(view.rests_on(book, units))] if a.depends_on else []
    if not mine and not lost:
        what += _at_build(book, units)
        what.append(_item("No case was opened for this cluster. No other explanation was looked for and nothing was tested."
                          + ("" if _looked_up(note) else " No papers were checked.")))
    return Report(f"{'The whole study' if subject == STUDY else ' and '.join(units)}: {a.question}",
                  (Part("Decision", tuple(what)), *_work(r, mine, main, d, note, own, bool(lost), analysis)), (units or (STUDY,))[0])


def _work(r: Records, mine: list[Case], main: Case | None, d: Mapping[str, Any] | None, note: Note | None, own: bool,
          lost: bool, analysis: str) -> list[Part]:
    """What the cases on this cluster hold: the one that counts first, then every other one, marked."""
    book, others, parts = r.book, [c for c in mine if c is not main], []
    decided = {c.id: (c.decision, _lab_note(r, c.subject, c.decision, _at(c)) if _called(c) else None)
               for c in others if c.signed} | ({main.id: (d, note)} if main and d else {})

    def add(title: str, holds: Callable[[Case], Iterable[Item]], nothing: str = "", before: Iterable[Item] = (),
            after: Iterable[Item] = ()) -> None:
        """One part. ``nothing`` is said only when no case holds anything for it."""
        out: list[Item] = []
        for c in ([main] if main else []) + others:
            new = [i for i in holds(c) if i not in out]
            if new and c is not main:
                out.append(_item(_whence(c, main, own and mine.index(c) > mine.index(main))))
            out += new
        out = [*before, *out] if out else [_item("Nothing in the cases that could be read." if lost else nothing)] if nothing else []
        if out:
            parts.append(Part(title, (*out, *after)))

    if main is None:
        found = [*_disagreement(d, None, note, book, analysis)] if d else []
        parts += [Part("Disagreement on the record", tuple(found or [_item("None was recorded.")]))] if d else []
        return parts + ([Part("Papers", tuple(papers))] if (papers := _looked_up(note)) else [])

    add("Disagreement on the record", lambda c: _disagreement(*_two(decided.get(c.id), c), book, analysis) if c.id in decided else (),
        "None was recorded." if d else "")
    add("What was considered", lambda c: _considered(c, book), "No other explanation was put forward.",
        after=[_item("The reason given with each explanation is an agent's own, and was not checked. The lines under it are results, unless "
                     "they say otherwise.")
               ] * any(c.of("explanation") for c in mine) + [_item(f"This kind of analysis cannot show {ANALYSES[analysis].cannot_show}.")])
    if ANALYSES[analysis].has_label:
        parts[-1] = Part(parts[-1].title, (*_at_build(book, units_of(main.subject)), *parts[-1].items))
    add("Tests that ran", lambda c: _tests(c, book), "Nothing was tested.", after=_donors(mine, book), before=[_item(
        "Each question is about a possible problem, so yes is the worrying answer. How often a test is right was measured on "
        "made-up cases, where the answer is known."), *map(_item, filter(None, [said_of_cells(book.study)]))])
    add("Tests that could not run", lambda c: _failed(c, book))
    add("The case against", lambda c: _against(c, book), "Not challenged: nobody was asked to argue against it.")
    add("Papers", lambda c: [*_papers(c, book), *_looked_up(decided.get(c.id, (None, None))[1])],
        "Not checked: nobody has looked in the papers for this.")
    add("Pictures that were kept", lambda c: _views(c, book))
    if any(c.of("explanation") or c.of("open_question") for c in mine):
        add("Still open", lambda c: _open(c, book, every=c is main), "Nothing was left open.")
    if own and mine[-1] is main and main.subject in book.units:      # the app offers it for the latest case only
        parts.append(Part("How to check this", (_item(
            f'In Panoscope, open {main.subject} and choose "Repeat every test, without AI". It repeats every number and every '
            "test from the study's files, and uses no model."),)))
    return parts


def _views(case: Case, book: Book) -> list[Item]:
    """What was drawn when somebody kept it. The report leaves the lab, so a sample goes by its code."""
    code = codes(platforms.for_study(book.study).samples(book.study), "S") if case.of("view") else {}
    return [_item(f"{view.view_line(e.data, code.get(e.data['sample'], ''))}. Kept {when(e.at)}, drawn from evidence "
                  f"{e.data['evidence'][:12]}. Panoscope can show it again beside {case.subject}.") for e in case.of("view")]


def _whence(c: Case, main: Case, later: bool) -> str:
    moved = c.opened["evidence"] != main.opened["evidence"]
    return (("From work after this was signed, which is not part of this decision" + (", and after the study changed" if moved else ""))
            if later else "From an earlier case" + (", before the study changed" if moved else "")) + f" ({c.id}):"


def _two(kept: tuple, case: Case) -> tuple:
    return kept[0], case, kept[1]


def _altered(case: Case) -> list[Item]:
    said = case.fault()
    return [_item(f"Warning: {said[0].lower() + said[1:]}.")] if said else []


def _lost(r: Records, subject: str, analysis: str) -> list[str]:
    """Case files on this subject that are too damaged to read. A file is named as ``Case.open_new`` names it."""
    return [i for i in r.unread if i.startswith(f"{analysis}--{store.slug(subject)}--")]


# --------------------------------------------------------------------------- the decision
def _at(case: Case) -> str:
    """When its last entry was written. For a signed case, when it was signed."""
    return case.entries[-1].at


def _taken_back(signed: Case, mine: list[Case]) -> str:
    """What the biologist wrote on taking this decision back, if they did. It is in the case that came next."""
    for c in mine[mine.index(signed) + 1:]:
        for n in c.of("note"):
            if n.by == "biologist" and "text" in n.data:
                sent = f" Report {n.data['after_report']} had gone out with it." if n.data.get("after_report") else ""
                return n.data["text"] + sent
        if c.signed:
            break
    return ""


def _did(d: Mapping[str, Any], at: str) -> str:
    call, on = plain(d["label"]), f" on {when(at)}" if at else ""
    what = {"accept": "accepted the supplied call" if call else "agreed with this reading",
            "override": "gave their own answer", "defer": "left it undecided"}[d["action"]]
    return f"{d['person']} {what}{on}" + (f": {call}" if call else ".")


def _from_list(saved: Mapping[str, Any]) -> dict[str, Any]:
    """A decision from the study's list of calls, in the shape a case stores. A person's own call has
    its reason in a lab note."""
    n = memory.get_note(saved["note_id"], tools.memory_base_dir()) if saved.get("note_id") else None
    return {"person": saved.get("by") or "The biologist", "action": ACTION[saved["state"]], "label": saved.get("label") or "",
            "basis": saved.get("reason") or (f"{BASIS[n.basis]}. {n.claim}" if n else ""), "exclude": saved.get("exclude", False)}


def _rests(d: Mapping[str, Any]) -> str:
    if not d["basis"]:
        return "No reason was written down."
    return f"{'What it waits for' if d['action'] == 'defer' else 'It rests on'}: {d['basis']}"


def _signed(case: Case, book: Book) -> list[Item]:
    """The confidence when it was signed. Nothing for a call that is still held back."""
    d, v = case.decision, case.decision["verdict"]
    if not ANALYSES[case.analysis].has_label or view.blind(case, book):
        return []
    if v and v["band"]:
        return [_item(f"Confidence in the supplied call, {plain(v['label'])}, was {v['band']} when this was signed. {_again(v)}",
                      f"That is for the supplied call, not for {d['person']}'s own." if d["action"] == "override" else "")]
    return [_item("The fixed rules gave no confidence, because "
                  + ("no call was supplied." if v else "they need a marker result for one cluster."))]


def _on_record(case: Case, book: Book) -> list[Item]:
    """The reason codes, as their sentences. They describe the supplied call, so they wait until it may be named."""
    codes = () if view.blind(case, book) else case.decision.get("codes", ())
    return [_item("On record when this was decided: " + " ".join(decisions.REASON_CODES[c] for c in codes))] if codes else []


def _again(v: Mapping[str, Any]) -> str:
    return f"It comes from fixed rules, which {'asked' if v['verify'] else 'did not ask'} for a re-check."


def _seen(r: Records, unit: str, at: str, here: Case | None) -> list[Item]:
    """Whether the supplied call was on show before this decision: someone asked, or an earlier decision ended its hiding."""
    if not r.book.supplied(unit):
        return []
    on_it = [c for c in r.cases if unit in units_of(c.subject)]
    asked = min((e.at for c in on_it for e in c.of("revealed") if e.at <= at), default="")
    earlier = min((_at(c) for c in on_it if c is not here and _called(c) and c.decision["action"] != "defer" and _at(c) <= at), default="")
    if asked and not (earlier and earlier < asked):
        return [_item(f"The supplied call was first shown on {when(asked)}, before this decision.")]
    if earlier:
        return [_item(f"The supplied call has not been hidden since {when(earlier)}, when an earlier decision was signed.")]
    return [_item("Nobody is recorded as asking to see the supplied call before this decision"
                  + (", so it is not given here." if unit in r.book.hidden else "."))]


def _changed(case: Case, book: Book) -> list[Item]:
    """Whether the study still says what the signed case rests on."""
    now, moved = _now_reads(case, book), view.calls_changed(case, book)
    first = [_item(f"The cell type of {_and(moved)} has changed since this was signed. This reading rests on it, so it "
                   "needs another look.")] if moved else []
    if not now and case.opened["evidence"] == book.fingerprint:
        return first
    return [*first, _item("The study has changed since this was signed. Everything here is worded as it was then, and no test was run "
                  "again for this report.", *(now or ["Nothing this case rests on reads differently now, apart from tests, "
                                                      "which were not repeated."]))]


def _now_reads(case: Case, book: Book) -> list[str]:
    """What the signed case cites that the study words differently today."""
    d, out = case.decision, []
    for i, then in d["facts"].items():
        if i.startswith(("test:", "quote:", "note:")):
            continue                         # not in the study's results, and a report repeats no test
        try:
            now = book.get(i).text
        except Hidden:
            continue
        except UnknownEvidence:
            now = "this is no longer in the study."
        if now != then:
            out.append(_safe(f"Then: {then} Now: {now}", book, case))
    now_v = verdict_of(book, case.subject)
    if d["verdict"] and d["verdict"] != now_v and not view.blind(case, book):
        out.append("There is no supplied call with a confidence any more." if not now_v.get("band") else
                   f"The supplied call is now {plain(now_v['label'])}, with confidence {now_v['band']}. {_again(now_v)}")
    return out


def _lab_note(r: Records, unit: str, d: Mapping[str, Any], at: str, note_id: str = "") -> Note | None:
    """The lab note kept with a decision: a call of the biologist's own, or what they checked before accepting.
    Only the study's list of calls holds a note's ID, so an older one is found by the words it was saved with."""
    if note_id:
        return memory.get_note(note_id, tools.memory_base_dir())
    said = {"override": f"{unit} is {d['label']} (the biologist's call)",
            "accept": f"{unit} is {d['label']}: {d['basis']}"}.get(d["action"], "")
    return next((n for n in r.notes if plain(n.claim) == plain(said) and n.scope_ref.cluster == unit
                 and n.scope_ref.dataset == r.book.study.id and n.created_at >= at), None)


def _disagreement(d: Mapping[str, Any], case: Case | None, note: Note | None, book: Book, analysis: str) -> list[Item]:
    """Everything on record that speaks against a decision, whoever or whatever said it."""
    out, held = [], [*d.get("disagreement", ())]
    supplied = plain(d.get("verdict", {}).get("label") or (case and book.supplied(case.subject)) or "") if \
        ANALYSES[analysis].has_label else ""
    if d["action"] == "override" and supplied and not book.same_type(d["label"], supplied):
        out.append(_item(f"{d['person']}'s own call, {plain(d['label'])}, differs from the supplied call, {supplied}."))
    said = {o.data["text"]: o.data["state"] for o in case.objections()} if case else {}
    blind = bool(case) and view.blind(case, book)
    out += [_item(view.held_back(blind) if blind and t in said else t if t in said else _safe(t, book, case)) for t in held]
    out += [_item(f"{'An objection that held up' if s == 'stands' else 'An objection that was not settled'}: "
                  + (view.held_back(blind) if blind else t))
            for t, s in said.items() if s != "answered" and t not in held]
    if case and (n := len({i for x in view.searches(case)[0] for i, q in x.quotes.items() if q["stance"] == "against"})):
        out.append(_item(f"{n} quote{' speaks' if n == 1 else 's speak'} against what the papers were asked. "
                         "Papers, below, gives each with its question."))
    where = f"From the papers collected for this study, version {v}." if (v := d.get("papers", {}).get("corpus")) else ""
    out += [_item(f"A paper held disagrees with this call: {_cite(c)}", where) for c in (note.tension.dissent if note else ())]
    if note and (since := memory.compared_since(note)):
        had = {c.pmid for c in note.tension.dissent}
        out += [_item(f"A paper collected after this call disagrees with it: {_cite(c)}", f"From the papers held today, version {since.papers}.")
                for c in since.dissent if c.pmid not in had]
    return out


# ----------------------------------------------------------------------- what was tried
RIVAL = {"rival:argued_against": "Its reference markers were measured and none is a marker here, which speaks against it.",
         "rival:ambiguous": "Some of its reference markers are markers here too, so the signal is mixed.",
         "rival:undecidable": "Too few of its reference markers were measured to tell."}


def _at_build(book: Book, units: Iterable[str]) -> list[Item]:
    """What the build itself set against a supplied call, and what the markers said of it. No case is needed for that."""
    return [_item(f"{plain(d.outcome)} was set against the supplied call, {plain(book.supplied(u))}, when the study was built. {RIVAL[d.rule]}",
                  book.markers_of(d.outcome, u).text if book.listed(d.outcome) else "")
            for u in units if u in book.builds and u not in book.hidden
            for d in book.builds[u].record.decisions if d.rule in RIVAL]


def _considered(case: Case, book: Book) -> list[Item]:
    """Each explanation and where the tests left it, then whether the search for more was finished."""
    xs, steps = case.decision["standing"] if case.signed else case.standing(), [s.data for s in case.of("step")]
    out = []
    for x in xs:
        why, by = x["reason"] and x["status"] in ("untested", "could not be tested"), view.author(x["id"], case)
        out.append(_item(_safe(f"{x['name']}{' (technical cause)' if x['technical'] else ''}: {OPEN_POINT.get(x['status'], x['status'])}. "
                               f"{x['explains']}", book, case, by),
                         *(_fact(i, book, case, by) for i in x["evidence"]),
                         _safe(f"Why it was not tested: {x['reason']} {view.NOT_CHECKED}", book, case, by) if why else ""))
    if not case.signed and case.opened["evidence"] != book.fingerprint:
        out.append(_item("The study has changed since this case was opened, so what was found may no longer hold."))
    if steps and steps[-1]["name"] != "ready":
        out.append(_item("The work on this had not finished, so this may not be everything."))
    elif steps and steps[-1].get("ended") not in (None, "", "finished"):
        out.append(_item(f"The search for explanations ended early: {steps[-1]['ended']}. What was found is kept."))
    elif xs and not steps:
        out.append(_item("These came up one at a time. No full search for explanations was run."))
    return out


def _tests(case: Case, book: Book) -> list[Item]:
    names = {x["id"]: _safe(x["name"], book, case, view.author(x["id"], case)) for x in case.standing()}
    return [_item(*_test(e, names, book, case)) for e in case.of("test")]


def _test(e: Entry, names: Mapping[str, str], book: Book, case: Case) -> tuple[str, ...]:
    d, r = e.data, e.data["result"]
    try:
        card = tests_library.get(d["test"]).CARD
    except tests_library.CannotRun:          # retired since
        card = None
    if card is None or card.version != r["version"]:
        right = "not measured for the version used here"
    elif q := card.rates:
        right = q.sentence()
    else:
        right = "not measured"
    given = dict(d["params"]) | {k: v for k, v in r["settings"] if card and k in card.params and k not in d["params"]}
    fell = {m: [names.get(k, "the objection it was run for") for k, got in d["marks"].items() if got == m] for m in MARK}
    asked = f"{_question(d['test'])} {ANSWER[r['outcome']]}."
    if view.gives_away(e, book, case):                               # whoever chose it knew the call
        return asked, view.found(e, book, case), f"How often it is right: {right}"
    unsaid = view.hushed(book, case, view.chose(e, case))
    return (asked, view.cut(plain(r["summary"]), unsaid),
            view.unnamed("It would need: " + "; ".join(map(plain, r["missing"])), unsaid) if r["missing"] else "",
            " ".join(f"{MARK[m]}: {'; '.join(xs)}." for m, xs in fell.items() if xs),
            view.unnamed(f"Run on {'; '.join(f'{SETTING.get(k, plain(k))} {_value(v)}' for k, v in given.items())}.", unsaid) if given else "",
            f"How often it is right: {right}")


def _value(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(map(_value, v))
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return pretty_set(v) if str(v).startswith("HALLMARK_") else plain(str(v))


def _question(test: str) -> str:
    """The question a test asks; anything that is not a test, such as an experiment, as it was written."""
    try:
        return tests_library.get(test).CARD.question
    except tests_library.CannotRun:
        return plain(test)


def _donors(cases: list[Case], book: Book) -> list[Item]:
    """What the codes in the results stand for, when a result names one."""
    said = {w.strip(".,;:()") for c in cases for e in c.of("test") for w in e.data["result"]["summary"].split()}
    codes = sorted(said & set(Bench(book.study, book).donors.values()))
    return [_item(f"Donors go by a code here, such as {codes[0]}, so that nobody is named.")] if codes else []


def _failed(case: Case, book: Book) -> list[Item]:
    """Tests the Challenger asked for that could not be run at all, which is not the same as one that could not tell."""
    out = []
    for n in case.of("note"):
        if n.by == "code":
            test, asked, why = n.data["text"].partition(", asked for by the challenge, could not run: ")
            why = _safe(f"{plain(why).split('; known: ')[0].rstrip('.')}.", book, case, "challenger")
            out.append(_item(f"{_question(test)} The Challenger asked for this. It could not run: {why}" if asked else
                             _safe(plain(test), book, case)))
    return out


def _against(case: Case, book: Book) -> list[Item]:
    """Each objection and whether it stood. The Challenger is told the call, so while it is hidden no wording is given."""
    ran, blind = {e.data["id"]: e.data for e in case.of("test")}, view.blind(case, book)
    out = []
    for o in (o.data for o in case.objections()):
        under = [] if blind else [_fact(i, book, case, "challenger") for i in o["evidence"]]
        under += [f"Tested by: {_question(ran[i]['test'])} {ANSWER[ran[i]['result']['outcome']]}."
                  for i in o.get("answered_by", ()) if i in ran]
        if o["state"] == "open" and not blind:
            by = _question(o["settled_by"])                             # a test's question is written by code
            under.append("What would settle it: " + by + f" {view.NOT_CHECKED}" * (by == plain(o["settled_by"])))
        if o["state"] != "answered" and not blind:
            under.append(f"It would be withdrawn if: {o['withdraw_if']} {view.NOT_CHECKED}")
        out.append(_item(f"{OBJECTION[o['state']]}: {view.held_back(blind) if blind else o['text']}", *under))
    said = case.of("challenge_status")
    return out + ([_item(said[-1].data["text"])] if said else [])


def _open(case: Case, book: Book, every: bool) -> list[Item]:
    """What is still open. ``every``: with the explanations and objections, which an earlier case shows further up."""
    asked = case.of("open_question")
    out = [_item(*(_safe(f"{lead}{q.data[k]} {view.NOT_CHECKED}", book, case, q.by) for lead, k in (
        ("", "question"), ("Why: ", "why_open"), ("What would settle it: ", "settled_by")))) for q in asked]
    return out + [_item(p) for p in (view.open_points(case, book, filed=False) if every else ())]


# ------------------------------------------------------------------------------- papers
def _papers(case: Case, book: Book) -> list[Item]:
    """Every question the papers were asked, what was quoted for it and how the search ended."""
    done, waiting = view.searches(case)
    return [_search(case, book, x) for x in done] + [
        _item("Asked, but not looked up: " + " ".join(view.questions(q, book, case))) for q in waiting]


def _search(case: Case, book: Book, x: view.Search) -> Item:
    said = x.end.data["text"] if x.end else "This search had not finished."
    question, *under = view.questions(x.asked, book, case) or [""]
    under += [f"{STANCE[q['stance']]}: {_fact(i, book, case, 'literature_reviewer')} "
              + q["citation"].removesuffix(f" [{q['paper']}]") for i, q in x.quotes.items()]
    under += [f"Searched in the papers collected for this study, version {x.end.data['papers']}."] if x.end and x.end.data.get("papers") else []
    return _item(question, *under, said) if question else _item(said, *under)


def _looked_up(note: Note | None) -> list[Item]:
    """What the papers held said about the lab note kept with a decision. Nothing when nobody looked."""
    state = lookup_state(note.tension) if note else Resolution.NOT_LOOKED_UP
    if state is Resolution.NOT_LOOKED_UP:
        return []
    held = f" (version {note.tension.papers})" if note.tension.papers else ""
    return [_item(f"The lab note kept with this decision was compared with the papers held{held}.",
                  *(f"Agrees: {_cite(c)}" for c in note.tension.agree), *(f"Disagrees: {_cite(c)}" for c in note.tension.dissent),
                  "They say nothing about it. The literature here is thin." if state is Resolution.NOT_FOUND else "")]


def _cite(c: Citation) -> str:
    return f"{c.title.rstrip('.')}.{f' {c.year}' if c.year else ''} [{'pmid:' if c.pmid.isdigit() else ''}{c.pmid}]"


# ------------------------------------------------------------------------ once per study
def _measured(book: Book) -> tuple[Item, ...]:
    c, panel = conditions_for(book.study), sorted(book.panel.values())
    silent = [g for g in panel if book.where(g) == "no_signal"] if book.builds else []
    out = []
    for field in FIELDS:
        if field != "panel":                 # said below, as genes
            x, name = getattr(c, field), CONDITION.get(field, field.capitalize())
            out.append(_item(f"{name}: {x.value} ({KNOWN_BY[x.provenance]})" if x.known else f"{name}: unknown"))
    out.append(_item(_samples(book.study)))
    out.append(_item(f"jazzPanda gave {len(panel) - len(silent)} of the panel's {len(panel)} genes to a cluster." if book.builds else
                     f"The panel has {len(panel)} genes. This study has no marker result, so which of them mark a cluster "
                     "is not known."))
    if book.left_out:
        out.append(_item(f"Measured by the instrument, but left out of this analysis: {len(book.left_out)}.",
                         _list(sorted(book.left_out))))
    if silent:
        out.append(_item(f"Measured, but given to no cluster by jazzPanda: {len(silent)}.", _list(silent)))
    out.append(_item(("Any other gene outside the panel" if book.left_out else "A gene outside the panel")
                     + " was never measured. Not seeing " + ("any of these genes" if silent or book.left_out else "it")
                     + " says nothing."))
    return tuple(out)


def _samples(study: Study) -> str:
    adapter = platforms.for_study(study)
    if (n := len(adapter.samples(study))) < 2:
        return f"Samples: {n}."
    try:
        return f"Samples: {n}, {CLUSTERED[adapter.clustering_mode(study)]}."
    except UndeclaredClustering:
        return f"Samples: {n}. How they were clustered was not recorded."


def _check(r: Records) -> tuple[Item, ...]:
    checks, book, lost = view.study_checks(r.book.study.id), r.book, _lost(r, STUDY, MARKERS)
    if not checks:
        return (_item(f"A check was made, but case {lost[0]} could not be read." if lost else
                      "Not done: nobody has checked whether the calls fit together across the study."),)
    out, cases = [x for c, _ in checks for x in _altered(c)], {c.id: c for c, _ in checks}
    for f in view.study_flags(book.study.id):
        case, who = cases[f["case"]], f"{', '.join(f['clusters']) or 'The whole study'} ({plain(f['kind'])}): "
        if told := view.flag_hides(f, book):
            out.append(_item(who + view.held_back(told)))
        else:
            out.append(_item(f"{who}{f['text']} {view.NOT_CHECKED}", *(_fact(i, book, case) for i in f["evidence"])))
    return (*out, *(_item(f"{said} Done on {when(_at(c))}." + " The study has changed since, so it is out of date."
                          * (c.opened["evidence"] != book.fingerprint)) for c, said in checks))


def _papers_held(study: Study, cases: list[Case]) -> tuple[Item, ...]:
    try:
        corpus = held(study)
    except CorpusUnavailable:
        why = none_held(study)
        if any(c.of("quote") for c in cases):
            why = "No papers are held for this study now" if why == NONE_COLLECTED else why
            return (_item(f"{why}. The quotes above were checked against the papers when they were added."),)
        return (_item(f"Not checked: {why[0].lower() + why[1:]}."),)
    v = corpus.version
    return (_item(f"Papers held for this study: {len(corpus.records)}"
                  + (f", collected on {v.built_at[:10]}" if v and v.built_at else "")
                  + (f" (version {v.content_hash})" if v else "") + "."),)


def _made(r: Records) -> tuple[Item, ...]:
    """What another lab would need to know to trust or repeat this. Prompts and conversation stay out."""
    book, cases = r.book, r.cases
    runs = [e.data for c in cases for e in c.of("run")]
    tests = sorted({(t.data["test"], t.data["result"]["version"]) for c in cases for t in c.of("test")})
    out = [_item(f"Evidence fingerprint: {book.fingerprint[:16]}. It changes when a result, a supplied call, a marker list, the "
                 "panel, or the cells and expression that the tests read change.")]
    if r.unread:
        out.append(_item(f"Case files that are missing or too damaged to read, so nothing in them is reported: {', '.join(r.unread)}."))
    if cases:
        app = sorted({c.opened["panoscope"] for c in cases if c.opened.get("panoscope")})
        out.append(_item(f"Case workflow: version {', '.join(sorted({c.opened['flow'] for c in cases}))}"
                         + (f", in Panoscope {', '.join(app)}" if app else "") + "."))
    if tests:
        out.append(_item("Tests used, all from the approved list:", *(f"{plain(t)}, version {v}" for t, v in tests)))
    lead = {e.kind for c in cases for e in c.entries if e.by == "case_lead"}
    if lead:                                 # its runs are in the conversation, which stays out of the report
        did = [w for k, w in (("explanation", "put forward explanations"), ("test", "ran tests")) if k in lead]
        out.append(_item(f"The Case Lead, the model in the conversation, {_and(did or ['started work'])} here. Its model, "
                         "instructions and cost are kept with the conversation, not with the case."))
    cut, going = (sorted({(e.by, e.data["model"], e.data["prompt"]) for c in cases if (c.id in r.busy) is now for e in c.cut_short()})
                  for now in (False, True))
    if going:
        out.append(_item("Models still at work when this report was made. What they add after that is not in it.", *(
            f"{_role(who)}: model {model}, instructions {prompt}" for who, model, prompt in going)))
    if cut:
        out.append(_item("Models whose work was cut short, because the case was signed or the app was closed. What they had written is "
                         "in the case; their steps and cost are not.", *(
                             f"{_role(who)}: model {model}, instructions {prompt}" for who, model, prompt in cut)))
    if not runs:
        return (*out, *(() if cut or going else (_item(f"No {'other ' if lead else ''}model worked on any case."),)))
    roles = sorted({x["role"] for x in runs})
    used = sorted({(x["role"], x["model"] or "not recorded", x["prompt"], x["skills"].get("fingerprint") or "none")
                   for x in runs})
    out.append(_item("Models used. A fingerprint changes when the instructions do.", *(
        f"{_role(who)}: model {model}, instructions {prompt}, skills {skills}" for who, model, prompt, skills in used)))
    if libraries := sorted({f"{k} {v}" for x in runs for k, v in (x.get("libraries") or {}).items()}):
        out.append(_item(f"Run with: {', '.join(libraries)}."))
    known = [x["usd"] for x in runs if x["usd"] is not None]
    out.append(_item((f"These runs cost US${sum(known):.2f}" + (
        f", not counting {len(runs) - len(known)} whose cost is not known" if len(known) < len(runs) else "") + "."
        if known else "The cost of these runs is not known.") + " The conversation and the wording checks are not in this sum."))
    out.append(_item("The tools these agents use give them sentences about genes, clusters, tests and papers, never a single cell, "
                     "its position or an image."))
    out.append(_item("Code also reads every request of these agents before it is sent. It stops one that holds an image, a file, "
                     "or anything that looks like a key, a file path, a cell ID, a position, a table of cells, an email address, a patient's number, "
                     "or the name of the study, a sample or a person. It knows the usual forms of these, not every form.",
                     *(f"Stopped {n} time{'' if n == 1 else 's'}: {kind}" for kind, n in
                       sorted(Counter(k for x in runs for k in x["never_sent"]).items()))))
    if left := sorted({w for x in runs for w in x["without"]}):
        out.append(_item("Some runs were part of an evaluation, with these safeguards switched off: "
                         f"{', '.join(map(plain, left))}."))
    if "hiding" not in left:
        out += [_item(f"Panoscope leaves {LEFT_OUT[who]} out of what it writes for the {_role(who)}." + (
            " A question put to it is passed on as it was written." if who in GIVEN_WORDS else "")) for who in roles if who in LEFT_OUT]
        out += [_item(x) for x in _told(r, roles)]
    return tuple(out)


def _told(r: Records, roles: list[str]) -> list[str]:
    """Where a question that was passed on names the very call its reader was not told."""
    book, found = r.book, {}
    for c in r.cases:
        said = [("investigator", n.data["asked"]) for n in c.of("note") if "asked" in n.data]
        said += [("literature_reviewer", q.data["question"]) for q in c.of("literature_question") if q.by != "investigator"]
        for who, text in said:
            for u in units_of(c.subject):
                if who not in roles or u in book.hidden or not (label := book.supplied(u)):
                    continue
                band = book.builds[u].verdict.band if u in book.builds else ""
                told = ["the supplied call"] * (label in kinds_in(text, book)) + ["its confidence"] * bool(
                    band and re.search(rf"\b{re.escape(band)}\b", text) and "confiden" in text.lower())
                if told:
                    found.setdefault((who, u), dict.fromkeys(told)).update(dict.fromkeys(told))
    return [f"The question put to the {_role(who)} about {u} named {_and(list(what))}." for (who, u), what in sorted(found.items())]


# ------------------------------------------------------------------------------- wording
def _item(text: str, *under: str) -> Item:
    """One line each, so nothing anyone typed can pass for a heading or for another entry."""
    return Item(" ".join(text.split()), tuple(" ".join(u.split()) for u in under if u))


def _fact(fid: str, book: Book, case: Case, by: str = "investigator") -> str:
    """What an evidence ID says: as signed, else as the case stored it, else as the study has it now. ``by`` cited it."""
    kept = {e.data["id"]: e.data["result"]["summary"] for e in case.of("test")}
    kept |= {q.data["id"]: quote_fact(q.data, ()).text for q in case.of("quote")}
    kept |= case.decision["facts"] if case.signed else {}
    if fid.partition("@")[0] in ("label", "band") and fid.partition("@")[2] in book.hidden:
        kept.pop(fid, None)
    if fid.startswith("note:"):
        n = memory.get_note(fid.removeprefix("note:"), tools.memory_base_dir()) if fid not in kept else None
        said = kept.get(fid) or n and view.says(fid, book)
        return view.fact(fid, f"The lab's own judgement, not a measurement: {plain(said)}", book, case, by) if said else GONE
    try:
        text = kept[fid] if fid in kept else book.get(fid).text
    except Hidden:
        text = view.says(fid, book)
    except UnknownEvidence:
        return GONE
    said = view.fact(fid, text, book, case, by)
    return plain(said) if fid.startswith("test:") else said


def _and(xs: list[str]) -> str:
    return " and ".join([", ".join(xs[:-1]), xs[-1]] if len(xs) > 1 else xs)


def _role(name: str) -> str:
    return name.replace("_", " ").title()


def _list(genes: list[str], most: int = 60) -> str:
    # ponytail: a whole-transcriptome study could name thousands; the count above is always complete
    return ", ".join(genes[:most]) + (f" and {len(genes) - most} more" if len(genes) > most else "")
