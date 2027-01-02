"""A case and the study board, as text built from entries. No model writes any of this.

The same text serves an agent's reading, the summary that replaces a long history, and the
record a person reads, so the three cannot tell different stories.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from panoscope.agent import memory, tools
from panoscope.agents.evidence import Book, Hidden, UnknownEvidence, plain, pretty_set
from panoscope.agents.words import UNIT, ids, kinds_in, units_in
from panoscope.analyses import ANALYSES
from panoscope.cases.store import OBJECTION, Case, Entry, slug, units_of
from panoscope.data.study import NOT_YET_CALLED, Study
from panoscope.pipeline import decisions, store
from panoscope.reference import view as ref_view

TAKEN_BACK = "The decision was taken back."
SIGNED_AS = {"accept": decisions.ACCEPTED, "override": decisions.OVERRIDDEN, "defer": decisions.DEFERRED}

OUTCOME = {"supports": "supports this doubt", "argues_against": "argues against this doubt",
           "cannot_tell": "cannot tell"}
#: Said after each sentence that an agent filed and nobody read again. A reply and an objection are read by the Claim Checker.
NOT_CHECKED = "(the agent’s reasoning, not checked)"


def test_line(e: Entry) -> str:
    d, r = e.data, e.data["result"]
    marks = "; ".join(f"{k} {v}" for k, v in d["marks"].items())
    lacks = f" It would need: {', '.join(r['missing'])}." if r["missing"] else ""
    return f"[{d['id']}] {d['key']}: {OUTCOME[r['outcome']]}. {r['summary']}{lacks} ({marks})"


def view_line(d: Mapping[str, Any], sample: str = "") -> str:
    """A kept view in words: what was drawn, and how the pictures were set. ``sample`` is another name for the one shown."""
    drawn = [pretty_set(x) if d["view"] == "pathways" else x for x in d["subject"]]
    how = [f"in bins of {d['bin_um']} µm", "on one colour scale" if d["one_scale"] else ""] if d["bin_um"] else ["cell by cell"]
    return ", ".join(filter(None, (", ".join(drawn), *how, f"sample {sample or d['sample']}" if d["sample"] else "")))


def one_line(text: Any) -> str:
    """Free text on one line, so that it cannot pass for a line, or a closing quote mark, that only code writes."""
    return " ".join(str(text).split()).replace("“", '"').replace("”", '"')


#: Which hidden calls a writer was told (``Session.desk``): that of the case's own cluster, and those of the others. Anybody else, such
#: as the biologist, the Case Lead, a paper or code, was told none, so a cell type they name is a guess.
TOLD = {"investigator": (False, True), "challenger": (True, False), "study_auditor": (True, True)}


def names_hidden(text: str, book: Book, case: Case | None, by: str = "investigator") -> set[str]:
    """The clusters whose supplied label this text gives away, though its reader has not been shown it.

    Only somebody who was told a label can give it away. Holding a guess back would tell that it is right. ``by`` says whose words these
    are. On another cluster than the case's own, it takes the cluster and its label together. With no ``case``, every cluster is another."""
    own, others = TOLD.get(by, (False, False))
    if not book.hidden or not (own or others) or not (kinds := kinds_in(text, book)):
        return set()
    mine = set(units_of(case.subject)) if case else set()
    told = {u for u in book.hidden if book.supplied(u) in kinds}
    return (told & mine if own else set()) | ((told - mine) & units_in(text, book) if others else set())


def unsaid(book: Book, case: Case) -> set[str]:
    """The clusters that this case never names where somebody speaks who was told their calls, because what it says tells what one of them
    is called. "Signal from the B cells next to it" does, and a test of that against c6 would tell which one is meant. An open question is
    read beside the explanations it belongs to, so a cell type in one and a cluster in the other tell as much as both in one."""
    if not book.hidden:
        return set()
    xs = {e.data["id"]: e.data for e in case.of("explanation")}
    out: set[str] = set()
    for e in (e for kind in ("explanation", "open_question", "literature_question") for e in case.of(kind)):
        read = [e.data, *(xs[i] for i in e.data.get("explanations", ()) if i in xs)]
        text = " ".join(str(d.get(k, "")) for d in read for k in ("name", "explains", "question", "why_open", "settled_by"))
        if any(d.get("technical") for d in read):                                      # about another cluster, whether it says so or not
            out |= {u for u in book.hidden if book.supplied(u) in kinds_in(text, book)}
        else:
            out |= names_hidden(text, book, case, e.by)
    return out - set(units_of(case.subject))


def hushed(book: Book, case: Case | None, by: str) -> set[str]:
    """:func:`unsaid`, for the words of ``by``. Nobody who was told no call can give one away by naming a cluster."""
    return unsaid(book, case) if case and TOLD.get(by, (False, False))[1] else set()


def keeps_back(fid: str, text: str, book: Book, case: Case) -> bool:
    """Would the wording kept when a case was signed give this reader a call that they have not been shown?"""
    try:
        book.get(fid)
    except Hidden:
        return True
    except UnknownEvidence:
        pass
    return bool(names_hidden(text, book, case))


def unnamed(text: str, units: Iterable[str]) -> str:
    """The text without these clusters' IDs. The facts stay; which cluster they are about does not."""
    if not (units := set(units) & set(UNIT.findall(by_number := ids(text)))):
        return text
    name = rf"\b(?:clusters? )?(?:{'|'.join(sorted(units))})\b"
    return re.sub(name, "another cluster", re.sub(rf"{name} cells\b", "cells of another cluster", by_number, flags=re.I), flags=re.I)


def cut(text: str, units: Iterable[str]) -> str:
    """:func:`unnamed`, which says so when it took a name out."""
    out = unnamed(text, units)
    return out if out == text else f"{out} (Which cluster is not said, because nobody has asked to see its supplied call yet.)"


#: What stands in the place of a text that names a hidden label, or that was written by someone who had seen it.
HELD = "Held back until somebody asks to see the supplied call of {}: it may give it away."
_HELD = HELD.partition("{")[0]


def held_back(units: Iterable[str]) -> str:
    return HELD.format(" and ".join(sorted(units)))


def safe(text: str, book: Book, case: Case | None, by: str = "investigator") -> str:
    """A sentence as its reader may see it. What tells the call on the case's own cluster is held back whole. When it is the call on another
    one, only that cluster's ID is taken out: the numbers stay, and naming it beside a cell type would tell."""
    told = names_hidden(text, book, case, by)
    mine = told & set(units_of(case.subject) if case else ())
    return held_back(mine) if mine else cut(text, told | hushed(book, case, by))


def _instead(told: set[str], book: Book, case: Case) -> str:
    """What stands in the place of a fact or a test. It names the cluster to look at first, unless the case says what that one is called."""
    known = unsaid(book, case)
    return held_back({"another cluster" if u in known else u for u in told})


def fact(i: str, text: str, book: Book, case: Case, by: str = "investigator") -> str:
    """A fact that ``by`` cited, as its reader may see it. One that gives a call away is held back whole: without the cluster's ID it would
    still say the cell type, beside other facts on that cluster."""
    if e := next((e for e in case.of("test") if e.data["id"] == i), None):
        return found(e, book, case)
    told = names_hidden(f"{i} {text}", book, case, by) | ({i.partition("@")[2]} if text.startswith(_HELD) else set())
    return _instead(told, book, case) if told else cut(text, hushed(book, case, by))


def author(i: str, case: Case) -> str:
    """Who put this explanation forward, or raised this objection, by its ID."""
    return next((e.by for e in (*case.of("explanation"), *case.of("objection")) if e.data["id"] == i), "code")


def questions(asked: str, book: Book, case: Case) -> list[str]:
    """What the papers were asked, a line for each question. Code writes the case's own out of what the Investigator put forward, with
    whatever an earlier case left to ask."""
    by = {q.data["question"]: q.by for c in case.line() for q in c.of("literature_question")}
    return [safe(q, book, case, by.get(q.removeprefix(ALSO), "investigator")) for q in asked.splitlines()]


def put_off(study: Study, unit: str, saved: Mapping[str, Any], book: Book) -> str:
    """Why a cluster was put off, read beside its name. The person's own words are shown as they were typed. Questions that an agent left
    open are read as it wrote them, in the case that was signed with them: a later one does not know them."""
    reason = saved.get("reason") or ""
    case = next((c for c in Case.all(study.id) if c.signed and c.entries[-1].at == saved.get("at") and unit in units_of(c.subject)), None)
    return waits_for(unit, reason, book, case)


def waits_for(unit: str, reason: str, book: Book, case: Case | None) -> str:
    """:func:`put_off`, by whoever holds the case that was signed. Without one it dates from version 2, where every call was on show."""
    if case is None:
        return held_back({unit}) if unit in names_hidden(f"{unit}: {reason}", book, None) else safe(reason, book, None)
    return safe(reason, book, case, "investigator" if reason.endswith(NOT_CHECKED) else "biologist")


def flag_hides(f: Mapping[str, Any], book: Book) -> set[str]:
    """The hidden calls that a flag of the study check gives away. The Study Auditor knows every call, and a flag is read beside the
    names of its clusters and with its evidence."""
    return names_hidden(" ".join([f"{', '.join(f['clusters'])}: {f['text']}", *(f"{i} {says(i, book)}" for i in f["evidence"])]), book, None)


def chose(e: Entry, case: Case) -> str:
    """Whose choice a test was, for :func:`names_hidden`. When two chose it, each was a guess to what the other had been told."""
    by = {p.by for p in case.of("prediction") if p.data["key"] == e.data["key"]} or {e.by}
    return by.pop() if len(by) == 1 else "code"


def gives_away(e: Entry, book: Book, case: Case) -> set[str]:
    """The same, for a test. No test reads a label, so only the choice of the test could give one away, by someone who knew it."""
    by, mine = chose(e, case), set(units_of(case.subject))
    return names_hidden(test_line(e), book, case, by) & mine | names_hidden(e.data["key"], book, case, by) - mine


def found(e: Entry, book: Book, case: Case) -> str:
    """What a test found, as its reader may see it."""
    told = gives_away(e, book, case)
    return _instead(told, book, case) if told else cut(e.data["result"]["summary"], hushed(book, case, chose(e, case)))


def case_text(case: Case, book: Book, *, call_only: bool = False, who: bool = True) -> str:
    """The case as its reader may see it. ``call_only`` is the Challenger's view: the call, its evidence and the
    tests, without anyone's reasoning or how far each explanation got. ``who`` says who signed.

    While the call is hidden, the wording of every objection to it is held back: the Challenger saw the call."""
    first = f"Case {case.id}: {ANALYSES[case.analysis].question} Subject: {case.subject}."
    return "\n".join([first, *(_call_and_evidence(case, book) if call_only else _case_lines(case, book, who))])


def says(i: str, book: Book) -> str:
    """What a cited fact says now, or why it says nothing. So a lab note that was taken back since stops neither a signature
    nor a challenge, and is never shown as if it still held."""
    from panoscope.agent import memory
    from panoscope.agent.tools import memory_base_dir

    try:
        return (book.lab_note(i) if i.startswith("note:") else book.get(i)).text
    except Hidden:
        return held_back({i.partition("@")[2]})
    except UnknownEvidence as e:
        n = memory.get_note(i[5:], memory_base_dir()) if i.startswith("note:") else None
        return (f"“{n.claim}” ({n.author}). It does not count here now: {str(e).split(' is no evidence here: ')[-1]}" if n else
                f"This can no longer be read: {e}")


def _call_and_evidence(case: Case, book: Book) -> list[str]:
    ids, out = [i for e in case.of("explanation") for i in e.data["evidence"]], []
    done = decisions.current(book.study.id, book.study.dir.parent)
    for u in units_of(case.subject):
        for fid in (f"label@{u}", f"band@{u}"):
            try:
                out.append(f"[{fid}] {book.get(fid).text}")
            except UnknownEvidence:
                pass
        if (now := decisions.call(done, u)) and plain(now) != plain(book.supplied(u)):
            out.append(f"The biologist has replaced that label. The call to challenge is: {u} is {plain(now)}.")
    out += [f"[{i}] {says(i, book)}" for i in dict.fromkeys(ids)]
    out += [f"[{e.data['id']}] {e.data['key']}: {OUTCOME[e.data['result']['outcome']]}. {e.data['result']['summary']}"
            for e in case.of("test")]
    kept = [x for x in out if not names_hidden(x, book, case)]
    lost = f"{len(out) - len(kept)} line(s) name the supplied label of a cluster that is still hidden, and are held back."
    return kept + [lost] * (len(kept) < len(out))


def _case_lines(case: Case, book: Book, who: bool) -> list[str]:
    def said(text: str, by: str) -> str:
        return safe(text, book, case, by)

    def explained(x: dict[str, Any], by: str) -> str:
        on = [i for i in x["evidence"] if not names_hidden(i, book, case, by)]
        return said(f"- {x['id']} {one_line(x['name'])}{' (technical)' if x['technical'] else ''}: {x['status']}. {one_line(x['explains'])} "
                    f"Rests on {', '.join(on) or 'evidence that is held back'}."
                    + (f" Not tested because: {one_line(x['reason'])}." if x["reason"] else ""), by)

    out, xs = [], case.standing()
    if xs:
        out += ["Explanations:", *(explained(x, author(x["id"], case)) for x in xs)]
    if waiting := {p.data["key"]: "one that is held back" if names_hidden(p.data["key"], book, case, p.by) else
                   unnamed(p.data["key"], hushed(book, case, p.by)) for p in case._pending()}:
        out.append("Predicted, not yet run: " + "; ".join(waiting[k] for k in sorted(waiting)) + ".")
    if tests := case.of("test"):
        out.append("Tests, all of them:")
        out += [f"- {found(e, book, case)}" if gives_away(e, book, case) else
                f"- {cut(test_line(e), hushed(book, case, chose(e, case)))}" for e in tests]
    searched, waits = searches(case)
    for x in searched:
        out += [f"Asked of the papers: {one_line(' '.join(questions(x.asked, book, case)))}"] if x.asked else ["Checked quotes:"] if x.quotes else []
        out += [f"- [{i}] ({q['stance'].replace('_', ' ')}) “{one_line(q['quote'])}” {q['paper']}" for i, q in x.quotes.items()]
        out.append(f"Literature: {one_line(x.end.data['text'])}" if x.end else "Literature: this search has not ended.")
    out += [f"Asked of the papers, but not looked up: {one_line(' '.join(questions(q, book, case)))}" for q in waits]
    out += [f"- Objection {o.data['id']} ({o.data['state']}): "
            + (said(one_line(o.data["text"]), "challenger") if not blind(case, book) else "its wording is held back until the call is shown")
            for o in case.objections()]
    if status := case.of("challenge_status"):
        out.append(f"Challenge: {status[-1].data['text']}")
    if pts := open_points(case, book):
        out.append("Still open:")
        out += [f"- {one_line(p)}" for p in pts]
    if case.signed:                                        # the Investigator may read this, and is never told the call it tests
        d = case.decision
        out.append(f"Signed{' by ' + d['person'] if who else ''}: {d['action']}"
                   + (f", {plain(d['label'])}" if d["label"] and not blind(case, book) else "") + ".")
    return out


def blind(case: Case, book: Book) -> set[str]:
    """The clusters this case is about whose call its reader has not been shown."""
    return book.hidden & set(units_of(case.subject))


def open_points(case: Case, book: Book, filed: bool = True) -> list[str]:
    """What is still open, as this reader may see it. What an agent filed says that nobody checked it; without ``filed`` it is left out.
    An objection is held back whole while the call is hidden: the Challenger saw it."""
    asked = {q.data["question"]: q.by for q in case.of("open_question")}
    xs, out = {f"{x['name']}: ": author(x["id"], case) for x in case.standing()}, []
    for p in case.open_points():
        if p.startswith(tuple(OBJECTION.values())):
            out.append(f"{p.partition(':')[0]}: {held_back(told)}" if (told := blind(case, book)) else p)
        elif p not in asked:
            out.append(safe(p, book, case, next((who for name, who in xs.items() if p.startswith(name)), "code")))
        elif filed:
            out.append(safe(f"{p} {NOT_CHECKED}", book, case, asked[p]))
    return out


def outcome(case: Case) -> str:
    """One line on what a case holds and what it cost."""
    xs, ts, runs = case.standing(), case.of("test"), [r.data for r in case.of("run")]
    unsure = sum(t.data["result"]["outcome"] == "cannot_tell" for t in ts)
    known = [r["usd"] for r in runs if r["usd"] is not None]
    paid = f" US${sum(known):.2f}" + ("" if len(known) == len(runs) else ", with some cost not known") + "." if runs else ""

    def n(k: int, what: str) -> str:
        return f"{k} {what}{'' if k == 1 else 's'}"
    return (f"{n(len(xs), 'explanation')}, {n(len(ts), 'test')}" + (f" ({unsure} could not tell)" if unsure else "")
            + f", {n(len(case.open_points()), 'point')} still open.{paid}")


# --------------------------------------------------------------------------------- the board
def out_of_step(study: Study) -> dict[str, str]:
    """Each cluster whose decision in use is not the one that was signed, with what to do. A file edited by hand does this, or
    two copies of the app that wrote at once. A decision from before cases were kept has nothing to be compared with. A note that
    cannot be read stands here by the name of its file, because it may give a call or take one back."""
    kept = store.load_decisions(study.id, study.dir.parent)           # not the override notes of version 2
    last: dict[str, Case | None] = {}
    for c in Case.all(study.id):
        if ANALYSES[c.analysis].has_label and units_of(c.subject) == (c.subject,):       # a call is saved for one cluster
            if c.signed and c.broken_at() is None:
                last[c.subject] = c
            elif any(e.data.get("text", "").startswith(TAKEN_BACK) for e in c.of("note")):
                last[c.subject] = None
    out = {}
    for u, c in last.items():
        d = kept.get(u)
        if c is None:
            if d is not None:
                out[u] = f"{u}: its decision was taken back, but it is still in use. Reopen it again."
        elif d is None:
            out[u] = f"{u}: its signed decision ({c.id}) is not in use, although nobody took it back. Decide it again."
        elif (d["state"], d.get("label") or "", d.get("by"), d.get("at"), bool(d.get("exclude"))) != (
                SIGNED_AS[c.decision["action"]], c.decision["label"], c.decision["person"], c.entries[-1].at,
                bool(c.decision.get("exclude"))):
            out[u] = f"{u}: the decision in use is not the one that was signed ({c.id}). Reopen it and decide again."
    base, lost = tools.memory_base_dir(), Case.lost(study.id)
    for u, d in kept.items():
        if i := lost.get((f"marker-analysis--{slug(u)}", d.get("at", ""))):
            out[u] = f"{u}: the case it was signed in ({i}) can no longer be relied on. Reopen it and decide again."
        elif d["state"] == decisions.OVERRIDDEN and (n := memory.get_note(d.get("note_id") or "", base)) is not None \
                and (n.subject_cell_type or "").strip() != d["label"]:
            out.setdefault(u, f"{u}: the lab note behind its call gives another cell type now. Reopen it and decide again.")
    return out | {f: f"The note file {f} in the folder corrections cannot be read. It may hold a call, or take one back. Put it "
                     "right from a copy. If there is none, move it out of that folder and look at every call again."
                  for f in memory.damaged_notes(base)}


ALSO = "Also asked: "


def asks(question: str) -> list[str]:
    """The questions in what the papers were asked. Each stands on a line of its own."""
    return [q.removeprefix(ALSO) for q in question.splitlines()]


@dataclass(slots=True)
class Search:
    """One question that the papers were asked. For and against are about the question, so a quote never stands without it."""
    asked: str                             # each question on a line of its own; "" in a case from before this was kept
    quotes: dict[str, dict[str, Any]]      # by ID, with how each bears on this question
    end: Entry | None = None               # None: the case was signed, or the app closed, before it ended

    @property
    def complete(self) -> bool:
        """It ran to its end. One that was stopped, or whose model failed, did not."""
        return self.end is not None and bool(self.end.data.get("complete"))

    def covers(self, question: str) -> bool:
        """Whether it put this question to the papers, alone or along with others."""
        return set(asks(question)) <= set(asks(self.asked))


def searches(case: Case) -> tuple[list[Search], list[str]]:
    """Every search of the papers in a case, and its questions that nobody has looked up yet, here or in a later case."""
    out, waiting = _in_case(case)
    if waiting := [q for q in waiting if not any(x.covers(q) for x in out)]:
        later = [x for c in case.line() if c.id > case.id for x in _in_case(c)[0]]
        waiting = [q for q in waiting if not any(x.covers(q) for x in later)]
    return out, waiting


def _in_case(case: Case) -> tuple[list[Search], list[str]]:
    """The searches and the questions that stand in one case. A search that was cut off and begun again is one."""
    out, now, waiting = [], None, []
    kept = {q.data["id"]: q.data for q in case.of("quote")}
    for e in case.entries:
        if e.kind == "literature_question":
            waiting.append(e.data["question"])
        elif e.kind in ("quote", "literature_status") or (e.kind, e.by) == ("started", "literature_reviewer"):
            asked = e.data.get("question", now.asked if now else "")
            if now is None or now.asked != asked and (now.asked or e.kind == "started"):
                now = next((x for x in out if x.end is None and x.asked == asked), None)
                if now is None:
                    out.append(now := Search(asked, {}))
            if e.kind == "quote":
                now.quotes[e.data["id"]] = e.data
            elif e.kind == "literature_status":
                again = {i: {**kept[i], "stance": how} for i, how in e.data.get("again", {}).items() if i in kept}
                now.asked, now.quotes, now.end = asked, {**again, **now.quotes}, e
                now = None
    return out, waiting


def study_checks(study_id: str) -> list[tuple[Case, str]]:
    """The last check of the whole study that finished, each later one that flagged something before it failed, and the last one,
    with how it ended. What any of them flagged counts: a check that fails takes nothing away. A whole one starts afresh."""
    ended = [(c, c.of("step")[-1].data) for c in Case.all(study_id) if c.is_study_check and c.step == "ready"]
    last = max((n for n, (_, d) in enumerate(ended) if d["ended"] == "finished"), default=-1)
    whole = [(c, d["text"]) for c, d in ended[max(last, 0):last + 1]]
    return whole + [(c, f"A later check did not finish{d['text'].removeprefix('Study check incomplete')}" if whole else d["text"])
                    for n, (c, d) in enumerate(ended) if n > last and (c.of("flag") or n == len(ended) - 1)]


def study_flags(study_id: str) -> list[dict[str, Any]]:
    """What they flagged, with the clusters it concerns and the case it stands in. Found by both, it is named once."""
    def same(f: Mapping[str, Any]) -> tuple[Any, ...]:
        return f["kind"], sorted(f["clusters"])
    out: list[dict[str, Any]] = []
    for c, _ in study_checks(study_id):
        had = [same(f) for f in out]
        out += [{**e.data, "case": c.id} for e in c.of("flag") if same(e.data) not in had]
    return out


@dataclass(frozen=True, slots=True)
class Line:
    unit: str
    hidden: bool                 # the supplied label and confidence are not shown yet
    label: str = ""              # supplied, or the biologist's own once decided
    band: str = ""
    verify: bool | None = None
    decided: str = ""            # "" | accepted | overridden | deferred
    excluded: bool = False       # the biologist keeps it out of the analysis
    by: str = ""
    case: str = ""               # latest case id
    step: str = ""               # opened ... ready, signed
    tests: int = 0
    open_points: int = 0
    out_of_date: bool = False


def hidden_now(study: Study) -> frozenset[str]:
    """Clusters nobody has called and whose supplied label nobody has asked to see. Putting one off is not a call. A cluster that came
    without a label hides nothing."""
    done = decisions.current(study.id, study.dir.parent)
    seen = {u for c in Case.all(study.id) for u in units_of(c.subject) if c.of("revealed")
            or (c.signed and c.decision["action"] != "defer" and ANALYSES[c.analysis].has_label)}
    return frozenset(u for u in study.unit_labels if study.label_for(u) != NOT_YET_CALLED and not decisions.call(done, u) and u not in seen)


def undecided(study: Study) -> list[str]:
    """Clusters without a call by the biologist: never looked at, or put off."""
    done = decisions.current(study.id, study.dir.parent)
    return [u for u in study.units if not decisions.call(done, u)]


def rests_on(book: Book, units: tuple[str, ...] = ()) -> str:
    """A result about cell types is only as good as the calls behind it: those of ``units``, or of every cluster.
    It names clusters, never what they are called."""
    asked = units or book.units
    waits = [u for u in undecided(book.study) if u in asked]
    lines = [x for x in board(book) if x.unit in asked]
    again, out = [x.unit for x in lines if x.verify], [x.unit for x in lines if x.excluded]
    return (f"This result uses the cell type of {' and '.join(units)}. " if units else "This result uses the clusters' cell types. ") + (
        ("It has been decided." if len(units) == 1 else "Every one has been decided.") if not waits else
        f"Nobody has decided any of the {len(asked)} clusters yet." if not units and len(waits) == len(asked) else
        f"Not decided yet: {', '.join(waits)}.") + (f" Fixed rules want a second look at the call on {', '.join(again)}." if again else "") + (
        f" The biologist excluded {', '.join(out)}: check whether this result still counts {'it' if len(out) == 1 else 'them'}." if out else "")


def calls_now(book: Book) -> dict[str, str]:
    """What each cluster is called today, as a fingerprint: enough to see a change, and nobody reads a call off it."""
    done = decisions.current(book.study.id, book.study.dir.parent)
    return {u: hashlib.sha256(plain(decisions.call(done, u) or book.supplied(u)).casefold().encode()).hexdigest()[:12]
            for u in book.units}


def calls_changed(case: Case, book: Book) -> list[str]:
    """The clusters called something else since this case was signed, when it rests on what they are called."""
    if then := (case.decision or {}).get("calls"):
        today = calls_now(book)
        return [u for u, was in then.items() if today.get(u) != was]
    return []


def board(book: Book, analysis: str = "marker-analysis") -> tuple[Line, ...]:
    done = decisions.current(book.study.id, book.study.dir.parent)
    last = {c.subject: c for c in Case.all(book.study.id) if c.analysis == analysis}
    out = []
    for u in book.units:
        c, b = last.get(u), book.builds.get(u)
        state = decisions.state(done, u)
        hid, own = u in book.hidden, decisions.call(done, u)
        v = b.verdict if b and not hid else None
        if v and own and own != book.supplied(u):         # the same rules, on the call they made themselves
            v = decisions.assessments(b, own, ref_view.for_study(book.study)).biologist
        out.append(Line(
            unit=u, hidden=hid, label="" if hid else plain(own or book.supplied(u)),
            band=v.band if v else "", verify=v.verify if v else None,
            decided="" if state == decisions.OPEN else state.lower(), by=(done.get(u) or {}).get("by", ""),
            excluded=u in decisions.excluded(done),
            case=c.id if c else "", step=("signed" if c.signed else c.step) if c else "",
            tests=len(c.of("test")) if c else 0, open_points=len(c.open_points()) if c else 0,
            out_of_date=bool(c) and c.opened["evidence"] != book.fingerprint))
    return tuple(out)


def expected_types(study: Study) -> tuple[str, ...]:
    """The cell types the biologist said at setup they expect here."""
    from panoscope.agent.intake import Background

    return tuple(str(c.value) for c in Background.from_manifest(study.manifest.get("background")).expected_cell_types)


def expected_markers(book: Book) -> dict[str, tuple[str, ...]]:
    """The reference markers of each of them, however it is spelled: "tumour" is the list's Tumor. Never those of a wider type."""
    return {name: book.reference.get(book.listed(name), ()) for name in expected_types(book.study)}


def expected(book: Book) -> tuple[str, ...]:
    """What became of each of them, a sentence each. A claim to test: it enters no call, no rival and no band, and only
    the Case Lead is told, because an independent check must not be."""
    lines, out = board(book), []
    for name, ref in expected_markers(book).items():
        kinds = kinds_in(name, book)
        here = [f"{x.unit} is called {x.label}" for x in lines if x.label and (kinds & kinds_in(x.label, book) or plain(name).lower() == x.label.lower())]
        seen: dict[str, list[str]] = {}
        for g in ref:
            if at := book.where(g).partition("observed_in:")[2]:
                seen.setdefault(at.replace(",", " and "), []).append(g)
        n = sum(map(len, seen.values()))
        marks = "; ".join(f"{', '.join(gs)} mark{'s' if len(gs) == 1 else ''} {at}" for at, gs in sorted(seen.items(), key=lambda x: -len(x[1])))
        if here:
            said = f"{', '.join(here)}."
        elif not ref:
            said = "There are no reference markers for it here, so this study cannot say whether it is present."
        else:
            said = f"Of its {len(ref)} reference markers, {n} gave a signal here{': ' if n else ''}{marks}."
        among = "" if here else "no cluster is called that. " if not any(x.hidden for x in lines) else "no cluster whose call has been looked at is called that. "
        out.append(f"{plain(name)}: {among}{said}")
    return tuple(out)


def board_text(lines: tuple[Line, ...], show: str = "all", who: bool = True) -> str:
    """``who`` says who decided, which an independent check must not be told."""
    keep = [x for x in lines if show not in ("undecided", "needs review")
            or (show == "undecided" and not x.decided) or (show == "needs review" and (x.verify or x.open_points))]
    return "\n".join(_line(x, who) for x in keep) or "No cluster matches that."


def _line(x: Line, who: bool) -> str:
    call = "supplied label and confidence hidden until the biologist asks" if x.hidden else \
        (x.label or "no label yet") + (f"; confidence {x.band}" if x.band else "") + ("; needs re-checking" if x.verify else "")
    done = (f"; {x.decided}{' by ' + x.by if who else ''}" if x.decided else "; undecided") + ("; excluded" if x.excluded else "")
    case = f"; case {x.step}, {x.open_points} open point(s)" if x.case else "; no case yet"
    return f"{x.unit}: {call}{done}{case}" + ("; case out of date" if x.out_of_date else "")
