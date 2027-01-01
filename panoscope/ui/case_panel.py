"""The case on screen: what was considered, what each test said, and what is still open.

Drawn from the case file, so it reads the same with or without a model. Text that would give
away a call nobody has asked to see is held back, and says so.
"""

from __future__ import annotations

from typing import Any

from panoscope import tests_library
from panoscope.agents.evidence import Book
from panoscope.agents.models import NoModel
from panoscope.analyses import ANALYSES
from panoscope.cases import view
from panoscope.cases.bench import quote_fact, said_of_cells
from panoscope.cases.store import Case, CaseError, Entry
from panoscope.ui import data_access as da
from panoscope.ui import spatial_stage
from panoscope.ui.conversation import BASIS, ask_why, clean, fact_html, in_words, linked, new_results, own_pace, seg, whose

#: Every test asks a yes-or-no question about a doubt, so "yes" is always the worrying answer.
ANSWER = {"supports": ("Yes", "yes"), "argues_against": ("No", "no"), "cannot_tell": ("Cannot tell", "unsure")}
ORDER = ("survived testing", "still open", "mixed", "could not be tested", "untested", "argued against")
OBJECTION = {"stands": "it held up", "answered": "answered by a test", "open": "not settled"}
STANCE = {"for": "for", "against": "against", "qualifies": "with a condition"}
UNCHECKED = f' <span class="cp-sub">{view.NOT_CHECKED}</span>'
HELD = view.HELD.partition("{")[0]
#: What makes a case worth drawing. A search or a challenge that came to nothing still says why.
WORK = ("explanation", "test", "quote", "objection", "literature_question", "literature_status", "challenge_status")

CSS = """<style>
.cp-row { display: grid; grid-template-columns: 116px 1fr; gap: 10px; font-size: 13px; line-height: 1.5; padding: 5px 0; border-top: 1px solid var(--hair2); }
.cp-row .why { margin-left: 0; }
.cp-tag { font-family: var(--mono); font-size: 10.5px; color: var(--muted); padding-top: 2px; }
.cp-tag.yes { color: var(--absent); font-weight: 600; }
.cp-tag.no { color: var(--accent); font-weight: 600; }
.cp-row summary { cursor: pointer; }
.cp-row summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
.cp-sub { color: var(--muted); font-size: 12px; }
.cp-empty { font-size: 13px; color: var(--muted); padding: 4px 0 8px; }
</style>"""


def render(unit: str, analysis: str) -> None:
    """The case panel. It refreshes itself only while this cluster is being worked on."""
    working = any(j.active and j.case.subject == unit for j in da.session().jobs)
    own_pace(lambda st, s: _panel(st, s, unit, analysis), 2.0 if working else None)


def _panel(st: Any, s: Any, unit: str, analysis: str) -> None:
    case = Case.latest(s.study.id, unit, analysis)
    book = s.desk("case_lead", unit=unit, analysis=analysis).book         # only what may be shown now
    st.markdown(CSS + case_html(case, book, unit), unsafe_allow_html=True)
    changed = view.out_of_step(s.study).get(unit, "") if ANALYSES[analysis].has_label else ""
    if changed:
        st.warning(changed)
    _actions(st, s, case, unit, analysis)
    for e in case.of("view") if case is not None else ():
        if st.button(f"Show again: {view.view_line(e.data)}", key=f"cp_view_{case.id}_{e.n}", on_click=spatial_stage.show_kept,
                     args=(unit, e.data)):
            st.rerun()                       # the pictures stand outside this panel
        if e.data["evidence"] != book.fingerprint:
            st.caption("This study’s results have changed since these pictures were kept, so they may look different now.")
    if never := _never_searched(s, case):
        if st.button(f"Look for papers on {', '.join(never)}", key=f"cp_papers_{unit}", on_click=_collect, args=(never,)):
            st.rerun()                       # it leads to another page
    if case is not None and case.signed:
        if st.button("Repeat every test, without AI", key=f"cp_recheck_{case.id}"):
            from panoscope.cases.bench import recheck

            with st.spinner("Repeating every number and test…"):
                bad = [*recheck(case, s.study), *filter(None, [changed])]
            (st.warning if bad else st.success)("; ".join(bad) if bad else "Every number and every test came out the same.")
    elif case is not None and case.of("explanation") and not ANALYSES[analysis].has_label:
        _sign(st, s, unit, analysis)
    st.markdown(f'<div class="conv-hint">Drawn from evidence {s.book.fingerprint[:12]}. A report made from the same results prints the '
                "same code.</div>", unsafe_allow_html=True)


def _actions(st: Any, s: Any, case: Case | None, unit: str, analysis: str) -> None:
    why = s.models.why_not()
    tested = case is not None and not case.signed and bool(case.of("explanation"))
    for col, (what, label) in zip(st.columns(3), (
            ("investigate", "Look for other explanations" if tested else
             "Test this cluster" if ANALYSES[analysis].has_label else "Test this result"),
            ("challenge", "Get a second opinion"), ("literature", "Look for papers"))):
        if col.button(label, key=f"cp_{what}_{unit}", width="stretch", disabled=bool(why)):
            brief = {"unit": unit, "analysis": analysis}
            try:
                said = s.start(what, brief)
            except (NoModel, CaseError) as e:
                st.warning(str(e))
                return
            if not said.startswith("Started"):
                st.info(said)
                return
            st.rerun()
    if why:
        st.caption(f"These need a model: {why}.")


def _never_searched(s: Any, case: Case | None) -> list[str]:
    """Genes this case asked the papers about, of which nobody has collected any. Some may have come in since."""
    genes = list(dict.fromkeys(g for e in (case.of("literature_status") if case else ()) for g in e.data.get("unsearched") or ()))
    if not genes or (held := s.corpus) is None:
        return []
    from panoscope.corpus.retrieve import coverage

    return [g for g, how in coverage(held, genes).items() if not how]


def _collect(genes: list[str]) -> None:
    """Open the papers of this study with these genes filled in. What it may cost is said there, before anything is spent."""
    import streamlit as st

    from panoscope.ui import nav, papers, summary

    summary._go(summary._PAPERS)
    st.session_state[papers.K_GENES] = ", ".join(genes)
    nav.set_page(nav.SUMMARY_PAGE)


def _sign(st: Any, s: Any, unit: str, analysis: str) -> None:
    """A reading with no label to accept is signed here. One with a label is signed on the decision card."""
    k = f"{analysis}_{unit}"                          # words typed for one analysis are not a reading of another
    with st.expander("Sign this reading"):
        locked = new_results(st, s, "reading")
        own = st.text_input("Your own reading, if you see it differently", key=f"cp_own_{k}")
        kind = seg(st, "It rests on", BASIS, BASIS[0][1], f"cp_basis_{k}")
        why = ask_why(st, s, unit, analysis, f"cp_why_{k}")
        yes, later = st.columns(2)
        action = "override" if own.strip() else "accept"
        signed = yes.button("Sign my own reading" if own.strip() else "Agree and sign", key=f"cp_sign_{k}", type="primary",
                            width="stretch", disabled=locked)
        put_off = later.button("Leave it undecided", key=f"cp_defer_{k}", width="stretch", disabled=locked or why is None)
        with in_words(st):
            if signed:
                s.decide(unit, action, label=own, basis=dict((v, n) for n, v in BASIS)[kind], kind=kind, analysis=analysis, why=why or "")
                st.rerun()
            if put_off:
                s.decide(unit, "defer", analysis=analysis, why=why or "")
                st.rerun()


# ------------------------------------------------------------------------------ the drawing
def case_html(case: Case | None, book: Book, unit: str) -> str:
    flags = [f for f in view.study_flags(book.study.id) if unit in f["clusters"]]
    out, signed = [_head("what was tested", whose(unit))], case is not None and case.signed
    worked = case is not None and any(map(case.of, WORK))
    if signed:
        d, named = case.decision, ANALYSES[case.analysis].has_label
        what = {"accept": "accepted the supplied call" if named else "agreed with this reading",
                "override": f"gave their own {'call' if named else 'reading'}", "defer": "left it undecided"}[d["action"]]
        label = f": {clean(d['label'].replace('_', ' '))}" if d["label"] else ""
        out.append(f'<div class="cp-empty">{clean(d["person"])} {what}{label}{", and excluded the cluster" if d.get("exclude") else ""}. '
                   "The case is frozen as it was then.</div>")
    if (signed or worked) and case.opened["evidence"] != book.fingerprint:
        out.append('<div class="cp-empty">Out of date: this study’s results have changed since.</div>')
    if signed and (moved := view.calls_changed(case, book)):
        out.append(f'<div class="cp-empty">The cell type of {clean(", ".join(moved))} has changed since this was signed. '
                   "This reading rests on it, so it needs another look.</div>")
    if not worked:
        said = "Nothing was tested before it was signed." if signed else f"Nothing has been tested for {clean(whose(unit))} yet."
        return "".join(out) + f'<div class="cp-empty">{said}</div>' + _flags(flags, book)
    xs = sorted(case.standing(), key=lambda x: ORDER.index(x["status"]))
    names = {x["id"]: view.safe(x["name"], book, case, view.author(x["id"], case)) for x in xs} | {
        o.data["id"]: "the objection" for o in case.objections()}
    frozen = {i: t for i, t in case.decision["facts"].items() if not view.keeps_back(i, t, book, case)} if signed else {}
    out += [_explanation(x, book, case, frozen) for x in xs]
    if tests := case.of("test"):
        out += [_head("tests")] + [_test(e, names, book, case) for e in tests]
        out += [f'<div class="cp-empty">{clean(some)}</div>' for some in [said_of_cells(book.study)] if some]
    out += _part("the case against", [_objection(o, book, case, frozen) for o in case.objections()], case, "challenge_status")
    found, waiting = view.searches(case)
    if found or waiting:
        out.append(_head("papers"))
    for x in found:
        end = x.end.data["text"] if x.end else "This search has not ended."
        out += [f'<div class="cp-empty">{_shown(q)}</div>' for q in view.questions(x.asked, book, case)]
        out += [_row(STANCE[q["stance"]], linked(quote_fact(q, ()).text)) for q in x.quotes.values()]
        out.append(f'<div class="cp-empty">{linked(end)}</div>')
    out += [f'<div class="cp-empty">Asked, but not looked up: {_shown(" ".join(view.questions(q, book, case)))}</div>' for q in waiting]
    if points := view.open_points(case, book):
        out += [_head("still open")] + [_row("", _shown(p)) for p in points]
    out.append(f'<div class="cp-empty">In all: {clean(view.outcome(case))}</div>')
    return "".join(out) + _flags(flags, book)


def _part(title: str, rows: list[str], case: Case, status: str) -> list[str]:
    """A part of the case, with how it ended. Nothing at all when it never ran."""
    said = [f'<div class="cp-empty">{linked(case.of(status)[-1].data["text"])}</div>'] if case.of(status) else []
    return [_head(title), *rows, *said] if rows or said else []


def _head(title: str, unit: str = "") -> str:
    return f'<div class="pano-sf-block">{clean(title)}{" &middot; " + clean(unit) if unit else ""}</div>'


def _row(tag: str, inside: str, cls: str = "") -> str:
    return f'<div class="cp-row"><div class="cp-tag {cls}">{clean(tag)}</div><div>{inside}</div></div>'


def _shown(text: str) -> str:
    """What :mod:`cases.view` lets this reader see. Its own remarks stand back: that nobody checked it, or that it is held back."""
    if text.startswith(HELD):
        return f'<span class="cp-sub">{clean(text)}</span>'
    return linked(text).replace(f" {view.NOT_CHECKED}", UNCHECKED)


def _evidence(ids: list[str], book: Book, case: Case, frozen: dict[str, str], by: str) -> str:
    """The facts that something rests on, chosen by ``by``. One that is not shown as it is stands without its ID, which names its cluster."""
    said = {i: frozen.get(i) or view.says(i, book) for i in ids}
    return "<ul>" + "".join(fact_html(i, book, frozen=frozen) if (now := view.fact(i, x, book, case, by)) == x and not now.startswith(HELD) else
                            f"<li>{_shown(now)}</li>" for i, x in said.items()) + "</ul>"


def _explanation(x: dict[str, Any], book: Book, case: Case, frozen: dict[str, str]) -> str:
    by = view.author(x["id"], case)
    name, explains, reason = (view.safe(x[k], book, case, by) for k in ("name", "explains", "reason"))
    more = f" Not tested because: {linked(reason)}{UNCHECKED}" if reason else ""
    return _row(x["status"], f'<details><summary>{clean(name)}{" <span class=cp-sub>(technical)</span>" if x["technical"] else ""}'
                f'</summary><div class="why">{linked(explains)}{UNCHECKED}{more}{_evidence(x["evidence"], book, case, frozen, by)}</div></details>')


def _test(e: Entry, names: dict[str, str], book: Book, case: Case) -> str:
    d, r = e.data, e.data["result"]
    card = tests_library.get(d["test"]).CARD
    word, cls = ANSWER[r["outcome"]]
    found, unsaid = view.found(e, book, case), view.hushed(book, case, view.chose(e, case))
    if view.gives_away(e, book, case):
        return _row(word, _shown(found), cls)
    asked = view.unnamed(", ".join(f"{k.replace('_', ' ')} {str(v).replace('_', ' ')}" for k, v in d["params"].items()), unsaid)
    more = [f"{clean(names.get(k, k))}: {clean(m)}" for k, m in d["marks"].items()]
    if r["missing"]:
        more.append("It would need: " + clean(view.unnamed(", ".join(r["missing"]), unsaid)))
    if q := card.rates:
        more.append(f"On made-up tissue with known answers it found {q.caught} of {q.planted} planted problems, raised "
                    f"{q.false_alarms} false alarm{'' if q.false_alarms == 1 else 's'} in {q.clean}, and could not tell {q.unable} times")
    more.append("It can mislead: " + clean(card.can_mislead))
    return _row(word, f'<details><summary>{clean(card.question)} <span class="cp-sub">({clean(asked)})</span><br>'
                f'<span class="cp-sub">{linked(found)}</span></summary>'
                f'<div class="why"><ul>{"".join(f"<li>{m}</li>" for m in more)}</ul></div></details>', cls)


def _objection(o: Entry, book: Book, case: Case, frozen: dict[str, str]) -> str:
    d = o.data
    if told := view.blind(case, book):                                    # whoever raised it was told the call
        return _row(OBJECTION[d["state"]], _shown(view.held_back(told)))
    return _row(OBJECTION[d["state"]], f'<details><summary>{linked(d["text"])}</summary><div class="why">'
                f'It would be withdrawn if: {linked(d["withdraw_if"])}{UNCHECKED}{_evidence(d["evidence"], book, case, frozen, "challenger")}</div></details>')


def _flags(flags: list[dict[str, Any]], book: Book) -> str:
    if not flags:
        return ""
    return _head("from the check of the whole study") + "".join(_flag(f, book) for f in flags)


def look_first(i: dict[str, str], book: Book) -> str:
    """One line of the auditor's review order: its reason, and the cluster's markers to hold it against."""
    told = view.names_hidden(f"{' '.join(sorted(book.hidden))}: {i['why']}", book, None)       # it may stand beside any cluster's name
    why = _shown(view.held_back(told)) if told else linked(i["why"]) + UNCHECKED
    return _row(i["cluster"], f'<details><summary>{why}</summary>'
                f'<div class="why"><ul>{fact_html("markers@" + i["cluster"], book)}</ul></div></details>')


def _flag(f: dict[str, Any], book: Book) -> str:
    who = ", ".join(f["clusters"]) or "the study"
    if told := view.flag_hides(f, book):
        return _row(who, _shown(view.held_back(told)))
    facts = "".join(fact_html(i, book) for i in f["evidence"])
    return _row(who, f'<details><summary>{linked(f["text"])}{UNCHECKED}</summary><div class="why"><ul>{facts}</ul></div></details>')
