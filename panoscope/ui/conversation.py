"""The conversation: one per study, beside whatever is on screen.

It draws what the session stored and starts what the biologist asks for. Every sentence has a
mark for who stands behind it, and opens to show what it rests on. A removed sentence leaves a
visible note. Nothing here words a finding, and nothing is saved except by a tap on a card.
"""

from __future__ import annotations

import html
import re
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

from panoscope.agents.answer import WRITTEN
from panoscope.agents.evidence import Hidden, UnknownEvidence
from panoscope.agents.models import NoModel
from panoscope.analyses import ANALYSES
from panoscope.cases import view
from panoscope.cases.bench import now
from panoscope.cases.store import STUDY, Case, CaseError
from panoscope.corpus.store import cite_link
from panoscope.ui import data_access as da
from panoscope.ui import nav, state, surface

#: Kind of statement -> (mark, who stands behind it). A shape each, so it reads in greyscale.
MARK = {
    "measured": ("▌", "measured here"),
    "curated": ("▏", "supplied, or a reference list"),
    "literature": ("○", "a paper"),
    "lab": ("◆", "your lab's note"),
    "inference": ("△", "reasoning"),
    "general": ("·", "general knowledge"),
}
STATE = {"observed": "observed", "tested_absent": "measured, not a marker here",
         "underpowered": "too little signal to say", "never_measured": "never measured"}
BASIS = (("our own data", "own_validation"), ("a paper", "paper"), ("lab convention", "convention"))
EXCLUDE = "Exclude this cluster: doublets, debris or an artefact"
JOB = {"investigate": "Testing explanations", "literature": "Reading papers", "challenge": "Challenging the call",
       "audit": "Checking the whole study"}
SHOWN = 40                  # rows drawn; the rest stay in the file
_PAPER = re.compile(r"\bpmid:\s*(\d+)|\b(?:pmcid:\s*)?(PMC\d+)\b", re.I)
_SEEN, _BUSY, _AGAIN = "_conv_seen", "_conv_busy", "_conv_again"

CSS = """<style>
/* It stays beside what is being read, however far down the evidence that is. */
[data-testid="stColumn"]:has(.conv-title) { position: sticky; top: 12px; align-self: flex-start; max-height: calc(100vh - 24px); overflow-y: auto; }
.conv-title { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: .1em; color: var(--faint); }
.conv-title b { text-transform: none; letter-spacing: 0; color: var(--muted); font-size: 12.5px; margin-left: 8px; }
.conv-hint { font-size: 12px; color: var(--muted); line-height: 1.5; margin: 4px 0 6px; }
.conv-key { font-size: 11px; color: var(--muted); line-height: 1.6; padding-bottom: 6px; border-bottom: 1px solid var(--hair); }
.conv-key span { white-space: nowrap; margin-right: 9px; }
.st-key-conv_thread { max-height: calc(100vh - 430px); min-height: 220px; overflow-y: auto; padding-right: 8px; }
.turn { display: flex; flex-direction: column; margin: 0 0 13px; }
.turn.u { align-items: flex-end; }
.turn.u .bubble { max-width: 88%; }
.turn.a .bubble { max-width: 98%; }
.conv-on { font-family: var(--mono); font-size: 10px; color: var(--faint); text-align: center; margin: 2px 0 8px; }
.say, details.say > summary { display: grid; grid-template-columns: 1.4ch 1fr; gap: 7px; }
.say { margin: 0 0 7px; }
details.say { display: block; }
details.say > summary { cursor: pointer; list-style: none; }
details.say > summary::-webkit-details-marker { display: none; }
details.say > summary:hover > span:last-child { text-decoration: underline dotted var(--accent); text-underline-offset: 3px; }
details.say > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
.say .m { color: var(--accent); font-family: var(--mono); }
.say .m.k-lab, .say .m.k-literature { color: var(--support); }
.say .m.k-inference, .say .m.k-general { color: var(--absent); }
.why { margin: 5px 0 4px calc(1.4ch + 7px); padding: 7px 10px; background: var(--paper); border: 1px solid var(--hair);
  border-radius: 8px; font-size: 12px; line-height: 1.5; }
.why ul { margin: 2px 0; padding-left: 16px; }
.why .id { font-family: var(--mono); font-size: 10.5px; color: var(--muted); }
.conv-note { font-size: 11.5px; color: var(--muted); line-height: 1.5; }
.conv-work { font-size: 12px; color: var(--muted); line-height: 1.5; }
.conv-work b { color: var(--accent); font-weight: 600; }
div[class*="st-key-conv_draft"] { border: 1px solid var(--accent); border-radius: 12px; background: var(--accent-soft); padding: 12px 13px; }
.draft-eyebrow { font-family: var(--mono); font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: var(--accent); font-weight: 600; }
.draft-claim { font-size: 13px; line-height: 1.5; color: var(--ink); font-weight: 500; }
.draft-lbl { font-family: var(--mono); font-size: 10px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
</style>"""


def render(analysis: str, about: str | None = None, seen: str = "") -> None:
    """The conversation pane. It refreshes itself only while something is running.

    A page that is not about the chosen cluster says what it is ``about``, "" for the whole study. One that
    shows something else than the result of its analysis says what is ``seen``."""
    import streamlit as st

    st.session_state.pop(_AGAIN, None)                # the whole page is being drawn
    own_pace(lambda st, s: _pane(st, s, analysis, about, seen), 1.0 if da.session().busy else None)


def own_pace(draw: Callable[[Any, Any], None], every: float | None) -> None:
    """Draw a part of the page that is also drawn without the rest: every so many seconds, and when something in it is tapped. It may
    then find results that the page around it does not show yet, or the person looks at them there, and the whole page is drawn again.
    That comes last: Streamlit forgets what was typed in a field that it did not get to."""
    import streamlit as st

    def shown() -> tuple[str, str]:
        return da.session().book.fingerprint, st.session_state.get(state.K_LOOKED_AT, "")

    page, with_page = shown(), [True]

    def part() -> None:
        if not with_page:
            state.apply_session_study()               # the top of app.py was skipped
        with_page.clear()
        draw(st, da.session())
        if shown() != page:
            st.rerun()

    st.fragment(part, run_every=every)()


def _pane(st: Any, s: Any, analysis: str, about: str | None, seen: str) -> None:
    unit = about if about is not None else state.get_selected_cluster() if analysis else ""
    rows, busy = s.log.rows, s.busy
    if _follow(st, s, rows) or (st.session_state.get(_BUSY) and not busy):
        st.session_state[_AGAIN] = True               # the panes beside this one changed too
    st.session_state[_BUSY] = busy

    st.markdown(CSS + f'<div class="conv-title">Conversation<b>on {clean(whose(unit))}</b></div>'
                f'<div class="conv-hint">{clean(opening(s, unit, analysis))}</div>'
                f'<div class="conv-key">{"".join(f"<span>{m} {clean(who)}</span>" for m, who in MARK.values())}</div>',
                unsafe_allow_html=True)
    with st.container(key="conv_thread"):
        if drawn := thread_html(rows[-SHOWN:], s):
            st.markdown(drawn, unsafe_allow_html=True)
        if s.asking:
            sent = "" if rows and rows[-1]["who"] == "biologist" else _bubble("u", "you", clean(s.asking))
            st.markdown(sent + '<div class="conv-work">Looking at the evidence…</div>', unsafe_allow_html=True)
        elif rows and rows[-1]["who"] == "panoscope":
            _offers(st, s, rows, analysis, seen)
    if cards := s.cards():
        locked = new_results(st, s, "cards")
        for card in cards:
            _card(st, s, card, locked)
    _work(st, s)
    if said := st.chat_input("Ask, disagree, or give your own call", key="ask", disabled=bool(s.asking)):
        s.ask(said, unit=unit, screen=seen or screen(unit, analysis), **_on(analysis))
        st.rerun()
    if (s.study.inputs / "conversion.json").is_file():          # so nothing here can know a donor's name and hold it back
        st.caption("This study keeps codes for its donors, such as D1. Do not type a patient’s name: a model would get it.")
    _cost(st, s)
    _to_the_end(2 * len(rows) + bool(s.asking))         # an answer adds a row and ends the asking: that has to be a new number
    if st.session_state.get(_AGAIN):
        st.rerun()


def _on(analysis: str) -> dict[str, str]:
    return {"analysis": analysis} if analysis else {}


def _subject(unit: str, analysis: str) -> str:
    """Whose case a page works on. Only a cell type always needs a cluster, as ``Desk.page`` has it."""
    return unit or ("" if analysis in ("", "marker-analysis") else STUDY)


def whose(subject: str) -> str:
    """What a page, a case or a piece of work is about, in words."""
    return "the whole study" if subject in ("", STUDY) else subject


# ------------------------------------------------------------------------------ the header
def opening(s: Any, unit: str, analysis: str) -> str:
    """Where things stand, written by code. It never gives away a call nobody asked to see."""
    first = f"Answers are written from the evidence, without AI: {why}. " if (why := s.models.why_not()) else ""
    if not (subject := _subject(unit, analysis)):
        return first + "Ask about any cluster, or what to look at first."
    case, about = Case.latest(s.study.id, subject, analysis), whose(subject)
    if any(j.active and j.case.subject == subject for j in s.jobs):
        return first + f"Work on {about} is running. Keep asking in the meantime."
    if case is not None and case.signed:
        named, left = ANALYSES[analysis].has_label, case.decision["action"] == "defer"
        return first + (f"{unit if named else 'This reading'} {'was left undecided' if left else 'is decided' if named else 'is signed'}. "
                        "More work on it opens a new case that continues this one.")
    if case is None or not case.of("explanation"):
        return first + f"Nothing has been tested for {about} yet. Look at the evidence first, then ask me, or have it tested."
    return first + f"The case for {about} holds {view.outcome(case)} Look at the evidence first, or ask me for my reading."


def screen(unit: str, analysis: str) -> str:
    """What the biologist is looking at, for the Case Lead."""
    if not analysis:
        return "The summary of the whole study."
    if not unit or analysis not in ("marker-analysis", "gene-set-analysis"):
        return f"The results for “{ANALYSES[analysis].question}”, {f'with {unit} chosen' if unit else 'about the whole study'}."
    page, picked = ("marker genes", state.active_markers(unit)) if analysis == "marker-analysis" else \
        ("gene sets", state.active_pathways(unit))
    return f"The {page} of {unit}." + (f" Chosen to look at: {', '.join(picked)}." if picked else "")


# ------------------------------------------------------------------------------ the thread
def clean(text: Any) -> str:
    """Escaped, on one line: a blank line would let markdown back in."""
    return html.escape(" ".join(str(text).split()))


def linked(text: str) -> str:
    """The same, with every paper as a link."""
    text, out, at = " ".join(str(text).split()), [], 0
    for m in _PAPER.finditer(text):
        label, url = cite_link(f"pmid:{m[1]}" if m[1] else f"pmcid:{m[2].upper()}")
        out += [html.escape(text[at:m.start()]),
                f'<a class="pcite" href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(label)}</a>']
        at = m.end()
    return "".join(out) + html.escape(text[at:])


def _bubble(side: str, who: str, inside: str) -> str:
    return f'<div class="turn {side}"><div class="who">{clean(who)}</div><div class="bubble {side}">{inside}</div></div>'


def thread_html(rows: list[dict[str, Any]], s: Any) -> str:
    out, on = [], ""
    cards = {r["id"]: r for r in s.log.rows if r["who"] == "card"}
    for r in rows:
        if r["who"] in ("biologist", "panoscope") and r["unit"] != on:
            on = r["unit"]
            out.append(f'<div class="conv-on">{clean(on or "the whole study")}</div>')
        if r["who"] == "biologist":
            out.append(_bubble("u", "you" if r["by"] == s.by else r["by"], clean(r["text"])))
        elif r["who"] == "panoscope":
            out.append(_bubble("a", "Panoscope", reply_html(r, s.book)))
        elif r["who"] == "card_closed" and r["id"] in cards:
            what = "note" if cards[r["id"]]["card"] == "memory" else "decision"
            out.append(f'<div class="conv-on">{f"Saved your {what}." if r["outcome"] == "saved" else "Draft discarded. Nothing was saved."}</div>')
    return "".join(out)


def reply_html(row: Mapping[str, Any], book: Any) -> str:
    """One answer: a sentence per line, each opening onto what it rests on."""
    note, shown = row["note"], row["shown"]
    by_code = f'<div class="pano-fallback">{clean(note)}</div>' if note.startswith(WRITTEN) else ""
    removed = f'<div class="conv-note">⊘ {clean(note)}</div>' if note and not by_code else ""
    earlier = ('<div class="conv-note">Written before this study’s results changed. What a sentence opens onto is how things stand now.</div>'
               if row.get("evidence", book.fingerprint) != book.fingerprint else "")
    return earlier + by_code + "".join(_sentence(x, shown, book) for x in shown) + removed


def _sentence(x: Mapping[str, Any], shown: list[dict[str, Any]], book: Any) -> str:
    mark, who = MARK.get(x["kind"], ("", ""))
    said = (f'<span class="m k-{x["kind"]}" title="{clean(who)}">{mark}</span><span>{linked(x["text"])}'
            + (f' <span class="conv-note">({clean(x["note"])})</span>' if x["note"] else "") + "</span>")
    if not x["evidence"] and not x["premises"]:
        return f'<div class="say">{said}</div>'
    rests = [f"<li>{linked(shown[p]['text'])}</li>" for p in x["premises"]]
    rests += [fact_html(i, book, told=x["kind"] == "inference") for i in x["evidence"]]
    return (f'<details class="say"><summary>{said}</summary><div class="why">{clean(who.capitalize())}. It rests on:'
            f'<ul>{"".join(rests)}</ul></div></details>')


def fact_html(fid: str, book: Any, *, told: bool = True, frozen: Mapping[str, str] = {}) -> str:  # noqa: B006 - never changed
    """One piece of evidence by ID: its state, its numbers in full, and where to check it."""
    if fid in frozen:
        return f'<li data-claim="{clean(fid)}">{linked(frozen[fid])} <span class="id">{clean(fid)} · as signed</span></li>'
    try:
        f = book.lab_note(fid) if fid.startswith("note:") else book.get(fid)
    except Hidden:
        return "<li>The supplied call, which nobody has asked to see yet.</li>"
    except UnknownEvidence:
        if fid.startswith("note:"):
            return f'<li>{linked(view.says(fid, book))} <span class="id">{clean(fid)}</span></li>'
        return f'<li><span class="id">{clean(fid)}</span> is no longer in this study’s results.</li>'
    no_cluster = f.state == "never_measured" and f.source.startswith("detect:")
    more = [surface.NO_CLUSTER if no_cluster else STATE.get(f.state, ""), *(f"{k} {v:g}" for k, v in f.values), f.source]
    return (f'<li data-claim="{clean(fid)}">{linked(f.text) + " " if told else ""}'
            f'<span class="id">{" · ".join([clean(fid), *(linked(m) for m in more if m)])}</span></li>')


def _offers(st: Any, s: Any, rows: list[dict[str, Any]], analysis: str, seen: str) -> None:
    """What the last answer offered to do, and another try when no model finished it."""
    row, unit = rows[-1], rows[-1]["unit"]
    analysis = row.get("analysis", analysis)          # what it was asked about, whatever page is open now
    asked = next((r["text"] for r in reversed(rows) if r["who"] == "biologist"), "")
    if row["ended"] != "finished" and asked and not s.models.why_not() and st.button("Try again", key=f"retry_{row['n']}"):
        s.ask(asked, unit=unit, screen=seen or screen(unit, analysis), **_on(analysis))
        st.rerun()
    for n, x in enumerate(row["next"]):
        opens = _open_form if x["action"] == "decide" and unit else None
        if not st.button(x["text"], key=f"next_{row['n']}_{n}", on_click=opens, args=(unit,)):
            continue
        try:
            if x["action"] == "show_label" and unit:
                s.reveal(unit, how="tapped an offer to show it")
            elif x["action"] in ("start_investigation", "ask_challenger") and (subject := _subject(unit, analysis)):
                s.start("investigate" if x["action"] == "start_investigation" else "challenge", {"unit": subject, **_on(analysis)})
            elif opens is None:
                s.ask(x["text"], unit=unit, screen=seen or screen(unit, analysis), **_on(analysis))
        except (NoModel, CaseError) as e:
            st.warning(str(e))
            return
        st.rerun()


def _open_form(unit: str) -> None:
    """Go to "Call it yourself" and open it. A callback, because the page may have drawn that switch before this pane."""
    import streamlit as st

    state.apply_session_study()                       # a callback runs before app.py does
    state.set_selected_cluster(unit)
    nav.set_page("markers")
    st.session_state[f"rv_calling_{unit}"] = True


def _follow(st: Any, s: Any, rows: list[dict[str, Any]]) -> bool:
    """Put on screen what the newest answers asked to show. Only once, and never an old one, of this study."""
    key = f"{_SEEN}_{s.study.id}"
    seen = st.session_state.setdefault(key, len(rows))
    st.session_state[key] = len(rows)
    moved = False
    for r in rows[seen:]:
        for e in r.get("shows", ()):
            if "show" in e:
                show = e["show"]
                state.set_selected_cluster(show["unit"])
                if "gene" in show:
                    state.set_pinned_marker(show["unit"], show["gene"])
                nav.set_page("pathways" if show["figure"] == "gene_set_table" else "markers")
            moved = True
    return moved


# -------------------------------------------------------------------------- drafts and work
@contextmanager
def in_words(st: Any) -> Iterator[None]:
    """What stops a tap is said in a sentence, never shown as a Python error."""
    try:
        yield
    except (ValueError, UnknownEvidence) as e:        # a CaseError is a ValueError
        st.error(str(e))
    except OSError as e:
        st.error(f"Not everything was saved, because the disk could not be written ({e.strerror or e}). Make room, then reload "
                 "this page to see what is there.")


def new_results(st: Any, s: Any, where: str) -> bool:
    """Have the results changed since they were shown in this window? It says so, and nothing is decided here until the person has
    looked at the new ones: a tap was meant for the numbers that stood there before. The caller draws its button disabled, and
    Streamlit then drops a tap that was made earlier too."""
    now = s.book.fingerprint
    if st.session_state.setdefault(state.K_LOOKED_AT, now) == now:
        return False
    st.warning("This study’s results have changed since they were shown here. Nothing can be decided until you have looked at the new "
               "ones.")
    st.button("I have looked at them", key=f"looked_{where}", on_click=st.session_state.__setitem__, args=(state.K_LOOKED_AT, now))
    return True


def ask_why(st: Any, s: Any, unit: str, analysis: str, key: str) -> str | None:
    """The reason for deciding again, where a report went out with the decision this replaces. None until it is typed."""
    if not (sent := s.unexplained(unit, analysis)):
        return ""
    return st.text_input(f"Report {sent} went out with the decision this replaces. Why decide again?", key=key).strip() or None


def seg(st: Any, label: str, options: tuple[tuple[str, str], ...], value: str, key: str) -> str:
    """One choice out of a few, as (label, value) pairs."""
    st.markdown(f'<div class="draft-lbl">{clean(label)}</div>', unsafe_allow_html=True)
    names = {v: n for n, v in options}
    got = st.segmented_control(label, [n for n, _ in options], default=names.get(value, options[0][0]), key=key,
                               label_visibility="collapsed")
    return dict(options).get(got, value)


def _card(st: Any, s: Any, c: dict[str, Any], locked: bool) -> None:
    """A draft to confirm. What the biologist changes here is what gets saved."""
    k, changed = c["id"], {}
    with st.container(key=f"conv_draft_{k}"):
        if c["card"] == "memory":
            _line(st, "Draft note · nothing is saved yet", "")
            changed["claim"] = st.text_area("Note", c["claim"], key=f"{k}_claim")
            changed["basis"] = seg(st, "It rests on", BASIS, c["basis"], f"{k}_basis")
            if c["cluster"]:
                changed["cluster"] = seg(st, "It holds for", ((f"only {c['cluster']}", c["cluster"]), ("this study", "")),
                                         c["cluster"], f"{k}_where")
            for clash in c["conflicts"]:
                st.warning(f"An earlier note says the opposite: “{clash}”. Its author can take it back on the Summary, under Lab notes.")
        else:
            named = ANALYSES[c["analysis"]].has_label
            what = {"accept": "accept the supplied call" if named else "agree with this result",
                    "override": "your own call" if named else "your own reading", "defer": "leave it undecided"}[c["action"]]
            _line(st, "Draft decision · nothing is saved yet", f"{c['cluster']}: {what}")
            if not named:
                asks = f"“{ANALYSES[c['analysis']].question}”"
                st.caption(f"This {f'leaves {asks} open' if c['action'] == 'defer' else f'answers {asks}'} for {c['cluster']}. "
                           f"It does not change the cell type of {c['cluster']}.")
            if c["action"] == "override":
                changed["label"] = st.text_input("Your call" if named else "Your reading", c["label"], key=f"{k}_label")
                changed["kind"] = seg(st, "It rests on", BASIS, c.get("kind", BASIS[0][1]), f"{k}_kind")
                changed["exclude"] = named and st.checkbox(EXCLUDE, c.get("exclude", False), key=f"{k}_exclude")
            changed["basis"] = st.text_input("What it rests on. Check these words", c["basis"], key=f"{k}_words")
            if c["against"]:
                st.markdown('<div class="draft-lbl">Kept on the record, pointing the other way</div><div class="why"><ul>'
                            + "".join(fact_html(i, s.book) for i in c["against"]) + "</ul></div>", unsafe_allow_html=True)
        save, drop = st.columns(2)
        if save.button("Save", key=f"{k}_save", type="primary", width="stretch", disabled=locked):
            with in_words(st):
                s.confirm(k, **changed)
                st.rerun()
        if drop.button("Discard", key=f"{k}_drop", width="stretch"):
            with in_words(st):
                s.discard(k)
                st.rerun()


def _line(st: Any, eyebrow: str, text: str) -> None:
    st.markdown(f'<div class="draft-eyebrow">{clean(eyebrow)}</div><div class="draft-claim">{clean(text)}</div>', unsafe_allow_html=True)


def _work(st: Any, s: Any) -> None:
    """What is running, and what a closed app left half done."""
    for n, j in enumerate(s.jobs):
        if j.active:
            line, stop = st.columns([0.76, 0.24], vertical_alignment="center")
            now = j.log[-1]["text"] if j.log else "waiting to start"
            line.markdown(f'<div class="conv-work"><b>{clean(JOB[j.what])}{clean("" if j.what == "audit" else " · " + whose(j.case.subject))}</b><br>'
                          f'{clean(now)}</div>', unsafe_allow_html=True)
            if stop.button("Stop", key=f"stop_{n}", width="stretch", disabled=j.stop.is_set()):
                j.stop.set()
    for c in s.interrupted():
        line, go = st.columns([0.7, 0.3], vertical_alignment="center")
        line.markdown(f'<div class="conv-work">Work on <b>{clean(whose(c.subject))}</b> was left half done.</div>', unsafe_allow_html=True)
        if go.button("Continue", key=f"resume_{c.id}", width="stretch", disabled=bool(s.models.why_not())):
            try:
                s.resume(c)
            except (NoModel, CaseError) as e:
                st.warning(str(e))
                return
            st.rerun()


def _cost(st: Any, s: Any) -> None:
    """What the models have cost for this study, and the most they may. Without a model there is nothing to say."""
    if s.models.why_not() and not s.ledger.spent:
        return
    with st.popover(f"US\\${s.ledger.spent:.2f} of US\\${s.ledger.limit:.2f} used", key="conv_cost"):    # two dollar signs make a formula
        most = st.number_input("The most this study may cost, in US dollars", 0.0, 100_000.0, s.ledger.limit, 1.0, key="conv_limit")
        if st.button("Set this limit", key="conv_limit_go", disabled=most == s.ledger.limit):
            s.ledger.set_limit(most, now())
            st.rerun()
        st.caption("Papers have a limit of their own, on the Summary under Papers.")


def _to_the_end(marker: int) -> None:
    """Scroll to the newest message. ``marker`` makes the script new when a message arrives."""
    import streamlit as st

    st.iframe(f"<script>/*{marker}*/setTimeout(function(){{"
              "window.parent.document.querySelectorAll('.st-key-conv_thread').forEach("
              "function(e){e.scrollTop=e.scrollHeight;});},60);</script>", height=1)
