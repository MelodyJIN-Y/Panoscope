"""The lab's notes on screen: which apply to this study, which do not and why, and what may travel.

Code decides what applies (docs/memory-design.md §9). Nothing is merged, widened or retired by
itself: each is one person's tap, with their name on it, and the first note always stays.
"""

from __future__ import annotations

from typing import Any

from panoscope.agent import memory
from panoscope.agent.tools import memory_base_dir
from panoscope.cases.bench import now, when
from panoscope.cases.store import Case
from panoscope.data import files, layout
from panoscope.knowledge import cases, levels, packs, review
from panoscope.knowledge.applies import FIELDS, MUST_KNOW, Verdict, conditions_of, repeated
from panoscope.knowledge.recall import Item, recall
from panoscope.ui import data_access as da
from panoscope.ui import state
from panoscope.ui.conversation import BASIS, clean, in_words, linked
from panoscope.ui.results_page import _n

SAYS = {Verdict.APPLIES: "applies here", Verdict.DIFFERS: "applies, with a difference",
        Verdict.CANNOT_TELL: "cannot tell if it applies", Verdict.NO: "does not apply here"}
RESTS = {v: n for n, v in BASIS}
KIND = {"link": "Notes that say the same thing", "generalise": "The same thing, seen more than once",
        "narrow": "It held only sometimes", "conflict": "Notes that disagree", "retire": "Perhaps out of date",
        "promote": "It held up in other studies"}
WRITES = {"link": "Join them into one", "generalise": "Save it as one general note", "narrow": "Save the narrower note",
          "conflict": "Mark them as contested", "retire": "Retire it", "promote": "Keep it for the whole lab"}
_SHOW, _PAST = "ln_show_hidden", "ln_past"


def render() -> None:
    import streamlit as st

    s, base, hidden = da.session(), memory_base_dir(), da.hidden()
    show = bool(st.session_state.get(_SHOW))
    found = recall(s.study, undecided_units=hidden, reveal=show, base_dir=base)
    if found.message:
        st.markdown(f'<div class="conv-hint">{clean(found.message)}</div>', unsafe_allow_html=True)
        if st.button("Show them now", key="ln_show"):
            st.session_state[_SHOW] = True
            st.rerun()
    used = [i for i in found.items if i.usable]
    _head(st, "used in this study")
    if not used:
        _say(st, "No note applies here yet. A note starts in the conversation, or when you give your own call.")
    s.notes_shown(i.claim_id for i in found.items)
    live = {n.id: n for n in memory.active(memory.read_notes(base))}
    mine = {k: n for k, n in live.items() if n.author == s.by}
    twice, saved_with = repeated(live.values()), {d.get("note_id"): unit for unit, d in da.decisions().items()}

    def put(i: Item) -> None:
        st.markdown(_card(i), unsafe_allow_html=True)
        if i.usable:
            _widen(st, s, i, base)
        # A note that a later one repeats has no card of its own. Its author takes it back here.
        said = i.claim_id, *(k for k in levels.trace(i.claim_id, base) if k in twice)
        if own := next((mine.pop(k) for k in said if k in mine), None):
            _take_back(st, s, i, own, saved_with.get(own.id, ""), base, rests=any(k in live for k in own.derived_from))

    for i in used:
        put(i)
    if doubt := [i for i in found.items if i.shown and not i.usable]:
        _head(st, "shown with a doubt: something was not recorded")
        for i in doubt:
            put(i)
    rest, nameless = [i for i in found.items if not (i.usable or i.shown)], da.withheld_notes()
    if rest or nameless:
        _head(st, "kept, but not used here")
        for i in rest:
            put(i)
        st.markdown("".join(
            f'<div class="pano-lk-card"><div class="pano-lk-claim">{linked(n.claim)}</div><div class="pano-lk-meta">'
            f'It names no study, so it cannot be assumed to belong to this one · note:{clean(n.id)}</div></div>'
            for n in nameless), unsafe_allow_html=True)
    _reviews(st, s, base, waiting=bool(hidden) and not show)
    _past_cases(st, s, hidden)
    _projects(st, s, base)


def _head(st: Any, text: str) -> None:
    st.markdown(f'<div class="pano-sf-block">{clean(text)}</div>', unsafe_allow_html=True)


def _say(st: Any, text: str) -> None:
    st.markdown(f'<div class="pano-lk-empty">{clean(text)}</div>', unsafe_allow_html=True)


def _card(i: Item) -> str:
    more = [SAYS[i.verdict] + (f": {i.reason}" if i.reason else ""), f"rests on {RESTS.get(i.basis, i.basis)}", i.status,
            i.track_record]
    for words, ids in (("papers for", i.literature_for), ("papers against", i.literature_against)):
        if ids:
            more.append(f"{words}: " + ", ".join(p if ":" in p else f"pmid:{p}" for p in ids))
    if i.contested_with:
        more.append("contested by " + ", ".join(f"note:{c}" for c in i.contested_with))
    return (f'<div class="pano-lk-card"><div class="pano-lk-claim">{linked(i.text)}</div>'
            f'<div class="pano-lk-meta"><span class="sco">{clean(i.level)}</span> {clean(i.said_by)} · '
            f'{" · ".join(linked(m) for m in more if m)} · note:{clean(i.claim_id)}</div></div>')


def _widen(st: Any, s: Any, i: Item, base: Any) -> None:
    """Let a note reach other studies. The person says it again, so it makes sense there."""
    note = levels.find(i.claim_id, base)
    if i.level not in ("study", "project") or note.lab:
        return
    mine = [p for p, ids in levels.projects(base).items() if note.scope_ref.dataset in ids]
    names = {f"the project {p}": ("project", p) for p in mine if i.level == "study"} | {"the whole lab": ("lab", None)}
    k, asked = i.claim_id, f"ln_ack_{i.claim_id}"
    with st.expander("Use it in other studies", key=f"ln_wide_{k}"):         # a key: a fold left open stays with its own note
        text = st.text_area("Say it so that it makes sense there: about a gene, a cell type, a gene set or a method",
                            i.text, key=f"ln_text_{k}")
        to, project = names[st.selectbox("For", list(names), index=len(names) - 1, key=f"ln_to_{k}")]
        have = conditions_of(note)
        gaps = [f for f in FIELDS if f != "panel" and not getattr(have, f).known]
        told = {f: st.text_input(f"Which {f} was it seen in?", key=f"ln_{f}_{k}", placeholder="" if f in MUST_KNOW else "optional",
                                 help=None if f in MUST_KNOW else "Left empty, the note says in every other study that this is not recorded.")
                for f in sorted(gaps, key=lambda f: f not in MUST_KNOW)}
        clash = st.session_state.get(asked, ())
        for c in clash:
            st.warning(f"This disagrees with an earlier note: “{levels.find(c, base).claim}”")
        both = bool(clash) and st.checkbox("I have read that. Keep both.", key=f"ln_both_{k}")
        if st.button("Save the wider note", key=f"ln_save_{k}"):
            try:
                levels.promote(k, to, s.by, now(), {f: v.strip() for f, v in told.items() if v.strip()}, text.strip(),
                               project=project, acknowledged_conflicts=clash if both else (), base_dir=base)
            except (levels.NotPromotable, ValueError, OSError) as e:
                if new := getattr(e, "conflicts", ()):
                    st.session_state[asked] = new
                    st.rerun()
                st.warning(f"Not saved: {e}.")
                return
            st.rerun()


def _take_back(st: Any, s: Any, i: Item, note: Any, unit: str, base: Any, *, rests: bool) -> None:
    """The author of ``note``, which is ``i`` or what it repeats, no longer stands behind it, and says why. The file stays
    (docs/memory-design.md §5). ``unit`` is the cluster whose standing call it was saved with, if any. ``rests``: a note that it
    was made from is still in use."""
    with st.expander("Take it back" if note.id == i.claim_id else f"Take your own note back: “{note.claim}”", key=f"ln_undo_{note.id}"):
        if unit:
            _say(st, f"You saved this note with your call on {unit}. Reopen that call, and the note goes back with it.")
            return
        why = st.text_input("Why does it no longer hold?", key=f"ln_why_{note.id}")
        st.caption("It will not be used any more. It stays on file as you wrote it, with your reason. "
                   + ("What it was made from stays in use until that is taken back too. " if rests else
                      "Every note made from it goes back with it. ")
                   + "To correct a note, take it back and write it again in the conversation.")
        if st.button("Take this note back", key=f"ln_back_{note.id}"):
            try:
                packs.withdraw(note.id, s.by, now(), why, base_dir=base)
            except ValueError as e:
                st.warning(f"Not taken back: {e}.")
                return
            st.rerun()


def _reviews(st: Any, s: Any, base: Any, *, waiting: bool) -> None:
    """What code noticed about the notes together. It proposes; a person accepts or leaves it."""
    found = review.propose(base)
    if not found:
        return
    _head(st, "worth a look")
    if waiting:                                       # a note may name a call nobody has asked to see
        _say(st, f"{_n(len(found), 'suggestion')} about your notes {'waits' if len(found) == 1 else 'wait'} until you have looked at "
                 "every supplied call.")
        return
    for p in found:
        with st.container(border=True):
            st.markdown(f'<div class="pano-lk-claim"><b>{KIND[p.kind]}.</b> {linked(p.reason)}</div><ul>'
                        + "".join(f"<li>{linked(t)} <span class='pano-lk-meta'>note:{clean(n)}</span></li>" for n, t in p.originals)
                        + "</ul>", unsafe_allow_html=True)
            text = st.text_area("The note that would be saved", "" if p.needs_restatement else p.text, key=f"ln_new_{p.key}",
                                placeholder="Say it about what they share, not about one cluster")
            yes, no = st.columns(2)
            if yes.button(WRITES[p.kind], key=f"ln_yes_{p.key}", width="stretch"):
                try:
                    review.accept(p, s.by, now(), text.strip() or None, conditions={}, base_dir=base)
                except (ValueError, OSError) as e:
                    st.warning(f"Not saved: {e}.")
                    return
                st.rerun()
            if no.button("Leave the notes as they are", key=f"ln_no_{p.key}", width="stretch"):
                review.reject(p, s.by, now(), base_dir=base)
                st.rerun()


def _past_cases(st: Any, s: Any, hidden: set[str]) -> None:
    """The lab's signed calls in other studies that share a cluster's strongest markers: where to look, never why
    (docs/memory-design.md §3). Only when asked, because it opens each of those studies."""
    if not s.book.builds:                             # they are found by a cluster's markers
        return
    _head(st, "past cases that look similar")
    st.markdown('<div class="conv-hint">A direction to look in, not evidence. Nothing here counts for or against a call.</div>',
                unsafe_allow_html=True)
    pick, tap = st.columns([0.35, 0.65], vertical_alignment="bottom")
    units, here = s.book.units, state.get_selected_cluster()
    unit = pick.selectbox("Cluster", units, units.index(here) if here in units else 0, key="ln_past_unit")
    if tap.button("Look in this lab’s other studies", key="ln_past_go"):
        st.session_state[_PAST] = unit, {(r["study"], r["case_id"]): (r, Case.load(r["study"], r["case_id"]).entries[-1])
                                         for r in cases.signed_elsewhere(s.study)}
    asked, signed = st.session_state.get(_PAST, ("", {}))
    if asked != unit:
        return
    if not signed:
        _say(st, "No other study here has a signed cell type, so there is nothing to compare with yet.")
        return
    genes = [n for f in s.book.top_markers(unit, 12) for n in f.names]
    found = cases.similar_cases([r for r, _ in signed.values()], genes, undecided=unit in hidden)
    if not found:
        _say(st, f"The other studies hold {_n(len(signed), 'signed cell type')}. None shares two strong markers with {unit}.")
    for p in found:
        row, signature = signed[p.study, p.case_id]
        said = [f"It was called {p.called}."] if p.called else []
        said += [f"Argued against there: {', '.join(p.ruled_out)}."] if p.ruled_out else []
        if p.label_hidden:
            said = [f"What it was called shows once you have seen the supplied call of {unit}."]
        st.markdown(f'<div class="pano-lk-card"><div class="pano-lk-claim"><b>{clean(p.unit)} in {clean(p.study)}</b> '
                    f"({clean(row['tissue'] or 'tissue not recorded')}) shares {len(p.shared_genes)} of the {len(genes)} strongest "
                    f"markers of {clean(unit)}: {clean(', '.join(p.shared_genes))}. {clean(' '.join(said))}</div>"
                    f'<div class="pano-lk-meta">signed by {clean(signature.data["person"])} on {clean(when(signature.at))} · '
                    f"case {clean(p.case_id)}</div></div>", unsafe_allow_html=True)


def _projects(st: Any, s: Any, base: Any) -> None:
    """A project is a named group of studies that a note may travel within."""
    with st.expander("Projects: studies whose notes belong together"), in_words(st):
        files.read_json(levels.folder(base) / "projects.json")               # a damaged file is said, never read as empty
        for name, ids in levels.projects(base).items():
            said, out = st.columns([0.7, 0.3], vertical_alignment="center")
            said.markdown(f"**{clean(name)}**: {clean(', '.join(ids))}")
            if s.study.id in ids and out.button("Take this study out", key=f"ln_project_out_{name}", width="stretch"):
                levels.leave_project(name, s.study.id, base, by=s.by)
                st.rerun()
        name = st.text_input("Project name", key="ln_project", help="The name of a project that is there adds the studies to it.")
        ids = st.multiselect("Studies in it", layout.available_studies(s.study.data_root), [s.study.id], key="ln_studies")
        if st.button("Save the project", key="ln_project_save", disabled=not (name.strip() and ids)):
            levels.define_project(name, ids, base, by=s.by)
            st.rerun()
