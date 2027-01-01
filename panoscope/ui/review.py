"""Evidence-first annotation review (interface §5.3): the candidate types' reference
lists and corpus cards under the markers, the proposal one tap away, the commit bar,
and after a call the biologist's assessment beside the proposal's.

Reference data selects which genes are shown; every state is the lattice's. Corpus
dissent is a display flag: nothing here reaches ``verify``.
"""
from __future__ import annotations

import html
from typing import Any

from panoscope.agent import config as cfg
from panoscope.agents.evidence import plain
from panoscope.core import measure
from panoscope.data.study import NOT_YET_CALLED
from panoscope.pipeline import decisions as D
from panoscope.types.measured import MeasuredState
from panoscope.types.subject import gene, subject
from panoscope.ui import data_access as da
from panoscope.ui import evidence_table as et
from panoscope.ui import spatial_stage, surface

#: The rail's mark per decision state.
MARK = {D.OPEN: "○", D.ACCEPTED: "✓", D.OVERRIDDEN: "✎", D.DEFERRED: "…"}
_DISSENT = "In window, dissent:"
_TAPPED = "rv_tapped"
_CSS = ("<style>.pano-rv-cand{font-size:12px;line-height:1.7;padding:2px 0}"
        ".pano-rv-cand .pano-sf-glyph{display:inline-block;margin:0 5px}"
        ".pano-rv-assess{border:1px solid var(--hair2);border-radius:6px;padding:8px 10px;"
        "font-size:13px}</style>")


def _esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _view() -> Any:
    from panoscope.reference import view

    return view.for_study(cfg.current_study())


def revealed(cluster: str) -> bool:
    """May the proposal show: somebody asked to see it, or gave a call. Kept in the case, so it survives a refresh."""
    return cluster not in da.hidden()


def _asked_to_see(cluster: str) -> None:
    """The toggle's tap, on record: seeing a label first can sway a judgement."""
    import streamlit as st

    from panoscope.ui import state

    st.session_state[f"rv_off_{cluster}"] = not st.session_state[f"rv_reveal_{cluster}"]
    if st.session_state[f"rv_reveal_{cluster}"]:
        state.apply_session_study()              # a callback runs before app.py does
        da.session().reveal(cluster)
        st.session_state[_TAPPED] = "proposal"


def _stay(spot: str, marker: str = "") -> None:
    """Keep the place of a tap in view: the notes that waited for the call fill the table above it, and push it away.
    ``marker`` makes the script new when the same place is tapped again."""
    import streamlit as st

    if st.session_state.get(_TAPPED) == spot:
        del st.session_state[_TAPPED]
        st.iframe(f"<script>/*{marker}*/setTimeout(function(){{var e=window.frameElement,y=e.getBoundingClientRect().top;"
                  "if(y<0||y>window.parent.innerHeight)e.scrollIntoView({block:'center'});},60);</script>", height=1)


def gene_states(built: Any, genes: tuple[str, ...]) -> list[tuple[str, MeasuredState]]:
    """Each gene's state for this unit: the record's own item, else the same lattice."""
    have = {i.subject.display().upper(): i.measured.state for i in built.evidence.items}
    return [(g, have.get(g.upper()) or measure.resolve(
        subject("gene", g=gene(g)), built.world, built.reported).value.state) for g in genes]


def candidates_html(built: Any, view: Any) -> str:
    """One line per candidate type: its canonical markers, each with its state glyph."""
    rows = [(ct, gene_states(built, view.canonical(ct))) for ct in D.label_space(view)[0]]
    if not rows:
        return ('<div class="pano-sf-empty">no candidate cell types in reference data '
                'for this tissue</div>' + sources_html(view))
    # A viewing order only: types with more observed canonical markers first, then by name.
    rows.sort(key=lambda r: -sum(s is MeasuredState.OBSERVED for _, s in r[1]))
    panel, left = [f for f in built.world.frames if f.name.startswith("panel:")], cfg.current_study().left_out
    out = ['<div class="pano-sf-block">reference canonical markers, per candidate type '
           '&middot; reference selects, the measurement answers</div>']
    for ct, genes in rows:
        chips = " ".join(
            f'<span class="pano-sf-glyph s-{s.value}" title="{_esc(surface.LEFT_OUT if g.upper() in left else surface.word(s, any(f.contains(gene(g)) for f in panel)))}" '
            f'data-claim="{_esc(subject("gene", g=gene(g)).key)}">'
            f'{surface._GLYPH[s][0]} {_esc(g)}</span>' for g, s in genes)
        out.append(f'<div class="pano-rv-cand"><b>{_esc(plain(ct))}</b> '
                   f'{chips or "<i>no canonical marker listed</i>"}</div>')
    return "".join(out) + sources_html(view)


def sources_html(view: Any) -> str:
    """Where these lists come from, what could not be read, and what no source could be narrowed by."""
    out = [f"Lists read: {', '.join(n for n, _ in view.releases) or 'none'}."]
    if missing := view.graph.unavailable:
        out.append(f"Not on this computer, so not read: {', '.join(missing)}.")
    out += [f"{x}." for x in view.scope if not x.startswith(tuple(f"{m}:" for m in missing))]
    out.append("Known markers come mostly from dissociated cells. Here the cells were measured in place, so a marker can behave differently.")
    return f'<div class="pano-ev-conc">{_esc(" ".join(out))}</div>'


def card_lines(study_id: str, cell_types: tuple[str, ...], platform: str = "") -> list[str]:
    """Each candidate's corpus card as text; dissent marked as a flag. Not built: one line."""
    from panoscope.corpus import cards
    from panoscope.corpus.build import header
    from panoscope.corpus.store import held

    try:
        corpus = held(study_id)
    except Exception:  # noqa: BLE001 - CorpusUnavailable, or a cache inside the repo
        return [header(study_id)]
    out: list[str] = []
    for ct in cell_types:
        lines = cards.cell_type_card(corpus, ct, platform).lines()
        out.append(f"{ct}: {lines[0]}")
        out += [("⚑ dissent (a flag, never sets verify):" if ln == _DISSENT else ln)
                for ln in lines[1:]]
    return out


def _assess_html(title: str, label: str, v: Any, claim: str, steps: tuple[str, ...] = (), reads_as: str = "") -> str:
    """One side of the side-by-side: the band function's output on one label, and what set it."""
    flag = " &#9873; verify" if v.verify else ""
    note = f'<div class="pano-sf-dim">{_esc(reads_as)}</div>' if reads_as else ""
    return (f'<div class="pano-rv-assess" data-claim="{_esc(surface.anchored(claim, what=title))}">'
            f'<div class="pano-eyebrow">{_esc(title)}</div><b>{_esc(plain(label))}</b>'
            f'<div>{_esc(v.band)}{flag}</div>'
            f'<ul class="pano-sf-steps">{"".join(f"<li>{_esc(x)}</li>" for x in steps)}</ul>{note}</div>')


def _tension_line(note_id: str) -> str:
    """The override note's literature check, derived at its draft: a display flag only."""
    from panoscope.agent import memory, tools
    from panoscope.claims.notes import lookup_state
    from panoscope.corpus.store import Resolution

    n = memory.get_note(note_id, tools.memory_base_dir())
    if n is None:
        return ""

    def body(t: Any) -> str:
        state = lookup_state(t)
        return (f"{len(t.agree)} agree / {len(t.dissent)} dissent (dissent is a flag, "
                "never sets verify)" if state is Resolution.RESOLVED
                else "literature thin" if state is Resolution.NOT_FOUND
                else "not looked up, so it cannot settle this")
    since = memory.compared_since(n)
    later = f". In the papers held today: {body(since)}" if since else ""
    return f"literature check on your call: {body(n.tension)}{later} [note:{note_id}]"


def decision_bar(cluster: str, view: Any) -> None:
    """Accept, call it yourself, or defer; once decided, reopen. One bar, on both pages, saved in one place."""
    import streamlit as st

    from panoscope.cases import view as cases
    from panoscope.ui.conversation import BASIS, EXCLUDE, ask_why, in_words, new_results, seg

    s, now = da.session(), D.state({cluster: da.decision(cluster)}, cluster)
    st.markdown(f'<div class="pano-sf-block">decision &middot; {_esc(now.lower())}</div>', unsafe_allow_html=True)
    if now != D.OPEN:
        st.session_state.pop(f"rv_sure_{cluster}", None)      # once reopened, a flagged call takes both taps again
        sent = s.reported(cluster)
        why = st.text_input(f"Report {sent} went out with this decision. Why reopen it?", key=f"rv_why_{cluster}") if sent else ""
        if st.button("Reopen", key=f"rv_reopen_{cluster}", disabled=bool(sent) and not why.strip(),
                     help="Take this decision back. The signed record stays."):
            with in_words(st):
                s.reopen(cluster, why=why)
                st.session_state[_TAPPED] = "decision"
                st.rerun()
        return
    waiting = any(c["card"] == "decision" and c["cluster"] == cluster and c["analysis"] == "marker-analysis" for c in s.cards())
    if waiting:
        st.caption("Save or discard the draft in the conversation first.")
    proposal, seen, locked = da.verdict_for(cluster), revealed(cluster), new_results(st, s, "call")

    def save(action: str, **what: Any) -> None:
        with in_words(st):
            s.decide(cluster, action, why=why or "", **what)
            st.session_state[_TAPPED] = "decision"
            st.rerun()

    def rests_on(key: str) -> dict[str, str]:
        kind = seg(st, "It rests on", BASIS, BASIS[0][1], f"rv_basis_{key}")
        words = st.text_input("In a few words, if you like", key=f"rv_words_{key}")
        return {"kind": kind, "basis": words.strip() or {v: n for n, v in BASIS}[kind]}

    why = ask_why(st, s, cluster, "marker-analysis", f"rv_again_{cluster}")
    a, b, c = st.columns(3)
    if a.button("Accept proposal", key=f"rv_accept_{cluster}", width="stretch",
                disabled=locked or waiting or not seen or proposal.cell_type == NOT_YET_CALLED or why is None):
        if not proposal.verify:
            save("accept")
        st.session_state[f"rv_sure_{cluster}"] = True
    b.toggle("Call it yourself", key=f"rv_calling_{cluster}", disabled=waiting)
    if c.button("Defer", key=f"rv_defer_{cluster}", width="stretch", disabled=locked or waiting or why is None):
        save("defer")
    if proposal.verify and st.session_state.get(f"rv_sure_{cluster}"):
        st.markdown('<div class="pano-ev-conc">This call is flagged for re-checking. What did you check?</div>',
                    unsafe_allow_html=True)
        checked = rests_on(f"sure_{cluster}")
        if st.button("Accept it all the same", key=f"rv_sure_save_{cluster}", type="primary", disabled=locked):
            save("accept", **checked)
    if st.session_state.get(f"rv_calling_{cluster}") and not waiting:
        cands, expected = D.label_space(view, cases.expected_types(cfg.current_study()))
        pick = st.selectbox("Cell type", cands + expected, index=None, key=f"rv_pick_{cluster}", placeholder="a candidate type")
        free = st.text_input("or your own label", key=f"rv_free_{cluster}")
        label = (free or "").strip() or pick
        rests = rests_on(cluster)
        out = st.checkbox(EXCLUDE, key=f"rv_exclude_{cluster}")
        if st.button("Save call", key=f"rv_save_{cluster}", type="primary", disabled=locked or not label):
            save("override", label=label, exclude=out, **rests)


def render_review(cluster: str) -> None:
    """Under the marker table: the candidate types, the literature, and the proposal once tapped."""
    import streamlit as st

    built = et.unit_build(cluster)
    if built is None:
        return
    view = _view()
    st.markdown(_CSS + candidates_html(built, view), unsafe_allow_html=True)
    lines = card_lines(cfg.DATASET_ID, D.label_space(view)[0], da.tissue_platform()[1])
    st.markdown('<div class="pano-sf-block">literature, per candidate type</div>'
                + "".join(f'<div class="pano-ev-conc">{_esc(ln)}</div>' for ln in lines),
                unsafe_allow_html=True)

    ss, key, seen = st.session_state, f"rv_reveal_{cluster}", f"rv_seen_{cluster}"
    if key not in ss or (revealed(cluster) and not ss.get(seen)):
        ss[seen] = revealed(cluster)                      # once, however it was shown: whoever switches it off keeps it off
        ss[key] = ss[seen] and not ss.get(f"rv_off_{cluster}")
    proposal = da.verdict_for(cluster).cell_type
    if st.toggle("Show the proposal (call and band)", key=key, on_change=_asked_to_see, args=(cluster,)):
        # The proposal as built, never the override-aware display label.
        hv = {**et._header_values(cluster), "label": proposal}
        if proposal == NOT_YET_CALLED:
            hv["confidence"] = ""
        st.markdown(surface.header_html(et.spec_for(built), hv), unsafe_allow_html=True)
        # The call that stands, the supplied one where somebody gave another, and what else the markers point at.
        rival = next((d.outcome for d in built.record.decisions if d.rule == "rival:asked"), "")
        spatial_stage.render_known(cluster, [(plain(t), *known) for t in dict.fromkeys((da.display_cell_type(cluster), proposal, rival))
                                             for known in gene_states(built, view.canonical(t))])
    _stay("proposal")


def render_decision(cluster: str) -> None:
    """The decision, and once called, the same band function on both labels side by side."""
    import streamlit as st

    from panoscope.cases import view as cases

    built = et.unit_build(cluster)
    if built is None:
        return
    view, proposal = _view(), da.verdict_for(cluster).cell_type
    decision_bar(cluster, view)
    decs = {cluster: da.decision(cluster)}
    _stay("decision", D.state(decs, cluster))
    label = D.call(decs, cluster)
    if label is None:          # open or deferred: no call, so nothing to assess
        s = da.session()
        if waits := cases.put_off(s.study, cluster, decs[cluster], s.desk("case_lead").book):
            st.markdown(f'<div class="pano-ev-conc">{_esc(waits)}</div>', unsafe_allow_html=True)
        return
    got = D.assessments(built, label, view)
    note_id = decs[cluster].get("note_id")
    left, right = st.columns(2)
    left.markdown(_assess_html("Proposal", proposal, got.proposal, et._unit_key(cluster)), unsafe_allow_html=True)      # its steps are above
    right.markdown(_assess_html("Your call", label, got.biologist,
                                f"note:{note_id}" if note_id else et._unit_key(cluster),
                                et.band_steps(cluster, label, got.because), got.reads_as), unsafe_allow_html=True)
    if note_id and (line := _tension_line(note_id)):
        st.markdown(f'<div class="pano-ev-conc">{_esc(line)}</div>', unsafe_allow_html=True)
