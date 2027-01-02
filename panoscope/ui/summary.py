"""Summary: the whole study on one page.

Every cluster with its decision, what was tested and what is still open; then the lab's notes, what
the panel can settle, and the report. Nothing here computes a value. A decision is made by the same
bar as on the marker page, and text counts as an edit only when a person typed it.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import html
import json
import math
from contextlib import suppress
from dataclasses import replace
from typing import Any
from urllib.parse import urlencode

from panoscope.agent import config as cfg
from panoscope.agent.types import ClusterVerdict
from panoscope.agents.models import NoModel
from panoscope.cases import view
from panoscope.cases.bench import now, when
from panoscope.cases.store import Case, CaseError
from panoscope.core.verdict import _coverage_floor
from panoscope.data.study import NOT_YET_CALLED
from panoscope.pipeline import decisions as D
from panoscope.ui import case_panel, conversation, lab_notes, papers, report, results_page, review, state, surface
from panoscope.ui import data_access as da
from panoscope.ui import format as fmt
from panoscope.ui.conversation import clean, linked, new_results
from panoscope.ui.results_page import _n

_OVERALL, _NOTES, _PAPERS, _PANEL, _CAVEATS = "overall", "labnotes", "papers", "panel", "caveats"
_SECTIONS = ((_OVERALL, "All clusters"), (_NOTES, "Lab notes"), (_PAPERS, "Papers"), (_PANEL, "This panel"), (_CAVEATS, "Caveats"))
_K_ACTIVE = "sum_active_section"
_FILES = (("docx", "Word", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
          ("pdf", "PDF", "application/pdf"), ("csv", "CSV", "text/csv"), ("cells.csv", "Cells", "text/csv"))

#: Said where a person's own words may no longer fit: the call, the results or the caveats have changed since.
_OTHER_DRAFT = "your text was written over another draft"

_CSS = """
.pano-sum-title { font-size: 23px; font-weight: 700; letter-spacing: -.02em; color: var(--ink); margin: 2px 0 5px; }
.pano-sum-sub { font-size: 12.5px; color: var(--muted); line-height: 1.5; max-width: 74ch; margin: 0 0 10px; }
.st-key-pano_subnav { max-width: 600px; margin: 0 0 14px; background: var(--paper); border: 1px solid var(--hair);
  border-radius: 10px; padding: 3px; }
.st-key-pano_subnav [data-testid="stHorizontalBlock"] { gap: 3px; }
.st-key-pano_subnav div[data-testid="stButton"] > button { background: transparent !important; border: 0 !important;
  box-shadow: none !important; border-radius: 7px !important; min-height: 0 !important; padding: 6px 10px !important;
  font-size: 12.5px !important; font-weight: 500 !important; color: var(--muted) !important; }
.st-key-pano_subnav div[data-testid="stButton"] > button:hover { background: var(--hair2) !important; color: var(--ink) !important; }
.st-key-pano_subnav div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] { background: var(--accent-soft) !important;
  color: var(--accent) !important; font-weight: 600 !important; }
.pano-lead { font-size: 14px; line-height: 1.5; color: var(--muted); margin: 2px 0 12px; }
.pano-lead b { color: var(--ink); font-weight: 700; }
.pano-lead .need { color: var(--absent); font-weight: 600; }
.st-key-pano_tblcard { background: var(--paper); border: 1px solid var(--hair); border-radius: 14px; padding: 4px 18px 8px; }
.pano-cfb { font-family: var(--mono); font-size: 10px; font-weight: 600; padding: 2px 8px; border-radius: 5px;
  white-space: nowrap; background: #EFF2F3; }
.pano-cfb-vh { color: #0F5B65; } .pano-cfb-h { color: #1F6F79; } .pano-cfb-mh { color: #316B73; }
.pano-cfb-m { color: #5C646B; } .pano-cfb-l { color: #5C646B; }
.ptbl { width: 100%; border-collapse: collapse; table-layout: auto; }
.ptbl, .ptbl th, .ptbl td, .ptbl tr { border: 0 !important; background: transparent; }
.ptbl thead th { text-align: left; font-family: var(--mono); font-size: 9.5px; text-transform: uppercase; letter-spacing: .08em;
  color: var(--muted); font-weight: 600; padding: 4px 14px 10px 0; white-space: nowrap; border-bottom: 1px solid var(--hair) !important; }
.ptbl td { padding: 9px 14px 9px 0; border-bottom: 1px solid var(--hair2) !important; vertical-align: top; font-size: 12px;
  color: var(--muted); line-height: 1.55; }
.ptbl tbody tr:last-child td { border-bottom: 0 !important; }
.ptbl tbody tr:hover td { background: #FAFCFC; }
.ptbl .c-mark { width: 24px; text-align: center; color: var(--accent); font-size: 14px; }
.ptbl .c-cid, .ptbl .c-ct, .ptbl .c-conf, .ptbl .c-test { white-space: nowrap; }
.ptbl a.cid { font-family: var(--mono); font-size: 12px; font-weight: 600; color: var(--accent); }
.ptbl .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 8px; }
.ptbl .ct { font-size: 13.5px; font-weight: 600; color: var(--ink); }
.ptbl .yours { font-family: var(--mono); font-size: 9px; font-weight: 700; color: var(--accent); background: var(--accent-soft);
  padding: 1px 5px; border-radius: 4px; margin-left: 7px; }
.ptbl .cav { color: var(--absent); font-weight: 600; }
.pano-ovw { border: 1px solid var(--hair); border-radius: 12px; padding: 9px 16px; margin: 14px 0 6px; font-size: 12.5px;
  color: var(--muted); line-height: 1.6; }
.pano-ovw summary { cursor: pointer; color: var(--ink); font-weight: 600; }
.pano-ref-cap { font-family: var(--mono); font-size: 10px; text-transform: uppercase; letter-spacing: .09em; color: var(--ink);
  font-weight: 700; margin: 18px 0 7px; }
.pano-ref-cap .meta { color: var(--muted); font-weight: 500; margin-left: 9px; }
.pano-ws-head { display: flex; align-items: baseline; gap: 10px; padding: 0 0 6px; }
.pano-ws-head .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.pano-ws-head .cid { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.pano-ws-head .ct { font-size: 18px; font-weight: 700; color: var(--ink); }
.pano-ws-head .cf { font-size: 10px; padding: 2px 8px; }
.pano-sum-flag { font-family: var(--mono); font-size: 10px; font-weight: 600; color: var(--absent); background: var(--absent-bg);
  padding: 2px 7px; border-radius: 6px; }
.pano-lk-card { border: 1px solid var(--hair); border-radius: 11px; padding: 11px 13px; margin: 8px 0; background: var(--paper); }
.pano-lk-claim { font-size: 13px; color: var(--ink); line-height: 1.5; }
.pano-lk-meta { font-size: 11.5px; color: var(--muted); margin-top: 6px; line-height: 1.5; }
.pano-lk-meta .sco { background: var(--accent-soft); color: var(--accent); padding: 2px 7px; border-radius: 5px; }
.pano-lk-empty { font-size: 12.5px; color: var(--muted); border: 1px dashed var(--hair); border-radius: 10px; padding: 14px; margin-bottom: 10px; }
div[class*="st-key-ws_"] textarea { font-size: 13.5px !important; line-height: 1.65 !important; border-radius: 12px !important; }
"""


def render_summary_page() -> None:
    import streamlit as st

    st.markdown(f"{surface._CSS}<style>{_CSS}</style>", unsafe_allow_html=True)
    try:
        verdicts = da.composed_verdicts()
    except Exception as exc:  # noqa: BLE001 - no method output is a message, not a crash
        st.warning(f"This study has no readable method output, so there is nothing to review or decide here yet: {exc}")
        return
    by_id = {v.cluster: v for v in verdicts}
    if (c := st.query_params.get("drill")) in by_id:      # a cluster id clicked in the table
        _go(c)
        del st.query_params["drill"]
    active = st.session_state.get(_K_ACTIVE, _OVERALL)
    main, chat = st.columns([880, 474], gap="small")
    with main:
        drafts, rep = _drafts(st) if verdicts else ({}, None)     # with no call to make there is nothing to export
        _head(st, drafts, rep)
        with st.container(key="pano_subnav"):
            for col, (name, label) in zip(st.columns(len(_SECTIONS)), _SECTIONS):
                col.button(label, key=f"snav_{name}", width="stretch", on_click=_go, args=(name,),
                           type="primary" if active == name or (name == _OVERALL and active in by_id) else "secondary")
        if active in by_id:
            _cluster(st, by_id[active], drafts)
        elif active == _NOTES:
            lab_notes.render()
        elif active == _PAPERS:
            papers.render(cfg.current_study())
        elif active == _PANEL:
            _panel(st)
        elif active == _CAVEATS:
            _caveats(st, drafts)
        else:
            _board(st, verdicts, drafts)
    with chat:
        conversation.render("marker-analysis", active) if active in by_id else conversation.render("")


def _go(section: str) -> None:
    import streamlit as st

    st.session_state[_K_ACTIVE] = section
    state.set_selected_cluster(section)                   # ignores anything that is not a cluster


# ------------------------------------------------------------------------- text for the report
def _skey(name: str) -> str:
    """``name`` for this study's folder, so one study's text can never be saved into another's."""
    return f"{name}__{hashlib.sha1(str(cfg.current_study().dir).encode()).hexdigest()[:8]}"


def _drafts(st: Any) -> tuple[dict[str, str], Any]:
    """What code would write for each part of the report, and the report it goes into. Neither names a hidden call."""
    try:
        rep = report.build_report_from_sources()
        enriched = {e.cluster: e for e in da.all_enrichments()} if da.enrichment_available() else {}
        return ({s.cluster: report.default_cluster_summary(s) for s in rep.sections}
                | {"global": report.global_check_text(da.holistic(da.hidden()), da.pathway_themes() if enriched else None),
                   _CAVEATS: report.caveats_text(da.reported_verdicts(), enriched, len(da.panel_names()), rep.sections)}), rep
    except Exception as exc:  # noqa: BLE001 - say what is missing; the rest of the page still works
        st.warning(f"This study is missing something the report needs, so there is no write-up or export: {exc}")
        return {}, None


def _edits(st: Any) -> tuple[dict[str, str], dict[str, str]]:
    """What people typed over a draft, and the draft each text was typed over: kept here, and on disk."""
    return st.session_state.setdefault(_skey("edits"), da.summary_edits(cfg.current_study().id))


def _typed(name: str, draft: str, undo: bool = False) -> None:
    import streamlit as st

    state.apply_session_study()                           # a callback runs before app.py does
    (edits, over), text = _edits(st), st.session_state.get(_skey(f"ws_{name}"), draft)
    for held in (edits, over):
        held.pop(name, None)
    if not undo and text != draft:
        edits[name], over[name] = text, draft
    try:
        da.save_summary_edits(edits, over, cfg.current_study().id, saved_at=datetime.datetime.now().isoformat(timespec="seconds"))
        st.session_state.pop(_skey("unsaved"), None)
    except OSError as exc:
        st.session_state[_skey("unsaved")] = str(exc)


def _editor(st: Any, name: str, draft: str) -> None:
    """One part of the report. A draft that changes under an untouched box is never taken for a person's words."""
    edits, over = _edits(st)
    key, mine = _skey(f"ws_{name}"), edits.get(name)
    if mine is None:
        st.session_state[key] = draft
    else:
        st.session_state.setdefault(key, mine)
    if over.get(name, draft) != draft:
        st.warning(f"{_OTHER_DRAFT.capitalize()}. Check that it still fits, or go back to the draft.")
    text = st.session_state[key]
    lines = sum(max(1, math.ceil(len(x) / 95)) for x in text.split("\n"))
    st.text_area("Goes into the report as you leave it", key=key, height=min(1600, max(6, lines) * 22 + 28),
                 on_change=_typed, args=(name, draft))
    if why := st.session_state.get(_skey("unsaved")):
        st.error(f"Your text could not be saved to disk: {why}")
    if mine is not None:
        st.button("Go back to the draft", key=f"undo_{name}", on_click=_typed, args=(name, draft, True))


def _head(st: Any, drafts: dict[str, str], rep: Any) -> None:
    """The title, the report, and the reports that went out before it."""
    left, right = st.columns([0.62, 0.38], vertical_alignment="center")
    study, s = cfg.current_study(), da.session()
    left.markdown(f'<div class="pano-sum-title">Summary</div><div class="pano-sum-sub">'
                  f'{clean(" · ".join(p for p in (study.tissue, study.platform) if p) or study.id)}. Every number is the '
                  "method’s own, and every paper was looked up, never remembered.</div>", unsafe_allow_html=True)
    offered = _freeze(st, right, s, drafts, rep) if rep is not None else ""
    if before := {r["id"]: f"{r['id']}, frozen {when(r['at'])} by {r['by']}" for r in reversed(s.reports.rows) if r["id"] != offered}:
        which = right.selectbox("Earlier reports", list(before), index=None, format_func=before.get, key=_skey("earlier"),
                                placeholder="Choose one to download it")
        if which and not _downloads(right, s, which, tag=f"_{which}"):
            right.caption(f"No file of report {which} is kept here.")


def _downloads(where: Any, s: Any, which: str, said: str = "", tag: str = "") -> bool:
    """A button for each file that is kept of one report, and what to know about them. False when there is none."""
    kept = [(kind, label, mime, p) for kind, label, mime in _FILES if (p := s.report_file(which, kind)).is_file()]
    for col, (kind, label, mime, p) in zip(where.columns(len(_FILES)), kept):
        col.download_button(label, p.read_bytes(), p.name, mime, key=f"dl_{kind}{tag}", width="stretch")
    if kept and kept[-1][0] == "cells.csv":
        said += " Cells has your call for each cell, for squidpy or napari, and keeps your sample names."
    if kept and said:
        where.caption(said.strip())
    return bool(kept)


def _freeze(st: Any, right: Any, s: Any, drafts: dict[str, str], rep: Any) -> str:
    """The report on what is decided now: refused while a cluster is undecided, then one deliberate step. The ID of the one
    whose files are offered, if it was made. They are read from the lab's own folder, so a refresh or a colleague finds them."""
    if refusal := D.export_refusal(cfg.CLUSTER_ORDER, da.decisions()) or " ".join(view.out_of_step(s.study).values()):
        right.caption(refusal)
        return ""
    edits, over = _edits(st)
    val = {**drafts, **{k: v for k, v in edits.items() if k in drafts}}
    parts = [(x.cluster, x.cell_type, x.confidence, x.verify, val[x.cluster]) for x in rep.sections]
    whole = json.dumps([parts, val, da.decisions(), s.book.fingerprint, rep.cases], sort_keys=True, default=str, ensure_ascii=False)
    version = hashlib.sha256(whole.encode()).hexdigest()[:12]
    made = (s.reports.rows or [{}])[-1]
    if made.get("version") == version and _downloads(
            right, s, made["id"], f"Report {made['id']}, frozen {when(made['at'])} by {made['by']}. Change anything and it needs freezing again."):
        if lost := report.not_in_pdf(whole + made["by"]):
            right.caption(f"The PDF cannot print {', '.join(lost)}, and shows ? instead. The Word file has every letter.")
        return made["id"]
    if not right.toggle("Freeze the report", key="sum_freeze"):
        return ""
    with st.container(border=True):
        lines, flagged = view.board(s.desk("case_lead").book), {x.cluster for x in rep.sections if x.verify}
        other = {k for k, draft in over.items() if draft != drafts.get(k, draft)}
        doubts = [(x.unit, [w for w, on in (("not settled", x.decided == "deferred"), ("flagged for re-checking", x.unit in flagged),
                                            ("never tested", not x.tests), (f"{x.open_points} still open", x.open_points),
                                            ("decided on older results", x.out_of_date), (_OTHER_DRAFT, x.unit in other)) if on])
                  for x in lines] + [("Caveats", [_OTHER_DRAFT] if _CAVEATS in other else [])]
        st.markdown("**This goes out with your name on it.** What a reader will see as unsettled:<br>"
                    + "<br>".join(f"{clean(name)}: {clean(', '.join(w))}" for name, w in doubts if w), unsafe_allow_html=True)
        locked = new_results(st, s, "report")
        if st.button("Confirm and make the files", key="sum_freeze_go", type="primary", disabled=locked):
            which, at = s.next_report, now()                 # one number and one time, on the record and in every file
            kw = dict(dataset=rep.dataset, generated_at=when(at), global_check=val["global"], caveats=val[_CAVEATS],
                      lab_notes=rep.dataset_notes, report_model=replace(rep, stamp=_stamp(s, which, at), generated_at=when(at)))
            files = {"docx": report.working_docx(parts, **kw), "pdf": report.working_pdf(parts, **kw), "csv": da.verdict_csv()}
            with suppress(FileNotFoundError):            # a study can hold results and no table of cells
                files["cells.csv"] = da.cells_csv()
            try:
                s.record_report(version, files, which, at)
            except (OSError, CaseError) as exc:
                st.error(f"The report could not be saved, so it was not made: {exc}")
                return ""
            st.rerun()
    return ""


def _stamp(s: Any, which: str, at: str) -> str:
    """Which report this is, what it was made from, and what changed since the one before."""
    last, manifest = (s.reports.rows or [None])[-1], (s.study.dir / "manifest.json").read_bytes()
    out = (f"Report {which}, frozen {when(at)} by {s.by}. Study manifest "
           f"{hashlib.sha256(manifest).hexdigest()[:12]}, evidence {s.book.fingerprint[:12]}.")
    if last is None:
        return out
    again = [c for c, d in da.decisions().items() if d.get("at", "") > last["at"]]
    return (f"{out}\nDecided again since report {last['id']} of {when(last['at'])}: {', '.join(again) or 'none'}."
            + ("" if last["evidence"] == s.book.fingerprint else " The study's results changed since then too."))


# ------------------------------------------------------------------------------- all clusters
def _board(st: Any, verdicts: list[ClusterVerdict], drafts: dict[str, str]) -> None:
    s, hidden = da.session(), da.hidden()
    lines = {x.unit: x for x in view.board(s.desk("case_lead").book)}
    st.markdown(lead_html(verdicts, lines), unsafe_allow_html=True)
    if hidden:
        st.markdown(f'<div class="conv-hint">{_hidden(len(hidden))} hidden, so that you can look at the evidence '
                    "first.</div>", unsafe_allow_html=True)
        st.button("Show every supplied call", key="sum_show_all", on_click=_show, args=(tuple(sorted(hidden)),))
    if verdicts:
        with st.container(key="pano_tblcard"):
            st.markdown(table_html(verdicts, lines, {j.case.subject for j in s.jobs if j.active}), unsafe_allow_html=True)
    from panoscope.corpus.build import header

    st.caption(f"Papers: {header(cfg.current_study().id)}.")       # so that no quote never reads as nothing found
    if said := view.expected(s.desk("case_lead").book):
        st.markdown('<div class="pano-sf-block">what you said you expect here</div>'
                    + "".join(f'<div class="pano-ev-conc">{clean(x)}</div>' for x in said), unsafe_allow_html=True)
    for said in [*Case.damaged(s.study.id), *view.out_of_step(s.study).values()]:
        st.warning(said)
    _accept_rest(st, s, [lines[v.cluster] for v in verdicts if v.cluster in lines])
    _study_check(st, s)
    if drafts and not hidden:                             # it names every call
        st.markdown('<details class="pano-ovw"><summary>How the clusters compare</summary>'
                    + "".join(f"<p>{linked(p)}</p>" for p in drafts["global"].split("\n\n") if p.strip()) + "</details>",
                    unsafe_allow_html=True)


def _hidden(n: int) -> str:
    return f"{_n(n, 'supplied call')} {'is' if n == 1 else 'are'}"


def _show(units: tuple[str, ...]) -> None:
    state.apply_session_study()                           # a callback runs before app.py does
    s = da.session()
    for u in units:
        s.reveal(u, how="tapped to show it on the summary")


def lead_html(verdicts: list[ClusterVerdict], lines: dict[str, view.Line]) -> str:
    if not verdicts:
        has = "; ".join(f"{a.replace('-', ' ')}, on the {results_page.PAGE[a]} page" for a in da.session().book.analyses)
        return ('<div class="pano-lead">There is no call to make here: a call is made from jazzPanda’s markers, and this study has none. '
                + (f"It does hold: {has}." if has else "It holds no other result either. One made elsewhere can be added on the More page.")
                + "</div>")
    done, flagged = da.decisions(), sum(v.verify and not (lines.get(v.cluster) and lines[v.cluster].decided) for v in verdicts)
    n = sum(v.cluster in done for v in verdicts)
    need = f' <span class="need">{flagged} still to decide {"is" if flagged == 1 else "are"} flagged for re-checking.</span>' if flagged else ""
    return f'<div class="pano-lead"><b>{n} of {len(verdicts)} clusters decided.</b>{need} Open a cluster to see its evidence.</div>' + "".join(
        f'<div class="pano-lead">{html.escape(x)}</div>' for x in da.session().book.unmarked.values())


def table_html(verdicts: list[ClusterVerdict], lines: dict[str, view.Line], working: set[str]) -> str:
    """One row per cluster. A call nobody has asked to see is said to be hidden, and only its markers show."""
    import streamlit as st

    done, link = da.decisions(), {k: v for k, v in st.query_params.items() if k in ("study", "root")}
    rows = []
    for v in verdicts:
        c, x = v.cluster, lines.get(v.cluster)
        mark = D.state(done, c)
        if v.cell_type == NOT_YET_CALLED:
            call, band = NOT_YET_CALLED, ""
        elif x is None or x.hidden:
            call, band = "hidden", ""
        else:
            yours = f' <span class="yours">your call{", excluded" if x.excluded else ""}</span>' if mark == D.OVERRIDDEN else ""
            call = f'<span class="ct">{clean(v.cell_type.replace("_", " "))}</span>{yours}'
            band = _badge(v.confidence) + (' <span class="cav" title="flagged for re-checking">&#9873;</span>' if v.verify else "")
        href = html.escape("?" + urlencode({"page": "summary", **link, "drill": c}))
        rows.append(f'<tr><td class="c-mark" title="{mark.lower()}">{review.MARK[mark]}</td>'
                    f'<td class="c-cid"><a class="cid" href="{href}" target="_self">{clean(c)}</a></td>'
                    f'<td class="c-ct"><span class="dot" style="background:{fmt.cluster_color(c)}"></span>{call}</td>'
                    f'<td class="c-conf">{band}</td><td class="c-test">{_tested(x, c in working)}</td>'
                    f'<td>{_biology(v, shown=bool(band))}</td></tr>')
    return ('<table class="ptbl"><thead><tr><th></th><th>Cluster</th><th>Cell type</th><th>Confidence</th><th>Tested</th>'
            f'<th>Biology</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def _tested(x: view.Line | None, working: bool) -> str:
    if working:
        return "being tested"
    said = f"{x.tests} test{'' if x.tests == 1 else 's'}, {x.open_points} open" if x and x.tests else "not tested"
    if x and x.out_of_date and (x.decided or x.tests):    # a changed study takes no call back, so the row says it
        said += "; decided on older results" if x.decided else " (older results)"
    return said


def _badge(band: str) -> str:
    return f'<span class="pano-cfb pano-cfb-{fmt.confidence_chip(band)[0].removeprefix("cf-")}">{clean(band)}</span>' if band else ""


def _biology(v: ClusterVerdict, *, shown: bool) -> str:
    """The cited note on the call, and the markers. The note names the call, so it waits for it."""
    note = da.celltype_note_for(v) if shown else {}
    genes = ", ".join(clean(g) for g in v.key_markers[:4])
    out = [linked(note["summary"])] if note.get("summary") else ["No paper is quoted for this call."] if shown else []
    if note.get("pmid"):
        out.append(linked(f"pmid:{note['pmid']}"))
    if genes:
        out.append(f"Key markers: {genes}.")
    if shown and v.verify:
        out.append(f'<span class="cav">Re-check: {clean(flag_reason(v))}</span>')
    return " ".join(out)


def flag_reason(v: ClusterVerdict) -> str:
    """Why the fixed rules flagged this call, read off the verdict."""
    if not da.session().book.listed(v.cell_type):
        return "there is no reference marker list for this name here"
    ev = sorted(v.evidence, key=lambda e: e.glm_coef, reverse=True)
    if len(ev) <= 2:
        return f"it rests on {len(ev)} marker{'' if len(ev) == 1 else 's'}"
    if ev[0].caveats:
        return str(ev[0].caveats[0])
    book = da.session().book
    ref = book.reference.get(book.listed(v.cell_type), ())
    read = [g for g in ref if book.where(g) not in ("off_panel", "no_signal")]
    if len(read) < _coverage_floor(len(ref)):
        return f"{f'only {len(read)}' if read else 'none'} of the {len(ref)} genes on the marker list for this name could be read on this panel"
    here = sum(v.cluster in book.marks(g) for g in read)
    if 2 * here < len(read):
        return f"only {here} of the {len(read)} listed markers that could be read are markers of this cluster"
    return "flagged by the confidence rules"


def _accept_rest(st: Any, s: Any, lines: list[view.Line]) -> None:
    """Close the plain ones together. Anything hidden, flagged, still open or never called is left out, and what went out in
    a report before: that needs a reason of its own."""
    plain = [x for x in lines if x.label and not (x.hidden or x.decided or x.verify or x.open_points or x.out_of_date)
             and da.verdict_for(x.unit).cell_type != NOT_YET_CALLED and not s.unexplained(x.unit)]
    if len(plain) < 2 or not st.toggle(f"Accept the {len(plain)} calls that are not flagged", key="sum_rest"):
        return
    st.markdown("<br>".join(f"{clean(x.unit)}: {clean(x.label)}, {_tested(x, False)}" for x in plain), unsafe_allow_html=True)
    locked = new_results(st, s, "rest")
    if st.button(f"Accept these {len(plain)}", key="sum_rest_go", type="primary", disabled=locked):
        for x in plain:
            try:
                s.decide(x.unit, "accept")
            except (CaseError, ValueError) as e:
                st.error(f"{x.unit}: {e}")
                return
        st.rerun()


def _study_check(st: Any, s: Any) -> None:
    """Do the calls fit together? One agent looks across every cluster; it changes no call."""
    checks, why = view.study_checks(s.study.id), s.models.why_not()
    running = any(j.active and j.what == "audit" for j in s.jobs)
    st.markdown('<div class="pano-sf-block">do the clusters fit together?</div>', unsafe_allow_html=True)
    if checks:
        book = s.desk("case_lead").book
        order = "".join(case_panel.look_first(i, book) for case, _ in checks for i in case.of("step")[-1].data.get("order", ()))
        st.markdown(case_panel.CSS + "".join(
            f'<div class="cp-empty">{clean(said)}'
            f'{" This study’s results have changed since." * (case.opened["evidence"] != s.book.fingerprint)}</div>'
            for case, said in checks), unsafe_allow_html=True)
        for f in view.study_flags(s.study.id):
            said, tap = st.columns([0.8, 0.2], vertical_alignment="center")
            said.markdown(case_panel._flag(f, book), unsafe_allow_html=True)
            if f["clusters"] and not view.flag_hides(f, book) and tap.button(
                    f"Test it on {f['clusters'][0]}", key=f"sum_flag_{f['case']}_{f['id']}", width="stretch", disabled=bool(why),
                    help=f"This needs a model: {why}." if why else None):
                try:
                    s.start("investigate", {"unit": f["clusters"][0], "explanation": f"From a check of all the calls: {f['text']}"})
                except (NoModel, CaseError) as e:
                    st.warning(str(e))
                    return
                st.rerun()
        if order:
            st.markdown(f'<div class="pano-sf-block">worth looking at first</div>{order}', unsafe_allow_html=True)
    if st.button("Check the whole study again" if checks else "Check the whole study", key="sum_audit", disabled=bool(why) or running):
        try:
            s.start("audit", {})
        except (NoModel, CaseError) as e:
            st.warning(str(e))
            return
        st.rerun()
    if why:
        st.caption(f"This needs a model: {why}.")


# -------------------------------------------------------------------------------- one cluster
def _cluster(st: Any, v: ClusterVerdict, drafts: dict[str, str]) -> None:
    """The evidence, what was tested, the decision, then its part of the report."""
    from panoscope.ui import enrichment_table, evidence_table
    from panoscope.workflows import enrichment

    c, shown = v.cluster, review.revealed(v.cluster) or v.cell_type == NOT_YET_CALLED
    st.button("← All clusters", key="back_overall", on_click=_go, args=(_OVERALL,))
    css, _ = fmt.confidence_chip(v.confidence)
    st.markdown(f'<div class="pano-ws-head"><span class="dot" style="background:{fmt.cluster_color(c)}"></span>'
                f'<span class="cid">{clean(c)}</span>'
                + (f'<span class="ct">{clean(v.cell_type.replace("_", " "))}</span>'
                   + (f'<span class="cf {css}">{clean(v.confidence)}</span>' if v.confidence else "")
                   + (' <span class="pano-sum-flag">&#9873; re-check</span>' if v.verify else "")
                   if shown else '<span class="ct">the supplied call is hidden</span>') + "</div>", unsafe_allow_html=True)
    if not shown:
        st.button("Show the proposal (call and band)", key=f"sum_show_{c}", on_click=_show, args=((c,),))

    built = evidence_table.unit_build(c)
    st.markdown('<div class="pano-ref-cap">Markers<span class="meta">every marker in the record</span></div>', unsafe_allow_html=True)
    if built is None:
        st.markdown('<div class="pano-lk-empty">There is no interpretation record for this cluster.</div>', unsafe_allow_html=True)
    else:
        rows = evidence_table.rows_for(c, built)
        st.markdown(evidence_table.waiting_html(rows, c) + surface.table_html(evidence_table.spec_for(built), rows), unsafe_allow_html=True)
    if da.enrichment_available():
        st.markdown('<div class="pano-ref-cap">Gene sets<span class="meta">among the genes this panel measured · every set tested'
                    "</span></div>" + (
                        f'<div class="pano-lk-empty">{clean(closed)}</div>' if (closed := enrichment_table.locked(c)) else
                        surface.table_html(enrichment.WORKFLOW.uispec(), enrichment_table.rows_for(da.enrichment_for(c)))),
                    unsafe_allow_html=True)
    case_panel.render(c, "marker-analysis")
    review.render_decision(c)
    if c in drafts and shown:
        st.markdown('<div class="pano-ref-cap">In the report</div>', unsafe_allow_html=True)
        _editor(st, c, drafts[c])


def _caveats(st: Any, drafts: dict[str, str]) -> None:
    if not drafts:
        st.markdown('<div class="pano-lk-empty">The caveats are a part of the report, and no report can be made for this study.</div>',
                    unsafe_allow_html=True)
    elif n := len(da.hidden()):                           # they name the flagged calls
        st.markdown(f'<div class="pano-lk-empty">The caveats name the calls they are about, and {_hidden(n)} still '
                    "hidden. They open once you have looked at each.</div>", unsafe_allow_html=True)
    else:
        _editor(st, _CAVEATS, drafts[_CAVEATS])


def _panel(st: Any) -> None:
    """What this panel could never have settled (docs/analysis-skills.md §11), or another one before anybody runs it."""
    from panoscope import panel_audit

    file = st.file_uploader("Check another gene list, before an experiment", type=["csv", "tsv", "txt"], key="sum_panel_file",
                            max_upload_size=5, help="One gene a line, a table with a column called gene, or the panel file from 10x. It is not kept.")
    which = "This panel" if file is None else "This file"
    try:
        genes = None if file is None else panel_audit.read_genes(file.getvalue().decode("utf-8-sig"))
        text = panel_audit.render(panel_audit.for_study(cfg.current_study(), panel=genes))
    except UnicodeDecodeError:
        st.info("This file cannot be read: it is not plain text. Save the list as CSV or text, then try again.")
        return
    except (ValueError, LookupError, OSError, csv.Error) as e:
        st.info(f"{which} cannot be checked: {e}.")
        return
    if file is not None:
        st.warning("**This is about the list you uploaded, not about this study’s panel.** It is checked for the same tissue and the "
                   "same cell types. Nothing of it is kept. Remove the file to see this study’s own panel again.")
    st.markdown("\n".join(f"###{x}" if x.startswith("#") else x for x in text.splitlines()))
