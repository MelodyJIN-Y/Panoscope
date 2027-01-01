"""Bring in a result that another team made: look at it, have a person check and sign it, then add it to the study.

The same steps as ``panoscope results check | sign | import``. All the rules live in ``panoscope.results``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from panoscope import results
from panoscope.agent import config as cfg
from panoscope.analyses import ANALYSES
from panoscope.analyses.spec import read, strongest_first
from panoscope.convert import load
from panoscope.ui import data_access as da, raw_folder, state
from panoscope.ui.conversation import new_results

TOP = 15          # rows shown to the person who checks


def render() -> None:
    import streamlit as st

    for line in st.session_state.pop("ar_added", ()):        # what the last one changed, and what to do next
        st.info(line)
    with st.expander("Add a result that was made elsewhere"):
        st.caption("Panoscope never runs a method. A team runs it, a person checks and signs the result, and only then is it read here.")
        typed = st.text_input("Folder with the result", key="ar_folder").strip()
        if not typed:
            return
        folder = Path(typed).expanduser()
        problems = results.check(folder)
        for p in problems:
            (st.error if p.severity == "blocks" else st.warning)(p.text)
        if any(p.severity == "blocks" for p in problems):
            return
        try:
            _show(st, results.peek(folder))
            if (folder / results.SIGNOFF).is_file():
                _add(st, results.load(folder))
            else:
                _sign(st, folder)
        except (results.PackageRefused, load.ConversionRefused) as e:
            st.error(raw_folder.coded(cfg.current_study(), str(e)))


def _show(st: Any, p: results.Package) -> None:
    """What the person is asked about: the design, the settings, what the team says, and the strongest rows."""
    from panoscope.ui.results_page import design

    st.markdown(f"**{ANALYSES[p.spec.analysis].question}**")
    st.text(design(p))
    told = {**p.info["settings"], "their checks": p.info["team_checks"], "against published results": p.info["published_comparison"],
            "genes left out": "; ".join(f"{d['gene']} ({d['reason']})" for d in p.info["genes_dropped"]) or "none"}
    st.dataframe([{"about the run": k, "said by the team": "; ".join(map(str, v)) if isinstance(v, list) else str(v)}
                  for k, v in told.items()], hide_index=True, width="stretch")
    rows = sorted(read(p.spec, p.results), key=lambda r: strongest_first(p.spec, r))
    st.caption(f"The strongest {min(TOP, len(rows))} of {len(rows)} rows.")
    st.dataframe([{"about": r.subject.display() + (f" in {r.unit}" if r.unit else ""), p.spec.statistic: r.statistic,
                   "adjusted p": r.adjusted_p} for r in rows[:TOP]], hide_index=True, width="stretch")


def _sign(st: Any, folder: Path) -> None:
    """The checklist. A "no" needs a note, and every reader of the result will see it."""
    with st.form("ar_sign"):
        answers, notes = {}, {}
        for k, question in results.CHECKLIST.items():
            answers[k] = {"Yes": True, "No": False}.get(st.radio(question, ["Yes", "No"], index=None, horizontal=True, key=f"ar_{k}"))
            notes[k] = st.text_input("If no: what did you find?", key=f"ar_{k}_note")
        by = st.text_input("Your name", cfg.actor(), key="ar_by")
        role = st.text_input("Your role", key="ar_role")
        if st.form_submit_button("Sign this result", type="primary"):
            results.sign(folder, by=by, role=role, at=date.today().isoformat(), answers=answers,
                         notes={k: v for k, v in notes.items() if v.strip()})
            st.rerun()


def _add(st: Any, p: results.Package) -> None:
    s = da.session()
    st.success(f"{p.signoff['name']} checked and signed this on {p.signoff['date']}.")
    locked = new_results(st, s, "add")                       # what they add says nothing of a build that ended before
    if st.button("Add it to this study", key="ar_add", type="primary", disabled=s.busy or locked):
        st.session_state["ar_added"] = [raw_folder.coded(s.study, line) for line in load.add(s.study, packages=[p.folder])]
        st.cache_data.clear()
        st.session_state.pop(state.K_LOOKED_AT, None)        # they know that the results have changed
        st.rerun()
    if s.busy:
        st.caption("Something is still being worked on. Wait for it, or stop it, before you add a result.")
