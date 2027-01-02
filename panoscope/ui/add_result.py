"""Bring in a result that another team made: look at it, have a person check and sign it, then add it to the study.

The same steps as ``panoscope results draft | check | sign | import``. All the rules live in ``panoscope.results``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from panoscope import results
from panoscope.agent import config as cfg
from panoscope.analyses import ANALYSES
from panoscope.analyses.spec import read, strongest_first
from panoscope.convert import load
from panoscope.data.study import Study
from panoscope.platforms.base import digest
from panoscope.ui import data_access as da, raw_folder, state
from panoscope.ui.conversation import new_results

TOP = 15          # rows shown to the person who checks


def render() -> None:
    import streamlit as st

    for line in st.session_state.pop("ar_added", ()):        # what the last one changed, and what to do next
        st.info(line)
    with st.expander("Add a result that was made elsewhere"):
        steps(st, cfg.current_study(), _add)


def steps(st: Any, study: Study, add: Callable[[Any, results.Package], None]) -> None:
    """Name the table or the package, read it, sign it, and then ``add`` it."""
    st.caption("Panoscope never runs a method. Somebody else runs it, a person checks and signs the result, and only then is it read here.")
    typed = st.text_input("The result: a table (.csv), or the folder of a whole package", key="ar_folder",
                          placeholder="/path/to/jazzPanda_top_marker.csv").strip()
    if not typed:
        return
    given = Path(typed).expanduser()
    try:
        folder = _drafted(st, study, given) if given.is_file() else given
        if folder is None:
            return
        problems = results.check(folder)
        for p in problems:
            (st.error if p.severity == "blocks" else st.warning)(raw_folder.coded(study, p.text))
        if any(p.severity == "blocks" for p in problems):
            return
        _show(st, results.peek(folder))
        if (folder / results.SIGNOFF).is_file():
            add(st, results.load(folder))
        else:
            _sign(st, folder)
    except (results.PackageRefused, load.ConversionRefused) as e:
        st.error(raw_folder.coded(study, str(e)))


def _drafted(st: Any, study: Study, table: Path) -> Path | None:
    """A table alone says nothing of how it was made, so that is asked once. What is left empty is shown as not recorded, for good."""
    spec, kept = results.method_of(table), st.session_state.get("ar_drafted")
    if kept and kept[0] == (study.id, str(table), digest(table)) and Path(kept[1]).is_dir():
        return Path(kept[1])
    st.markdown(f"This is a **{spec.package}** table. Say what you know of how it was made. What you leave empty is shown as "
                "“not recorded” to everybody who reads the result.")
    with st.form("ar_draft", enter_to_submit=False):
        conditions, replicate = _compared(st, study, table) if results.compares(spec) else (None, "")
        version = st.text_input(f"Version of {spec.package}", key="ar_version")
        settings = {s: st.text_input(s[:1].upper() + s[1:], key=f"ar_set_{i}") for i, s in enumerate(spec.settings_to_record)
                    if s != results.PER_CONDITION}
        seed = st.text_input("Random seed, or why there is none", key="ar_seed")
        script = st.text_input("The script that made it (optional)", key="ar_script", placeholder="/path/to/script.R").strip()
        if not st.form_submit_button("Continue", type="primary", key="ar_prepare"):
            return None
    folder = results.draft(study, table, version=version, seed=seed, settings=settings, script=Path(script).expanduser() if script else None,
                           conditions=conditions, replicate=replicate)
    st.session_state["ar_drafted"] = ((study.id, str(table), digest(table)), str(folder))
    st.rerun()


def _compared(st: Any, study: Study, table: Path) -> tuple[dict[str, list[str]], str]:
    """Which samples were in each condition, and what counted as one observation: no result table says either."""
    said = results.contrast_of(table)
    names = results.samples_of(study)
    out = {}
    for i, (what, name) in enumerate(zip(("The condition that was tested", "Compared with"), said)):
        left, right = st.columns([1, 2])
        called = left.text_input(what, name, key=f"ar_cond_{i}", placeholder=("treated", "control")[i]).strip()
        out[called] = right.multiselect("Its samples", names, key=f"ar_cond_{i}_samples")
    one = st.radio("What counted as one observation?", ["Each donor (pseudobulk)", "Each cell", "I do not know"], index=None, key="ar_replicate",
                   help="Cells of one donor are not independent. With each cell as an observation, far too many genes look changed.")
    return out, {"Each donor (pseudobulk)": "donor", "Each cell": "cell"}.get(one or "", "")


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
