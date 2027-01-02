"""A folder straight from an instrument, made into a study on screen (docs/agent-specs.md §10).

Code, or else the Data Converter, says how the files fit; code checks it; a person confirms each part here. Nothing is
written before that. Donors go by codes: one named in the files is shown as a code, and no name can be typed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from panoscope import methods, results
from panoscope.agent import config as cfg
from panoscope.agents.models import Models
from panoscope.analyses.spec import codes
from panoscope.convert import load
from panoscope.convert.convert import donor_codes
from panoscope.convert.inspect import StandIns
from panoscope.data import layout
from panoscope.data.study import Study
from panoscope.platforms.base import CLUSTERING_MODES
from panoscope.ui import add_result
from panoscope.ui.conversation import clean

_KEY = "raw_folder"                      # the folder on screen: how its files fit, then the study made from it
_SENT = ("Files laid out as Xenium’s are, as an .h5ad or a SpatialData store usually is, or as in a study loaded before, need no model: nothing "
         "leaves this machine. For any other layout a model is asked how the files fit. It gets the platform you type, the names and sizes of the files, the "
         "names and types of the columns, and short summaries: counts, rounded ranges, the pattern of an ID, and the labels in "
         "columns about cells or genes, such as cell types. It never gets a cell or its position. The names of samples, patients "
         "and donors, and of whoever annotated or reviewed the cells, are replaced by codes first.")
_CAME = {load.SAVED: "The files are laid out as in a study that was loaded before. No model was used.",
         load.STANDARD: "The files have a layout that Panoscope knows. No model was used.",
         load.CONVERTER: "A model proposed how the files fit, and code tried it. It can be wrong, so check each part."}
_CHECK = {"failed": "Failed", "not checked": "Could not be checked", "passed": "Passed"}       # in the order to read them
Say = Callable[[str], str]               # puts a code in place of every donor that the files name


def is_raw(folder: Path) -> bool:
    """True when ``folder`` holds no panel, and no table that a registered method reads."""
    return not (folder / "panel.parquet").is_file() and not any(
        any(methods.recognise_inputs(d).values()) for d in (folder, *folder.glob("samples/*")) if d.is_dir())


def render(folder: Path | None) -> Study | None:
    """The study made from ``folder``, once a person has confirmed how its files fit; ``None`` until then.
    Without a folder, a study that was loaded before can be gone on with: its results may come weeks later."""
    name = str(folder.resolve()) if folder else ""
    kept = st.session_state.get(_KEY)
    if kept is None or kept["folder"] != name:
        kept = st.session_state[_KEY] = {"folder": name}
    if "study" in kept:
        return _made(kept)
    if folder:
        st.markdown("This folder holds no panel and no result that Panoscope knows, so it is read as raw data.")
    if "proposal" in kept:
        _confirm(kept)
        return None
    if folder:
        _look(kept)
    root = layout.user_data_root()
    before = [i for i in layout.available_studies(root) if (Study(i, root).inputs / "conversion.json").is_file()]
    if before and (chosen := st.selectbox("Or go on with a study loaded before", before, None, key="raw_open")):
        kept.update(study=chosen, notes=())
        st.rerun()
    return None


def coded(study: Study, text: str) -> str:
    """``text`` with a code in place of each sample, when ``study`` was made from raw data. Its donors have only codes."""
    if not (study.inputs / "conversion.json").is_file():
        return text
    samples = pd.read_csv(study.inputs / "samples.csv", dtype=str, keep_default_na=False)["sample"]
    return StandIns({}, codes(samples, "S"), {}).hide(text)


def _made(kept: dict[str, Any]) -> Study:
    study = Study(id=kept["study"], data_root=layout.user_data_root())
    st.markdown(f"Loaded as **{clean(study.id)}**.")
    _list(kept["notes"])
    with st.expander("Add a result table, such as jazzPanda’s markers", expanded=not (study.inputs / "packages").is_dir()):
        add_result.steps(st, study, lambda _st, p: _add_signed(kept, study, p))
    _add(kept, study)
    if st.button("Load the folder again, with other answers" if kept["folder"] else "Choose another study", key="raw_redo"):
        del kept["study"]
        st.session_state.pop("raw_open", None)       # newer Streamlit remembers it, and would open the same study again
        st.rerun()
    return study


def _add_signed(kept: dict[str, Any], study: Study, p: results.Package) -> None:
    st.success(f"{clean(p.signoff['name'])} checked and signed this on {p.signoff['date']}.")
    if st.button("Add it to this study", key="ar_add", type="primary"):
        kept["notes"] = [coded(study, n) for n in load.add(study, packages=[p.folder])]
        st.session_state.pop("ar_folder", None)
        st.rerun()


def _add(kept: dict[str, Any], study: Study) -> None:
    """The results, and the clusters when no cell has one, often come weeks after the data."""
    has = pd.read_parquet(study.viz / "cells.parquet", columns=["cluster"])["cluster"].notna().any()
    with (st.expander("Add signed results to this study" if has else "Add signed results or clusters to this study", expanded=not study.units),
          st.form("raw_more", enter_to_submit=False)):
        given = _elsewhere("raw_more", clusters=not has)
        sure = st.form_submit_button("Add to this study", key="raw_add", type="primary")
    if sure:
        try:
            kept["notes"] = [coded(study, n) for n in load.add(study, **given)]
        except (ValueError, OSError) as exc:                 # a package or the table was refused
            st.error(f"Nothing was added: {coded(study, str(exc))}")
            return
        st.rerun()


def _look(kept: dict[str, Any]) -> None:
    """One press, one look at the files. What it finds is kept, because it may have been paid for."""
    platform = st.text_input("Platform", key="raw_platform", placeholder="such as Xenium, CosMx, MERFISH or MERSCOPE").strip()
    st.caption(_SENT)
    models = Models()
    if why := models.why_not():
        st.caption(f"No model can be used here ({why}), so only Xenium folders, a single .h5ad with the cells’ places in obsm[“spatial”], SpatialData stores and layouts loaded before can be read.")
    if st.button("Work out how the files fit", key="raw_propose", type="primary"):
        if not platform:
            st.error("Type the platform first.")
            return
        try:
            with st.spinner("Looking at the files. This can take a few minutes…"):
                # Straight into the dict: a click made meanwhile ends this run at its next Streamlit call.
                kept["proposal"] = load.propose(kept["folder"], models=models, platform=platform).model_dump_json()
        except (ValueError, OSError) as exc:
            st.error(f"The files could not be read: {exc}")
            return
        st.rerun()


def _confirm(kept: dict[str, Any]) -> None:
    """What was found, one input for each question, and then the load."""
    p = load.Proposal.model_validate_json(kept["proposal"])
    asked = {q.key: q for q in p.questions}
    say = StandIns({}, donor_codes(asked["donors"].found or {}) if asked else {}, {}).hide
    _found(p, say)
    if asked:
        with st.form("raw_answers", enter_to_submit=False):      # to press Enter in a box is not to confirm
            replies = {k: _ask(q, asked["genes"].names, say) for k, q in asked.items()}
            given = _given(p, several=len(asked["donors"].names) > 1)
            st.caption(f"Nothing is written before you press the button. The study records that {clean(cfg.actor())} confirmed it.")
            sure = st.form_submit_button("I have checked this. Load the study", key="raw_load", type="primary")
        if sure:
            _load(kept, p, replies, given, say)
    if st.button("Look at the files again", key="raw_again"):
        del kept["proposal"]
        st.rerun()


def _load(kept: dict[str, Any], p: load.Proposal, replies: dict[str, Any], given: dict[str, Any], say: Say) -> None:
    """Convert what was confirmed. Every check runs again, and a refusal leaves nothing behind."""
    numbers = {int(d[1:]) for d in replies["donors"].values() if d}
    try:
        if max(numbers, default=0) > len(numbers):       # the results number the donors again, without gaps
            raise ValueError("number the donors from D1 up and leave no number out, or the results would call them by others.")
        with st.spinner("Converting the files and running every check again. This can take a few minutes…"):
            made = load.load(p, load.answered(p, replies), by=cfg.actor(), at=date.today().isoformat(), **given)
            kept.update(study=made.study.id, notes=[say(n) for n in made.notes])
    except (ValueError, OSError) as exc:                 # a file, an answer or a package was refused
        st.error(f"Nothing was loaded: {say(str(exc))}")
        return
    st.rerun()


def _found(p: load.Proposal, say: Say) -> None:
    """How the files fit, every check on it, and what else a person should know."""
    if p.came_from:
        st.markdown(_CAME[p.came_from])
    if p.problems:
        st.warning("These files do not fit yet. " + ("They can be loaded only if an answer below puts that right." if p.questions
                                                     else "Nothing can be loaded from them as they are."))
    order = list(_CHECK)
    _list([f"{_CHECK[c.status]} · {c.name}: {c.detail}" for c in sorted(p.checks, key=lambda c: order.index(c.status))]
          or p.problems, say)
    if p.run.get("usd"):
        st.caption(f"The AI’s work on this cost US\\${p.run['usd']:.2f}.")
    if p.notes:
        st.markdown("Worth knowing before you confirm:")
        _list(p.notes, say)


def _ask(q: load.Question, genes: tuple[str, ...], say: Say) -> Any:
    """One input for one question. What was found is filled in, and an answer left as it is confirms it."""
    key, reply = f"raw_{q.key}", None
    if q.key == "genes":
        n = st.number_input(q.ask, 0, None, q.found, 1, key=key)
        reply = None if n == q.found else str(n)
    elif q.key == "controls":
        reply = ",".join(st.multiselect(q.ask, genes, key=key, select_all=False,
                                        placeholder="Pick any gene that is really a control"))
    elif q.key == "units":
        reply = st.radio(q.ask, ("micrometre", "pixel"), int(q.found == "pixel"), "{}s".format, key=key, horizontal=True)
    elif q.key == "um_per_pixel":
        reply = st.number_input(q.ask, 0.0, None, q.found, 0.01, "%.6g", key=key)
    elif q.key == "xy":
        way = st.radio(q.ask, (q.found, q.found[::-1]), 0, lambda w: f"x is {w[0]}, y is {w[1]}", key=key)
        reply = None if way == q.found else ", ".join(way)
    else:
        reply = _donors(q, say)
    if q.key in ("genes", "controls") and q.names:
        _names(q.names)
    st.caption(clean(say(f"From {', '.join(filter(None, (q.file, q.column)))}. {q.why}")))
    return reply


def _donors(q: load.Question, say: Say) -> dict[str, str]:
    """Which samples share a donor. A person picks codes, so a donor's name is never typed."""
    if q.found:                                  # what the files say has to stay as it is, so there is nothing to pick
        st.markdown(q.ask)
        code, shared = donor_codes(q.found), {}
        for sample, donor in q.found.items():
            shared.setdefault(code[donor], []).append(sample)
        _list([f"{d}: {', '.join(shared[d])}" for d in code.values()], say)
        return {}
    if len(q.names) < 2:
        name = q.names[0] if q.names else st.text_input(q.ask, key="raw_sample", placeholder="a code, not a person’s name")
        st.markdown("There is one sample, so there is one donor. The study calls it D1.")
        return {name: "D1"}
    st.markdown(f"{q.ask} Give samples of one donor the same code.")
    donors = list(donor_codes({s: s for s in q.names}).values())
    return {s: st.selectbox(s, donors, None, key=f"raw_donor_{i}", placeholder="Choose a donor") or ""
            for i, s in enumerate(q.names)}


def _given(p: load.Proposal, several: bool) -> dict[str, Any]:
    """What no file says: the experiment, and what was made from these data elsewhere. As ``load.load`` takes it."""
    platform = st.text_input("Platform", p.platform, key="raw_assay").strip()
    tissue = st.text_input("Which tissue is it?", key="raw_tissue", placeholder="such as human lung")
    mode = st.selectbox("How were the samples clustered?", list(CLUSTERING_MODES), None, lambda m: CLUSTERING_MODES[m].capitalize(),
                        key="raw_clustered", placeholder="Choose") if several else None
    made = _elsewhere("raw")
    st.caption(f"{clean(p.mapping.clusters.file)} already says which cluster each cell is in. A table of clusters given here is used in its place."
               if p.mapping.clusters else
               "Without clusters or results there is nothing to interpret. The study then holds the data only, until you add them.")
    name = st.text_input("A name for the study (optional). A result package is made for one study, so use the name it gives",
                         key="raw_study").strip()
    return {"stated": {"assay": platform or p.platform, "tissue": tissue, "clustering_mode": mode or ""}, "study_id": name, **made}


def _elsewhere(key: str, clusters: bool = True) -> dict[str, Any]:
    """What other people made from the data. As ``load.load`` and ``load.add`` take it."""
    table = st.text_input("A table of clusters (optional), with the columns cell_id and cluster", key=f"{key}_clusters",
                          placeholder="/path/to/clusters.csv").strip() if clusters else ""
    packages = st.text_area("Signed result packages (optional), one folder on each line", key=f"{key}_packages")
    return {"clusters": Path(table).expanduser() if table else None,
            "packages": [Path(x.strip()).expanduser() for x in packages.splitlines() if x.strip()]}


def _names(names: tuple[str, ...]) -> None:
    """Every name, to be read before it is confirmed: a few in the open, more behind a click."""
    if len(names) > 12:
        with st.expander(f"See all {len(names):,}"):
            st.caption(clean(", ".join(names)))
    else:
        st.caption(clean(", ".join(names)))


def _list(lines: Iterable[str], say: Say = str) -> None:
    if items := "".join(f"<li>{clean(say(x))}</li>" for x in lines):
        st.markdown(f"<ul>{items}</ul>", unsafe_allow_html=True)
