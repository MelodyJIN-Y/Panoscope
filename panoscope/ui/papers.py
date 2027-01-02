"""A study's collected papers, in one place: read in the person's own LLM from a brief, or here with their own key, and
added to later. The start page shows this once, right after a build; the Summary keeps it."""

from __future__ import annotations

import re
import threading
from datetime import date
from pathlib import Path

import streamlit as st

from panoscope.agent import loop as agent_loop
from panoscope.data import study as study_mod
from panoscope.data.study import Study

K_GENES = "papers_genes"        # the genes somebody typed, or was offered on another page
# Background builds, by study id: they outlive the page that started them.
_JOBS: dict[str, dict] = {}
#: ``corpus.build.DEPTHS``, as a person chooses between them, with how many genes each one reads.
_DEPTHS = {"both": "Both: {full:,} genes in full, and the other {rest:,} of the panel from titles and abstracts",
           "full": "Only the {full:,} genes in full",
           "light": "Only the other {rest:,} of the panel, from titles and abstracts"}


def render(store: Study) -> bool:
    """Where the papers of ``store`` stand, and both ways to collect them. True while a build runs."""
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.store import CorpusUnavailable

    st.markdown(f"**Papers** · {corpus_build.header(store)}")
    _exchange(store)
    st.caption("Or let Panoscope collect them, with your own Anthropic API key:")
    job = _JOBS.get(store.id)
    running = job is not None and not job["done"]
    if job is not None:
        st.fragment(_progress, run_every=2 if running else None)(store.id, running)
    if not running:                            # not started, or ended: offer it (again)
        if refused := refusal(store):
            st.caption(f"Papers cannot be collected here yet: {refused.removeprefix('corpus build refused: ')}.")
        else:
            try:
                _offer(store)
            except (CorpusUnavailable, ValueError) as exc:     # the papers, or the record of what they cost, cannot be read
                st.error(f"Papers cannot be collected here now: {exc}")
        _kept(store)
    return running


def start(store: Study, limit_usd: float, depth: str = "both", genes: tuple[str, ...] = ()) -> None:
    """Build (resuming) the study's papers on a thread, or add those on ``genes``; progress lands in ``_JOBS``."""
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.read import Receipt

    job = _JOBS[store.id] = {"at": (0, 1, "starting"), "done": False, "error": "", "receipt": ""}

    def work() -> None:
        receipt = Receipt()
        try:
            corpus_build.build(store, today=date.today(), receipt=receipt, resume=not genes, genes=genes,
                               depth=depth, limit_usd=limit_usd,
                               progress=lambda i, n, line: job.update(at=(i, n, line)))
            corpus_build.refresh_notes(store)
        except Exception as exc:  # noqa: BLE001 - shown on the page, never a dead thread
            job["error"] = str(exc)
        finally:
            job.update(receipt=receipt.text, done=True)

    threading.Thread(target=work, daemon=True).start()


def refusal(store: Study) -> str:
    """Why papers cannot be read here for this study now, or "" (the build's own checks)."""
    from panoscope.corpus.store import CorpusUnavailable
    from panoscope.corpus.window import context_for

    if not agent_loop.has_model_key():
        return "no model key (set ANTHROPIC_API_KEY to your own API key)"
    try:
        context_for(store)
    except CorpusUnavailable as exc:
        return str(exc)
    return ""


def _draw_again() -> None:
    """The whole page once more, with the notes on this study's genes as they were just written."""
    study_mod.clear_cache()
    st.cache_data.clear()
    st.rerun()


def _progress(sid: str, running: bool) -> None:
    """How far the build is, or how it ended. ``running``: as it was when the page was drawn."""
    job = _JOBS[sid]
    if running and job["done"]:
        _draw_again()                          # the build can be offered again
    i, n, line = job["at"]
    line, error, receipt = (t.replace("$", "\\$")           # two dollar signs would make a formula
                            for t in (line, job["error"], job["receipt"]))
    if running:
        st.progress(i / max(n, 1), text=f"[{i}/{n}] {line}")
        return
    if error:
        st.error(error)
    elif "; stopped" in line:                  # the build does not raise for this
        st.warning(f"Stopped before the end. {line}. What was read is kept.")
    elif "failed" in line:
        st.warning(f"Build finished, with gaps. {line}.")
    else:
        st.success(f"Build finished. {line}")
    st.caption(receipt)


def _exchange(store: Study) -> None:
    """The primary path: export a brief for the biologist's own LLM, then import its file."""
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.brief import write
    from panoscope.corpus.exchange import import_file
    from panoscope.corpus.store import CorpusUnavailable

    st.caption("Collect them in the AI client you already use: write the brief, run it in a client that can search "
               "the literature, then import the file it writes. Panoscope fetches every paper again and checks every "
               "quote itself.")
    if st.button("Write the brief", key="papers_brief", type="primary"):
        try:
            with st.spinner("Looking up the vocabulary (HGNC, MeSH)"):
                st.session_state["papers_brief_dir"] = str(write(store))
        except CorpusUnavailable as exc:
            st.error(str(exc))
    if out := st.session_state.get("papers_brief_dir"):
        st.success(f"Brief written to {out}. Paste BRIEF.md into your AI client.")
    path = st.text_input("The file your AI client wrote", key="papers_file", placeholder="/path/to/corpus.jsonl")
    try:
        there = corpus_build.read_here(store)
    except (CorpusUnavailable, ValueError):
        there = ""                             # nothing that can be lost: the import puts a damaged file aside
    sure = not there or st.checkbox(f"Take the place of the {there}. A copy is kept, and you can go back to it.".replace("$", "\\$"),
                                    key="papers_replace")
    if st.button("Import the file", key="papers_import", disabled=not (path.strip() and sure)):
        try:
            _, receipt = import_file(store, Path(path.strip()).expanduser(), today=date.today(), replace_held=bool(there))
            corpus_build.refresh_notes(store)
            st.session_state["papers_receipt"] = receipt
        except (CorpusUnavailable, OSError) as exc:     # refused, or no such file
            st.error(str(exc))
        else:
            _draw_again()
    if receipt := st.session_state.get("papers_receipt"):
        st.code("\n".join(receipt), language=None)


def _kept(store: Study) -> None:
    """The versions of this study's papers that are kept, each with a way back to it."""
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.store import CorpusUnavailable, corpus_path, held, read_version, versions

    try:
        now = held(store).version
    except CorpusUnavailable:
        now = None
    old = [p for p in versions(corpus_path(store.id)) if now is None or p.stem != now.content_hash]
    if not old:
        return
    with st.expander(f"Earlier versions of these papers ({len(old)})"):
        for p in old:
            try:
                v = read_version(p)
            except CorpusUnavailable:
                continue                       # a damaged copy is no use
            said, tap = st.columns([0.75, 0.25], vertical_alignment="center")
            said.caption(f"{v.content_hash}, collected {v.built_at}, {v.generator}".replace("$", "\\$"))
            if tap.button("Use this one again", key=f"papers_again_{p.stem}", width="stretch"):
                try:
                    corpus_build.use_again(store, p.stem, date.today())
                    corpus_build.refresh_notes(store)
                except CorpusUnavailable as exc:
                    st.error(str(exc))
                    return
                _draw_again()


def _offer(store: Study) -> None:
    """What a build may cost and how deep it reads, asked before anything is spent."""
    from panoscope.agents.models import Ledger
    from panoscope.corpus import build as corpus_build
    from panoscope.corpus.store import corpus_path
    from panoscope.corpus.window import context_for

    held = corpus_path(store.id)
    ledger = Ledger(held.parent / "spend.jsonl")
    full = set(corpus_build.read_in_full(store, tuple(e.label for e in context_for(store).cell_types)))
    n = {"full": len(full), "rest": len(set(corpus_build.panel(store)) - full)}
    depth = st.selectbox("How deep to read", corpus_build.DEPTHS, key="papers_depth",
                         format_func=lambda d: _DEPTHS.get(d, d).format(**n))
    st.caption(f"In full: the top genes of each cluster, and the known markers of the candidate cell types, as far as the "
               f"panel holds them: the {corpus_build.FULL_PAPERS} best papers of each. A gene that was read is not read again.")
    limit = st.number_input("Spending limit in US dollars, for all builds of this study's literature",
                            min_value=0.0, value=ledger.limit, step=1.0, key="papers_limit")
    to_read = corpus_build.left(store, depth)
    st.caption((f"US${ledger.spent:.2f} has been spent so far. {corpus_build.expected(*to_read)} "
                f"The build stops before a request that could pass the limit, and after {corpus_build.MINUTES} minutes. It can be "
                "continued later.").replace("$", "\\$"))
    if st.button("Collect the papers", key="papers_build", disabled=not sum(to_read)):
        start(store, limit, depth)
        st.rerun()
    if held.is_file():
        typed = st.text_input("Look for papers on other genes", key=K_GENES, placeholder="ACTA2, KRT14",
                              help="Each gene is read from all the papers found, within the same spending limit.")
        if st.button("Look for papers on these genes", key="papers_more", disabled=not typed.strip()):
            start(store, limit, genes=tuple(dict.fromkeys(filter(None, re.split(r"[,;\s]+", typed)))))
            st.rerun()
