"""Directing: the Case Lead starts work, or changes what is on screen. Work runs in the background."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from panoscope.agents.desk import Desk
from panoscope.agents.evidence import UnknownEvidence
from panoscope.agents.tools import Refused, say, tool
from panoscope.agents.words import AGREES, ASKS_CALL, kinds_in, units_in
from panoscope.analyses import ANALYSES
from panoscope.cases.bench import now
from panoscope.cases.store import STUDY

#: Figure -> (what the view needs from the study, what it shows).
FIGURES = {
    "tissue_map": ("cell_map", "where the cluster's cells sit in the tissue"),
    "gene_map": ("expr", "where one gene's signal sits in the tissue"),
    "umap": ("umap", "the cells by similarity of expression, not by position"),
    "marker_table": ("", "the cluster's markers, with what was never measured"),
    "gene_set_table": ("", "the gene sets tested in the cluster, with those that could not be"),
}


def _unit(desk: Desk, cluster: str) -> str:
    u = cluster.strip() or desk.subject
    if not u:
        raise Refused("say which cluster")
    return desk.book.known(u)


def _about(desk: Desk, cluster: str) -> str:
    """What the work is about: the cluster they named, else the page, which may be the whole study."""
    return STUDY if not cluster.strip() and desk.page == STUDY else _unit(desk, cluster)


def _start(desk: Desk, what: str, **brief) -> str:
    if desk.start is None:
        raise Refused("background work is not available here")
    return desk.start(what, brief | {"analysis": desk.analysis, "by": desk.role})


@tool
def start_investigation(
        desk: Desk,
        cluster: Annotated[str, say("the cluster to investigate; empty for what is on screen")] = "",
        explanation: Annotated[str, say("an explanation the biologist raised, in a few words, or empty")] = "",
) -> str:
    """Start an investigation: several explanations, each tested. It runs in the background.

    It is about one cluster, or the whole study when that is what is on screen. Use it for a new explanation or several open points. The conversation carries on while it runs."""
    return _start(desk, "investigate", unit=_about(desk, cluster), explanation=explanation.strip())


@tool
def ask_literature(
        desk: Desk,
        question: Annotated[str, say("one neutral question about cell types, genes or tissue. Do not say which "
                                     "answer you hope for, or how sure anyone is")],
        cluster: Annotated[str, say("the cluster it concerns; empty for what is on screen")] = "",
) -> str:
    """Ask the Literature Reviewer one question. It answers from the study's checked papers, in the background."""
    if not question.strip():
        raise Refused("ask a question")
    if units_in(question, desk.book) or re.search(r"\d\.\d", question):
        raise Refused("leave out this study's clusters and numbers. No paper knows them, and the reviewer must not "
                      "see which answer they favour. Name the cell types, genes or tissue instead")
    return _start(desk, "literature", unit=_about(desk, cluster), question=question.strip())


@tool
def ask_challenger(
        desk: Desk,
        cluster: Annotated[str, say("the cluster whose call to challenge; empty for what is on screen")] = "",
) -> str:
    """Ask the Challenger for the strongest honest case against a call. It is told the call and the evidence only."""
    u = _about(desk, cluster)
    if ANALYSES[desk.analysis].has_label and not desk.book.supplied(u):
        raise Refused(f"{u} has no call yet, so there is nothing to challenge")
    return _start(desk, "challenge", unit=u)


@tool
def show_figure(
        desk: Desk,
        figure: Annotated[Literal["tissue_map", "gene_map", "umap", "marker_table", "gene_set_table"], say("which view")],
        cluster: Annotated[str, say("the cluster to show; empty for the one on screen")] = "",
        gene: Annotated[str, say("for gene_map, the gene")] = "",
) -> str:
    """Change what is on screen. It never changes a value."""
    u = _unit(desk, cluster)
    need, shows = FIGURES[figure]
    if need and not (desk.study.manifest.get("views_available") or {}).get(need):
        raise Refused(f"this study has no data for {figure}")
    seen: dict[str, str] = {"figure": figure, "unit": u}
    said = f"Now showing {shows}: {u}."
    if figure == "gene_map":
        f = desk.book.gene(gene, u)
        if desk.book.where(f.names[0]) == "off_panel":
            raise Refused(f"{f.text} There is nothing to draw.")
        seen["gene"] = f.names[0]
        said = f"Now showing {shows}: {f.names[0]}. [{f.id}] {f.text}"
    desk.emit({"show": seen, "text": said})
    size = len(desk.book.panel)
    return f"{said} This is a targeted panel of {size} genes, so nothing outside it can appear."


@tool
def reveal_label(
        desk: Desk,
        asked: Annotated[str, say("the biologist's words that ask for the call, or give their own, copied from what they just said")],
        cluster: Annotated[str, say("the cluster; empty for the one on screen")] = "",
) -> str:
    """Show the supplied label and its confidence for a cluster that is still hidden. Only when the biologist asks
    for it, or has given their own call. That they asked is recorded, because seeing a label first can sway a judgement."""
    u = _unit(desk, cluster)
    words = " ".join(asked.lower().split())
    if not words or words not in " ".join(desk.said.lower().split()):
        raise Refused("copy the words they used, from what they just said. If they did not ask, offer to show it")
    if not (ASKS_CALL.search(asked) or kinds_in(asked, desk.book) or desk.offered and AGREES.match(asked)):
        raise Refused("those words do not ask for the call or give one. Offer to show it instead")
    if u in desk.book.hidden:
        desk.about(u).reveal(now(), f"asked in conversation: {asked.strip()}")
        desk.book.hidden.discard(u)
        desk.emit({"revealed": u, "text": f"Showing the supplied call for {u}."})
    out = []
    for fact in (desk.book.label, desk.book.band):
        try:
            f = fact(u)
            out.append(f"[{f.id}] {f.text}")
        except UnknownEvidence as e:
            out.append(str(e))
    return "\n".join(out)
