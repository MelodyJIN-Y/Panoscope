"""Drafting: cards for the biologist to confirm. A draft saves nothing and decides nothing."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from panoscope.agents import words as W
from panoscope.agents.desk import Desk
from panoscope.agents.evidence import NOT_MARKERS
from panoscope.agents.tools import Refused, say, tool
from panoscope.analyses import ANALYSES


def _theirs(desk: Desk, *texts: str) -> None:
    """A number, a paper or how sure they are may stand on a card only when the biologist said it."""
    told = desk.told.lower()
    for t in texts:
        for rule in (W.VALUE, W.PAPER, W.CONFIDENCE):
            if odd := next((m[0] for m in rule.finditer(W.by_id(t, desk.book)) if m[0].lower() not in told), ""):
                raise Refused(f"the biologist did not say '{odd}'; use their words")


def _their_reason(desk: Desk, text: str) -> None:
    """A reason or a note is kept under the biologist's name. It may say less than they typed in this conversation, not more:
    every gene in it is one they named, and at least half of its words are theirs.

    ponytail: words, not meaning. One detail added to a true sentence, or a "not" left out of it, gets through, so the card
    asks them to check the words."""
    _theirs(desk, text)
    told, text = (W.by_id(W.tidy(x), desk.book) for x in (desk.told, text))
    named, typed = set(W.genes_in(told, desk.book).values()), {t.lower() for t in W.TOKEN.findall(told)}
    genes = W.genes_in(text, desk.book) | {g: g for g in W.strange_genes(text, desk.book)}
    if new := [n for n, g in genes.items() if g not in named and n.lower() not in typed]:
        raise Refused(f"the biologist did not say '{new[0]}'; use their words")
    theirs, mine = ({w[:5] for w in re.findall(r"[a-z0-9']+", x.lower()) if w not in W.RESTATES} for x in (told, text))
    if 2 * len(mine - theirs) > len(mine):                # by their first letters: "stained" is "staining"
        raise Refused("the biologist did not say most of this; use their words, or ask them what it rests on")


@tool
def draft_decision(
        desk: Desk,
        cluster: Annotated[str, say("the cluster this decides")],
        action: Annotated[Literal["accept", "override", "defer"], say("accept the supplied call, override it, or defer")],
        call: Annotated[str, say("the call in the biologist's own words, or empty to accept or defer")],
        basis: Annotated[str, say("what the biologist said it rests on, in their words")],
        against: Annotated[list[str], say("evidence IDs that point the other way; these stay on the record")] = [],  # noqa: B006
        exclude: Annotated[bool, say("true only if they said to keep the cluster out of the analysis, as doublets or debris; "
                                     "then override with what they called it")] = False,
        decides: Annotated[Literal["cell_type", "reading"] | None, say(
            "what they decided: the cluster's cell type, whichever page is open, or their reading of this page's result; "
            "needed on every page but Markers")] = None,
) -> str:
    """Prepare a decision card for the biologist to confirm. Only their confirmation saves it."""
    desk.book.known(cluster)
    analysis = "marker-analysis" if decides == "cell_type" else desk.analysis
    named = ANALYSES[analysis].has_label
    if not named and decides is None:
        raise Refused(f"say in 'decides' whether they gave the cell type of {cluster}, or a reading of this page's result")
    if named and (why := desk.book.no_call(cluster)):
        raise Refused(why)
    if not basis.strip():
        raise Refused("ask the biologist what it rests on first")
    if action == "override" and not call.strip():
        raise Refused("an override needs the call")
    if exclude and not (action == "override" and named):
        raise Refused("only a cluster's cell type can be decided that way: override it with what the biologist called it")
    if action == "accept" and named and cluster in desk.book.hidden:
        raise Refused(f"the supplied label for {cluster} has not been shown yet, so it cannot be accepted")
    if (like := W.SAME_AS.search(W.by_id(desk.said, desk.book))) and like[1] == cluster != desk.subject:
        raise Refused(f"they compared {desk.subject} with {cluster}; the decision is about {desk.subject}")
    _theirs(desk, call)
    _their_reason(desk, basis)
    ids = [desk.book.get(i).id for i in against]
    if action == "override":              # what the measurements say against their call stays on the record, asked for or not
        rows = [desk.book.markers_of(t, cluster) for t in sorted(W.kinds_in(call, desk.book) & set(desk.book.reference))]
        ids = list(dict.fromkeys([*ids, *(f.id for f in rows if NOT_MARKERS in f.text)]))
    card = dict(card="decision", cluster=cluster, action=action, label=call.strip(), basis=basis.strip(), against=ids,
                analysis=analysis, exclude=exclude)
    desk.cards.append(card)
    desk.emit(card)
    return f"A card to {action} is on screen. Nothing is saved until the biologist confirms it."


@tool
def draft_memory(
        desk: Desk,
        claim: Annotated[str, say("what the biologist told you, as one statement in their words")],
        basis: Annotated[Literal["own_validation", "paper", "convention"],
                         say("what it rests on: their own experiment or data, a paper, or how the lab does things")],
        cluster: Annotated[str, say("the cluster, if it holds only there; otherwise empty")] = "",
) -> str:
    """Prepare a note of something the biologist knows, for them to confirm. Code fills in this study's conditions.

    It starts at the narrowest level. Only the biologist can widen where it applies."""
    from dataclasses import asdict

    from panoscope.agent.tools import memory_base_dir
    from panoscope.knowledge.levels import draft_memory as draft

    if cluster:
        desk.book.known(cluster)
    _their_reason(desk, claim)
    try:
        d = draft(claim, study=desk.study, cluster=cluster or None, basis=basis, base_dir=memory_base_dir(), **W.about(claim, desk.book))
    except ValueError as e:
        raise Refused(str(e)) from None
    clash = [n.claim for n in d.conflicts]
    card = dict(card="memory", claim=claim.strip(), basis=basis, cluster=cluster, draft=asdict(d.draft), conflicts=clash)
    desk.cards.append(card)
    desk.emit(card)
    return "A note is on screen for the biologist to confirm. Nothing is saved until they do." + (
        f" An earlier note says the opposite: “{clash[0]}”. Tell them." if clash else "")
