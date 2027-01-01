"""The biologist's confirmed overrides, applied to what is SHOWN.

Panoscope keeps two things apart on purpose. ``pipeline.v1_verdicts`` computes the
call from one method's output and is never mutated: it is what ``panoscope
build`` writes into the tree, what the golden projection hashes, and what the
CSV exports. This module is the other half — the biologist's own call, laid
over the computed one at the moment something is rendered or written into
prose, producing NEW objects and leaving the computed ones intact.

Lives in ``agent/`` so the chat prose (``agent/fallback``) and the UI compose the
same call; otherwise the chat silently overrules the biologist.

What it does NOT do: invent. An override renames a call; it never supplies a
number, moves a band or adds a marker. The statistics in a composed object are
the computed ones, unchanged. Which of them drive the call follows the new call:
the old call's own markers do not speak for it.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Optional

from panoscope.agent.types import ClusterVerdict, OffPanelNote


# --------------------------------------------------------------------------- #
# The biologist's notes
# --------------------------------------------------------------------------- #
def override_notes(dataset: Optional[str] = None) -> dict:
    """The most-recent firing ``celltype_override`` note per cluster (one that
    carries a new call), keyed by cluster.

    Study-gated by ``memory.notes_in_study``: an override is the biologist's own
    call, so applying it to a study they never made it in attributes their
    judgement somewhere they never gave it.

    While a note file is damaged, a note counts only with the saved decision that names
    it: the file may be the one that takes the call back.
    """
    from panoscope.agent import memory
    from panoscope.pipeline import store

    out: dict = {}
    try:
        for n in memory.notes_in_study(dataset):  # sorted by created_at -> last write wins
            if (
                getattr(n, "type", "") == "celltype_override"
                and n.scope == "cluster"
                and n.scope_ref.cluster
                and (getattr(n, "subject_cell_type", "") or "").strip()
            ):
                out[n.scope_ref.cluster] = n
    except Exception:  # noqa: BLE001 - a malformed note never breaks the composition
        return {}
    alone = out and {n.id for n in out.values()} - {d.get("note_id") for d in store.load_decisions(dataset).values()}
    return {c: n for c, n in out.items() if n.id not in alone} if alone and memory.damaged_notes() else out


def own_calls() -> dict:
    """What :func:`compose_verdict` lays over each cluster that the biologist called themselves. The saved decision gives the
    label, always. Its note adds a lineage and a category, as long as it gives the same cell type: a note file can be lost,
    changed, or left behind on another computer, and the call stays the one that was signed."""
    from panoscope.pipeline import decisions

    notes, own = override_notes(), {c: d["label"] for c, d in decisions.current().items() if d["state"] == decisions.OVERRIDDEN}
    return {c: n if (n := notes.get(c)) is not None and n.subject_cell_type.strip() == label
            else SimpleNamespace(subject_cell_type=label) for c, label in own.items()}


def override_call(cluster: str) -> Optional[str]:
    """The biologist's own cell type for ``cluster``, or None."""
    ov = own_calls().get(cluster)
    return ov.subject_cell_type.strip() if ov is not None else None


# --------------------------------------------------------------------------- #
# Panel-absence notes follow the call
# --------------------------------------------------------------------------- #
def offpanel_notes_for(cell_type: str, existing: tuple = ()) -> tuple:
    """The off-panel canonical markers for ONE call, as ``OffPanelNote``s.

    An annotation naming the call wins; otherwise the verdict's existing genes are
    re-worded, since off-panel is a fact about the PANEL, not the call.
    """
    from panoscope.agent import annotation

    ct = (cell_type or "").strip()
    if not ct:
        return tuple(existing)

    def _note(gene: str) -> OffPanelNote:
        return OffPanelNote(
            gene=gene,
            cell_type=ct,
            message=(f"{gene} is off-panel (never measured); its absence is not "
                     f"evidence against {ct}."),
            source="panel:absence",
        )

    derived = annotation.offpanel_canonical(ct)
    if derived:
        return tuple(_note(g) for g in derived)
    return tuple(_note(n.gene) for n in existing)


# --------------------------------------------------------------------------- #
# Composed objects
# --------------------------------------------------------------------------- #
def compose_verdict(v: ClusterVerdict, ov) -> ClusterVerdict:
    """``v`` with ``ov``'s call, lineage and category applied, notes recomputed.

    ``verify`` is left as the rubric set it: literature dissent is a display flag only.
    """
    from panoscope.agent import annotation
    from panoscope.core.compat import CAVEAT_FOR
    from panoscope.core.verdict import FLAG_LOW_PEARSON
    from panoscope.corpus.retrieve import type_key

    new_call = ov.subject_cell_type.strip()  # non-empty: see own_calls
    # What the note says, else what this study says of that cell type. Never the old call's: that was another type.
    known = next((m for m in annotation.load_annotation().values() if type_key(m["cell_type"]) == type_key(new_call)), {})
    changes: dict = {"cell_type": new_call, "cell_type_short": new_call,
                     **{f: getattr(ov, f"subject_{f}", "").strip() or known.get(f, "") for f in ("lineage", "category")}}
    changes["offpanel_notes"] = offpanel_notes_for(new_call, v.offpanel_notes)
    # The opening is renamed and carries the new call's notes and driving markers; their numbers are untouched.
    listed, vague = {g.upper() for g in annotation.canonical_markers(new_call)}, dict(CAVEAT_FOR)[FLAG_LOW_PEARSON]
    changes["opening"] = dataclasses.replace(
        v.opening, cell_type=new_call, offpanel_notes=changes["offpanel_notes"],
        driving_markers=tuple(m for m in v.evidence if m.gene.upper() in listed and vague not in m.caveats))
    return dataclasses.replace(v, **changes)


def composed_verdict_for(cluster: str) -> ClusterVerdict:
    """This cluster's verdict as it should be SHOWN and spoken about.

    The computed verdict when there is no override, so the default path costs
    one dictionary lookup and changes nothing.
    """
    from panoscope.pipeline.v1_verdicts import verdict_for

    v = verdict_for(cluster)
    ov = own_calls().get(cluster)
    return compose_verdict(v, ov) if ov is not None else v


def computed_call(cluster: str) -> str:
    """The call the METHOD produced, whatever the biologist has since decided.

    Kept so prose can show the tension rather than smooth it over: an answer
    that quietly swapped one label for the other would be the same silent
    overrule in the opposite direction.
    """
    from panoscope.pipeline.v1_verdicts import verdict_for

    return verdict_for(cluster).cell_type


__all__ = [
    "compose_verdict",
    "composed_verdict_for",
    "computed_call",
    "offpanel_notes_for",
    "override_call",
    "override_notes",
    "own_calls",
]
