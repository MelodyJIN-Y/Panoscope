"""Deterministic discriminator: "what would settle it".

Tier A (deterministic, no network, no LLM). Given a cluster whose call is **A**
and a competing hypothesis **B** (named by the biologist or derived from the
cluster's own off-type markers), this module names the markers that separate A
from B, each classified honestly against what was actually measured.

**The bucketing engine is ``core/rival.py``.** This module does the jobs core
disowns: deriving the rival from the unit's own off-type markers, resolving aliases
and within-lineage refinements, re-attaching *where else* a marker went, and prose.
The buckets are filters on ``Measured.state``:

- ``supporting_A``    <- OBSERVED, canonical for A (with numbers).
- ``b_here``          <- ``supports_rival``: OBSERVED, canonical for B. Genuine B
                        signal here, which is ambiguity and not a refutation.
- ``b_elsewhere``     <- ``against_rival``: TESTED_ABSENT -- in frame, measured, not
                        reported here. The productive half; no number attached here.
- ``offpanel_absent`` <- ``undecidable``: NEVER_MEASURED or UNDERPOWERED -- off-panel
                        OR given to no cluster by the method; the prose names which
                        frame refused each. Never "argues against B" (panel-absence
                        rule). We never recommend running an experiment.

jazzPanda output is one row per gene, so a number is only ever attached to a gene
that is a top marker of the cluster in question (``EvidenceItem`` enforces it).
``settleable_on_panel`` is ``Rivalry.settleable`` with a floor of 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from panoscope.agent import annotation
from panoscope.agent import config as cfg
from panoscope.agent import data
from panoscope.types.measured import MeasuredState


@data._per_study
def _world_and_builds():
    """The v2 evidence for every unit of the current study, plus its capability frames.

    Cached per study. Imports are local (agent -> pipeline cycle risk). No try/except
    on purpose: a discriminator must not silently answer from no evidence.
    """
    from panoscope import platforms
    from panoscope.pipeline import records
    from panoscope.types.measured import MeasuredWorld

    study = cfg.current_study()
    return records.kept(study), MeasuredWorld(platforms.for_study(study).frames(study))


def _off_panel(m) -> bool:
    """True iff it was the PANEL frame that refused this subject.

    Separates *not on the panel* from *measured, and given to no cluster by jazzPanda*.
    """
    return m.state is MeasuredState.NEVER_MEASURED and m.frame.startswith("panel:")


def _corr(item, name: str) -> Optional[float]:
    """A corroborating statistic off an evidence item. Read, never computed here."""
    return dict(item.corroborating).get(name)


def _marker(item, role: "Role", top_cluster: Optional[str]) -> "DiscriminatorMarker":
    """One bucket entry, read off a v2 evidence item.

    No number can be invented: ``EvidenceItem`` enforces ``statistic is None`` iff
    the subject was not OBSERVED, and the corroborator is dropped on the same test
    rather than on a separate list of states that could drift from it.
    """
    observed = item.measured.carries_number
    return DiscriminatorMarker(
        gene=item.subject.display(),
        role=role,
        on_panel=not _off_panel(item.measured),
        top_cluster=top_cluster,
        glm_coef=item.statistic,
        pearson=_corr(item, "pearson") if observed else None,
    )


def _locates(gene: str) -> Optional[str]:
    """Which unit this gene peaked in. A locating fact, never a number."""
    row = data.get_marker(gene)
    return str(row["top_cluster"]) if row is not None else None


Role = Literal["supports_A", "supports_B_here", "b_localizes_elsewhere", "offpanel_absent"]

# jazzPanda "not significant in any cluster" sentinel (a gene on the panel that
# jazzPanda did not assign to a real cluster).
_NOSIG = "NoSig"


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DiscriminatorMarker:
    """One marker in the A-vs-B comparison.

    ``glm_coef``/``pearson`` are set ONLY when the gene is a top marker of the
    cluster under discussion (``role`` in {supports_A, supports_B_here}); for
    markers that localize elsewhere or are off-panel they are None — no number is
    ever attributed to a cluster that did not produce it.
    """

    gene: str
    role: Role
    on_panel: bool
    top_cluster: Optional[str]  # where the gene localizes; None if off-panel
    glm_coef: Optional[float]
    pearson: Optional[float]


@dataclass(frozen=True)
class Discrimination:
    cluster: str
    call_A: str
    alt_B: Optional[str]  # normalized canonical-type key, or None if no rival
    supporting_A: tuple[DiscriminatorMarker, ...]
    b_here: tuple[DiscriminatorMarker, ...]
    b_elsewhere: tuple[DiscriminatorMarker, ...]
    offpanel_absent: tuple[DiscriminatorMarker, ...]
    settleable_on_panel: bool
    reason: str
    source_trace: tuple[str, ...]
    # The biologist named a SUBTYPE / synonym of the call's own lineage (e.g. CAF for
    # Stromal): a within-lineage refinement, not a rivalry the panel can discriminate.
    refinement: bool = False


# --------------------------------------------------------------------------- #
# Cell-type normalization
# --------------------------------------------------------------------------- #
def _canon_key(s: str) -> str:
    """Collapse a cell-type string to a comparison key: upper, no spaces/_/-."""
    return s.strip().upper().replace(" ", "").replace("_", "").replace("-", "")


def _synonyms() -> dict[str, str]:
    """Comparison-key -> annotated cell type, from the study's reference view (lab then
    ontology synonyms; the first that reaches an annotated type wins a shared key)."""
    kmap, out = _key_by_canon(), {}
    for syn, t in annotation._view().synonyms():
        if target := kmap.get(_canon_key(t)):
            out.setdefault(_canon_key(syn), target)
    return out


def _key_by_canon() -> dict[str, str]:
    """Comparison-key -> canonical cell-type name, over the dataset's annotated types."""
    return {_canon_key(k): k for k in annotation.all_canonical()}


def _normalize_cell_type(s: Optional[str]) -> Optional[str]:
    """Map a free-text cell type onto a canonical-map key, or None if unknown."""
    if not s:
        return None
    key = _canon_key(s)
    kmap = _key_by_canon()
    if key in kmap:
        return kmap[key]
    # Only to a type this study annotated: an unrecognised word stays unrecognised and
    # ``discriminate`` declines it by name rather than substituting a label.
    return _synonyms().get(key)


def _lineage_keys_for(call_A: str) -> tuple[str, ...]:
    """Comparison-keys that name the CALL's own lineage: its type name plus any alias
    that maps to it (for Stromal: STROMAL, CAF, FIBROBLAST, FIBROBLASTS)."""
    keys = {_canon_key(call_A)}
    keys.update(k for k, t in _synonyms().items() if t == call_A)
    return tuple(k for k in keys if k)


def _refines_call(alt_raw: str, call_A: str) -> bool:
    """True if the biologist's alternative is a subtype/synonym of the CALL's lineage
    (e.g. 'cancer-associated fibroblast', 'CAF', 'myofibroblast' when the call is
    Stromal). That is a within-lineage refinement, not a distinct rival to discriminate.
    Matched by substring so multi-word subtype names ('matrix-remodelling CAF') resolve."""
    key = _canon_key(alt_raw)
    if not key:
        return False
    return any(kw in key or key in kw for kw in _lineage_keys_for(call_A))


def _refinement_reason(alt_raw: str, call_A: str) -> str:
    """Honest prose for a within-lineage refinement: the panel supports the lineage, the
    markers that would resolve a subtype are off-panel, so it is a tissue-context call."""
    A = _label(call_A)
    alt = alt_raw.strip()
    off = "; ".join(_unusable(genes, why) for genes, why in _by_reason(annotation.offpanel_canonical(call_A)))
    tail = (f" Of the known markers of {A}, {off}, so the panel cannot separate {alt} from generic {A}." if off else
            f" The panel cannot separate {alt} from generic {A} on the measured markers.")
    return (
        f"{alt} is a subtype of the {A} lineage, not a distinct cell type this panel can discriminate."
        f"{tail} Refining to {alt} is a tissue-context call to record, not one the markers settle."
    )


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def discriminate(cluster: str, alt_cell_type: Optional[str] = None) -> Discrimination:
    """Bucket the markers that separate this cluster's call from an alternative.

    Deterministic and network-free. ``KeyError`` if the cluster is unknown.
    """
    from panoscope.core.rival import competitor, rival_test

    call_A = data.cell_type_for(cluster)  # raises KeyError on unknown cluster
    builds, world = _world_and_builds()
    ev = builds[cluster].evidence

    # Resolve the competing hypothesis B.
    refinement = False
    if alt_cell_type is not None:
        alt_B = _normalize_cell_type(alt_cell_type)
        if _canon_key(alt_cell_type) == _canon_key(call_A):
            # the biologist named the SAME type as the call: a no-op, nothing to discriminate.
            alt_B, reason = None, f"the alternative equals the call ({call_A}); nothing to discriminate."
        elif alt_B == call_A or (alt_B is None and _refines_call(alt_cell_type, call_A)):
            # a DIFFERENT term that maps to the call's lineage (e.g. CAF for Stromal): a
            # within-lineage refinement, not a rivalry the panel can discriminate.
            refinement, alt_B = True, None
            reason = _refinement_reason(alt_cell_type, call_A)
        elif alt_B is None:
            reason = f"'{alt_cell_type}' is not a cell type with a canonical marker set; cannot discriminate."
        else:
            reason = ""
    else:
        alt_B = competitor(ev, call_A, annotation.all_canonical()).value
        reason = (
            "" if alt_B is not None
            else f"no competing cell-type hypothesis is evident in {cluster}'s measured markers; "
                 f"the call rests on its {_label(call_A)} markers."
        )

    # The buckets come from core.rival, against the four-state lattice. supporting_A
    # is the same filter core.rival applies to ``supports_call``, applied here because
    # it is wanted even when there is no rival to test.
    canon_A = {g.upper() for g in annotation.canonical_markers(call_A)}
    supporting_A = tuple(
        _marker(i, "supports_A", cluster)
        for i in ev.items  # statistic-descending: the strongest support leads
        if i.measured.carries_number and i.subject.display().upper() in canon_A
    )

    b_here: tuple[DiscriminatorMarker, ...] = ()
    b_elsewhere: tuple[DiscriminatorMarker, ...] = ()
    offpanel: tuple[DiscriminatorMarker, ...] = ()
    settleable = False

    if alt_B is not None:
        r = rival_test(
            ev, call_A, alt_B,
            tuple(annotation.canonical_markers(call_A)),
            tuple(annotation.canonical_markers(alt_B)),
            world,
            floor=1,  # v1's settleable_on_panel was bool(b_here or b_elsewhere)
        ).value
        b_here = tuple(_marker(i, "supports_B_here", cluster) for i in r.supports_rival)
        # top_cluster is re-attached here, not in core: an item carries one unit's
        # evidence and has no idea where else the gene went. "localizes to c5, not c3"
        # is a locating fact with no number, and the UI and prose both read it.
        b_elsewhere = tuple(
            _marker(i, "b_localizes_elsewhere", _locates(i.subject.display()))
            for i in r.against_rival
        )
        # Off-panel OR given to no cluster; never "against B".
        offpanel = tuple(_marker(i, "offpanel_absent", None) for i in r.undecidable)
        settleable = r.settleable

    return Discrimination(
        cluster=cluster,
        call_A=call_A,
        alt_B=alt_B,
        supporting_A=supporting_A,
        b_here=tuple(b_here),
        b_elsewhere=tuple(b_elsewhere),
        offpanel_absent=tuple(offpanel),
        settleable_on_panel=settleable,
        reason=reason,
        source_trace=_trace(supporting_A, tuple(b_here), tuple(b_elsewhere), tuple(offpanel)),
        refinement=refinement,
    )


def _trace(
    supporting_A: tuple[DiscriminatorMarker, ...],
    b_here: tuple[DiscriminatorMarker, ...],
    b_elsewhere: tuple[DiscriminatorMarker, ...],
    offpanel: tuple[DiscriminatorMarker, ...],
) -> tuple[str, ...]:
    """Every fact used. Numbers appear ONLY for this cluster's own top markers."""
    trace: list[str] = []
    for m in (*supporting_A, *b_here):  # both are top markers of this cluster
        trace.append(f"jz:{m.gene}:glm_coef={m.glm_coef:.6f}")
        trace.append(f"jz:{m.gene}:pearson={m.pearson:.6f}")
    for m in b_elsewhere:  # a locating fact, not a number attributed here
        trace.append(f"jz:{m.gene}:top_cluster={m.top_cluster}")
    for m in offpanel:
        # WHICH frame refused it. "off_panel=True" for a gene the panel carried and
        # the measurement could not localize would be a fabricated fact about the panel.
        trace.append(f"panel:{m.gene}:off_panel=True" if not m.on_panel
                     else f"detect:{m.gene}:no_cluster=True")
    return tuple(trace)


# --------------------------------------------------------------------------- #
# Deterministic prose (used by the fallback and the proactive opening line)
# --------------------------------------------------------------------------- #
def _fmt(markers: tuple[DiscriminatorMarker, ...], n: int = 3) -> str:
    """Gene (glm_coef X.XX) list for markers that carry a number."""
    return ", ".join(
        f"{m.gene} (glm_coef {m.glm_coef:.2f})" for m in markers[:n] if m.glm_coef is not None
    )


def _label(cell_type: str) -> str:
    return cell_type.replace("_", " ")


def _by_cluster(markers) -> dict[str, list[str]]:
    """Genes grouped by the cluster they localize to (``NoSig`` when none), in order."""
    out: dict[str, list[str]] = {}
    for m in markers:
        out.setdefault(m.top_cluster or _NOSIG, []).append(m.gene)
    return out


def _by_reason(genes) -> list[tuple[list[str], str]]:
    """``(genes, why they decide nothing here)``. Off the panel, left out of the analysis, and measured but given to no
    cluster are three facts. To say one of them for another would make up a fact about the panel."""
    left = cfg.current_study().left_out
    out: dict[str, list[str]] = {}
    for g in genes:
        out.setdefault("no_signal" if data.panel_contains(g) else "left_out" if g.upper() in left else "off_panel", []).append(g)
    return [(g, why) for why, g in out.items()]


def _unusable(genes: list[str], why: str) -> str:
    one = len(genes) == 1
    be, it = ("is", "it") if one else ("are", "them")
    return f"{', '.join(genes)} " + {
        "off_panel": f"{be} off-panel and {'was' if one else 'were'} never measured",
        "left_out": f"{be} not in this analysis, although the instrument measured {it}",
        "no_signal": f"{'was' if one else 'were'} measured, but jazzPanda gave {it} to no cluster"}[why]


def _against(d: Discrimination) -> tuple[list[DiscriminatorMarker], list[DiscriminatorMarker]]:
    """The rival's markers that mark another cluster: those that speak against the rival, and those that this cluster's
    cells hold more of all the same. The method gives each gene to one cluster, so the second kind says nothing against it."""
    held = [m for m in d.b_elsewhere if m.top_cluster not in (None, _NOSIG) and data.holds_more(m.gene, d.cluster, [m.top_cluster])]
    return [m for m in d.b_elsewhere if m not in held], held


def _marks(markers) -> str:
    """'CPA3, CTSG mark c9 and TPSAB1 marks c3'."""
    return " and ".join(f"{', '.join(genes)} mark{'s' if len(genes) == 1 else ''} {'no cluster' if cl == _NOSIG else cl}"
                        for cl, genes in _by_cluster(markers).items())


def _known(d: Discrimination) -> str:
    one, B = len(d.b_here) == 1, _label(d.alt_B or "")
    return f"{_fmt(d.b_here)}, {'a known marker' if one else 'known markers'} of {B}, {'marks' if one else 'mark'}"


def _outcome(d: Discrimination) -> str:
    """What the measured markers come to. Whether a call needs a re-check is for the fixed rules to say, never for this."""
    if d.b_here or _against(d)[1]:
        return "the markers do not all point one way"
    return f"on the measured markers this leans {_label(d.call_A)}" if d.settleable_on_panel else \
        f"the markers that would decide it could not be used, so this study cannot settle {_label(d.call_A)} vs {_label(d.alt_B)}"


def settle_summary(d: Discrimination) -> str:
    """Grounded, panel-absence-safe prose. Quotes numbers only for own top markers,
    flags genes that could not be used by name, and never recommends an experiment."""
    A = _label(d.call_A)

    if d.alt_B is None:
        lead = f"{d.cluster} reads {A}"
        if d.supporting_A:
            lead += f", supported by {_fmt(d.supporting_A)}"
        lead += "."
        if d.reason:
            lead += " " + d.reason[0].upper() + d.reason[1:]
        return lead

    B = _label(d.alt_B)
    parts: list[str] = [f"To tell {A} from {B} in {d.cluster}:"]
    if d.supporting_A:
        parts.append(f"{A} is supported here by {_fmt(d.supporting_A)}.")
    if d.b_here:
        parts.append(f"{_known(d)} {d.cluster} too, which speaks for {B}.")
    against, held = _against(d)
    if against:
        parts.append(f"Of the {'other ' if d.b_here else ''}known markers of {B}, {_marks(against)}, not {d.cluster}, "
                     f"which speaks against {B}.")
    if held:
        parts.append(f"{_marks(held)}, but the cells of {d.cluster} hold more of {'it' if len(held) == 1 else 'them'}, "
                     f"which says nothing against {B}.")
    for genes, why in _by_reason(m.gene for m in d.offpanel_absent):
        parts.append(f"{_unusable(genes, why)}, so {'it' if len(genes) == 1 else 'they'} cannot settle it.")
    end = _outcome(d)
    return " ".join([*parts, end[0].upper() + end[1:] + "."])


def settle_line(d: Discrimination) -> str:
    """One compact grounded sentence. Empty if there is no rival hypothesis to settle. Quotes numbers only for this
    cluster's own markers; flags genes that could not be used without recommending any experiment."""
    if d.alt_B is None:
        return ""
    A, B = _label(d.call_A), _label(d.alt_B)
    against, held = _against(d)
    bits = [f"{_known(d)} this cluster too"] if d.b_here else []
    bits += [f"{_marks(against)} instead"] if against else []
    bits += [f"{_marks(held)}, though more of {'it' if len(held) == 1 else 'them'} is here"] if held else []
    bits += [_unusable(genes, why) for genes, why in _by_reason(m.gene for m in d.offpanel_absent)]
    return f" To settle {A} vs {B}: {'; '.join(bits)} — {_outcome(d)}."
