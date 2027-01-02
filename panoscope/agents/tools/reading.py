"""Reading: what was measured, what the case holds, what the study board says, what the lab knows."""

from __future__ import annotations

from typing import Annotated, Iterable

from panoscope.agents.desk import Desk
from panoscope.agents.evidence import Fact, Hidden, UnknownEvidence, plain, pretty_set
from panoscope.agents.tools import Refused, say, tool
from panoscope.agents.words import kinds_in
from panoscope.analyses import SPECS
from panoscope.cases import view
from panoscope.cases.store import Case

OVERVIEW = 15


def lines(facts: list[Fact] | tuple[Fact, ...]) -> str:
    return "\n".join(f"[{f.id}] {f.text}" for f in facts)


def _resolve(desk: Desk, name: str, units: list[str]) -> list[Fact]:
    """A gene, gene set, cell type or evidence ID, whichever it is."""
    b = desk.book
    if "@" in name or name.startswith("condition:") or name in b.rows:
        return [b.get(name)]
    out = []
    for u in units:
        sets = b._sets.get(u, {})
        key = name.upper().replace(" ", "_")
        hit = next((s for s in (key, f"HALLMARK_{key}") if s in sets), None)
        kind = next((t for t in b.reference if plain(t).lower().rstrip("s") == plain(name).lower().rstrip("s")), None) \
            or (next(iter(named)) if not b.symbol(name) and len(named := kinds_in(name, b) & set(b.reference)) == 1 else None)
        out.append(b.program(hit, u) if hit else b.markers_of(kind, u) if kind else b.gene(name, u))
    return out


@tool
def query_evidence(
        desk: Desk,
        about: Annotated[str, say("a cluster such as c8, two as c8+c6, or 'study' for the study's conditions")],
        names: Annotated[list[str], say("genes, gene sets, cell types or evidence IDs to look up; empty for an overview")] = [],  # noqa: B006
        kind: Annotated[str, say("another kind of result that this study holds, such as differential-expression for what changes with "
                                 "treatment or differential-abundance for how common a cell type is; empty for the kind being discussed")] = "",
) -> str:
    """Look up what was measured. Every fact comes back with an evidence ID to cite and a sentence written by code.

    A gene is always in one of four states: a marker here; measured but not a marker here, which is real evidence;
    measured but given to no cluster; or never measured. The last two say nothing for or against. Asking for a cell type
    gives its reference markers and what each one did here."""
    b = desk.book
    if kind and kind != desk.analysis:
        if desk.role not in ("case_lead", "study_auditor"):
            raise Refused("you work on one kind of result")
        if kind not in b.analyses:
            raise Refused(f"this study holds no result of that kind; it holds {', '.join(b.analyses) or 'none'}")
        rows = [f for u in ([""] if about.strip().lower() == "study" else [b.known(x.strip()) for x in about.split("+") if x.strip()])
                for f in b.rows_about(kind, u, names)]
        return lines(list(dict.fromkeys(rows))) or "These methods reported nothing on that. That is not a finding that nothing changes."
    if about.strip().lower() == "study":
        known = [b.condition(n) for n in ("tissue", "platform", "panel size")]
        found, bad = known, []
        units: list[str] = []
    else:
        units = [u.strip() for u in about.split("+") if u.strip()]
        for u in units:
            b.known(u)
        found, bad = [], []
    for n in names[:40]:
        try:
            found += _resolve(desk, n.strip(), units or list(b.units))
        except UnknownEvidence as e:
            bad.append(f"- {n}: {e}")
    if not names and units:
        for u in units:
            if desk.analysis in ("marker-analysis", "gene-set-analysis") or not b.rows_about(desk.analysis, u):
                found += b.top_markers(u, OVERVIEW)
                found += [f for f in b.programs(u) if f.state == "observed" and "suggestive" not in f.text][:OVERVIEW]
            found += b.rows_about(desk.analysis, u)
            for fact in (b.label, b.band, *([b.sets] if desk.analysis == "gene-set-analysis" else [])):
                try:
                    found.append(fact(u))
                except Hidden as e:
                    bad.append(f"- {e}")
                except UnknownEvidence:
                    pass
        for u in units:
            sets = b.programs(u)
            if n := sum(f.state == "underpowered" for f in sets):
                bad.append(f"- {u}: {n} gene sets could not be judged, because too few of their genes were measured and given to a cluster, or point to them")
            if none := [f.names[1] for f in sets if f.state == "tested_absent"]:
                bad.append(f"- {u}: tested and not enriched: {', '.join(none[:20])}")
    elif names and units:
        found += [f for u in units for f in b.rows_about(desk.analysis, u, names)]
    out = lines(list(dict.fromkeys(found)))
    return "\n".join(x for x in (out, *dict.fromkeys(bad)) if x) or "Nothing was found for that."


@tool
def compare_methods(
        desk: Desk,
        about: Annotated[str, say("a cluster such as c8, or a gene, pair or contrast")],
) -> str:
    """Compare what each method reported for the same question: agree, differ and why, conflict, or not comparable.

    Agreement is not extra proof, because the methods read the same cells."""
    from panoscope.analyses.compare import compare

    have = desk.book.methods(desk.analysis)
    if len(have) < 2:
        only = SPECS[have[0]].package if have else "none"
        raise Refused(f"there is nothing to compare: this study holds one method for {desk.analysis} ({only})")
    return compare(desk.book, desk.analysis, about)


@tool
def read_case(
        desk: Desk,
        cluster: Annotated[str, say("another cluster's case; empty for the one you are working on")] = "",
) -> str:
    """Read a case: its explanations, predictions, tests with their outcomes, objections and open points."""
    case = desk.case
    if cluster and (case is None or cluster != case.subject):
        if desk.role in ("investigator", "challenger"):
            raise Refused("you work on one case, and have no access to others")
        case = Case.latest(desk.study.id, cluster, desk.analysis)
    if case is None:
        raise Refused(f"there is no case {'on ' + cluster if cluster else 'open'} yet")
    return view.case_text(case, desk.book, call_only=desk.role == "challenger", who=desk.role == "case_lead")


@tool
def read_study(
        desk: Desk,
        show: Annotated[str, say("'all', 'undecided' or 'needs review'")] = "all",
) -> str:
    """Read the study board: each cluster with its call, confidence, case state and open points."""
    return view.board_text(view.board(desk.book), show, who=desk.role == "case_lead")


@tool
def recall_knowledge(
        desk: Desk,
        about: Annotated[str, say("a cluster, gene, gene set or cell type; empty for everything that applies here")] = "",
) -> str:
    """Recall what this lab already knows that applies here, with who said it, its conditions and any disagreement.

    Knowledge that does not apply is listed with the reason. It is the lab's judgement, never a measurement."""
    facts, unusable, held = lab_notes(desk, about, desk.book.hidden)
    out = [*(f"[{f.id}] {f.text}" for f in facts), *unusable, *([held] if held else [])]
    return "\n".join(out) or "The lab has recorded nothing that bears on this."


def lab_notes(desk: Desk, about: str, undecided: Iterable[str]) -> tuple[list[Fact], list[str], str]:
    """Notes that apply here, as facts; those that do not, with the reason; and how many were
    held back because they name a cell type for an undecided cluster."""
    from panoscope.agent.tools import memory_base_dir
    from panoscope.knowledge.applies import Verdict
    from panoscope.knowledge.recall import recall

    unit = about.strip() if about.strip() in desk.book.units else ""
    topic = about.strip() if about.strip() and not unit else None
    got = recall(desk.study, subject=unit or None, topic=topic, undecided_units=sorted(undecided), base_dir=memory_base_dir())
    facts, unusable = [], []
    for i in got.items:
        if not i.usable:
            unusable.append(f"- {'cannot tell if it applies' if i.verdict is Verdict.CANNOT_TELL else 'does not apply'} here: "
                            f"“{i.text}” ({i.reason})")
            continue
        facts.append(desk.book.note(i))
    return facts, unusable, got.message


def nice(name: str) -> str:
    return pretty_set(name) if name.startswith("HALLMARK_") else name
