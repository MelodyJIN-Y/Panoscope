"""What each agent is given. Code writes every brief; no agent writes one for another.

What is left out matters as much as what is in: the Investigator is not told the supplied
label, the Challenger not how anyone reasoned, the Literature Reviewer not which answer is
hoped for, and the Study Auditor not what was said in conversation.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from langchain_core.messages import AnyMessage, HumanMessage

from panoscope.agents.desk import Desk
from panoscope.agents.evidence import plain
from panoscope.agents.tools.reading import lab_notes, lines
from panoscope.agents.words import unlabelled
from panoscope.analyses import ANALYSES
from panoscope.cases import view
from panoscope.cases.store import STUDY, Case, units_of


def study(desk: Desk) -> str:
    return "\n".join(desk.book.setting)


def _others(desk: Desk) -> str:
    """The other clusters' calls, and which of them are in doubt."""
    mine = units_of(desk.subject)
    return "; ".join(f"{x.unit} {x.label}" + (" (in doubt)" if x.verify and not x.decided else "")
                     for x in view.board(desk.book) if x.unit not in mine and x.label)


def investigation(desk: Desk, explanation: str = "") -> str:
    b, a = desk.book, ANALYSES[desk.analysis]
    units = units_of(desk.subject)
    facts = b.leading(units, desk.analysis, 12)
    parts = [f"# The question\n{a.question} The subject is {desk.subject or 'the whole study'}.",
             f"# The study\n{study(desk)}",
             "# Some of what was measured\n" + "\n".join(f"[{f.id}] {f.text}" for f in facts)
             + "\nquery_evidence has the rest.",
             "# Explanations usually worth ruling out\n" + "\n".join(
                 f"- {r.text}{' (technical)' if r.technical else ''}" + (f"; test: {r.test}" if r.test else "") for r in a.rivals)]
    if others := _others(desk):
        parts.append(f"# Calls on the other clusters\n{others}.")
    # Every note naming a cell type for this subject is left out, whether or not it is decided.
    notes, _, held = lab_notes(desk, (units or ("",))[0], units)
    if notes:
        parts.append(f"# What this lab knows that applies here. Its judgement, not a measurement\n{lines(notes)}")
    if held:
        parts.append("Past notes that name a cell type for this subject were left out, so that you judge it afresh.")
    if explanation:
        parts.append(f"# One explanation to include\n{unlabelled(explanation, b, units)}")
    if "predictions" in desk.without:
        parts.append("# Order of work\nYou may run a test first and state afterwards what each explanation expected of it.")
    if desk.case is not None and len(desk.case.entries) > 1:
        parts.append(f"# The case so far\n{view.case_text(desk.case, b, who=False)}")
    parts.append(f"# What this kind of analysis cannot show\n{a.cannot_show}")
    return "\n\n".join(parts)


def challenge(desk: Desk) -> str:
    return "\n\n".join([
        f"# The study\n{study(desk)}",
        f"# The call and its evidence\n{view.case_text(desk.case, desk.book, call_only=True)}",
        "# Some of what was measured\n" + lines(desk.book.leading(units_of(desk.subject), desk.analysis, 12)),
        f"# What this kind of analysis cannot show\n{ANALYSES[desk.analysis].cannot_show}"])


def literature(desk: Desk, question: str) -> str:
    m = desk.study.manifest
    known = [f"{n}: {m[n]}" for n in ("tissue", "species", "disease", "platform") if m.get(n)]
    return f"# The question\n{question}\n\n# The study's setting\n" + "\n".join(known)


def audit(desk: Desk) -> str:
    b = desk.book
    waits = "\n".join(f"- {ANALYSES[a].id} rests on {', '.join(ANALYSES[a].depends_on)}"
                      for a in b.analyses if ANALYSES[a].depends_on)
    waits += "".join(f"\n- {'The whole-study reading' if c.subject == STUDY else f'The reading of {c.subject}'} for {c.analysis} "
                     f"was signed before the cell type of {', '.join(moved)} changed"
                     for c in Case.all(b.study.id) if (moved := view.calls_changed(c, b)))
    return "\n\n".join([
        f"# The study\n{study(desk)}",
        f"# The board\n{view.board_text(view.board(b), who=False)}",
        f"# What rests on what\n{waits or 'Nothing else rests on these calls yet.'}",
        f"# Cell types with reference markers here\n{', '.join(plain(t) for t in b.reference)}."])


def conversion(_desk: Desk) -> str:
    return "Work out how the files in this study's folder fit the format. Start by listing them."


def claim(text: str, facts: Sequence[str]) -> str:
    return "# The sentence\n" + text + "\n\n# What it rests on, and what is known of what it names\n" + "\n".join(f"- {f}" for f in facts)


def turn(desk: Desk, said: str, *, screen: str = "", before: Sequence[tuple[str, str]] = (), used: Iterable[str] = (),
         running: Sequence[str] = (), unit: str = "") -> str:
    """The Case Lead's pack: rebuilt by code every turn, stable parts first."""
    parts = [f"# The study\n{study(desk)}", f"# The board\n{view.board_text(view.board(desk.book))}"]
    if wanted := view.expected(desk.book):
        parts.append("# What the biologist said at setup they expect. A claim to test, and evidence for nothing\n" + "\n".join(f"- {x}" for x in wanted))
    parts.append(f"# On screen\n{screen or 'Nothing in particular.'}")
    if desk.case is not None:
        about = "the whole study" if desk.case.subject == STUDY else desk.case.subject
        parts.append(f"# The case on {about}\n{view.case_text(desk.case, desk.book)}")
        if len(Case.all(desk.study.id)) > 1:
            parts.append("Other clusters may have cases too; read_case shows them.")
    elif unit in desk.book.units:
        parts.append(f"# The case on {unit}\nThere is none yet, so read_case has nothing to show. A test or an investigation opens one.")
    if running:
        parts.append("# Running in the background now\n" + "\n".join(f"- {x}" for x in running))
    if ids := list(dict.fromkeys(used)):
        parts.append(f"# Evidence already used in this conversation\n{', '.join(ids[-40:])}")
    if before:
        parts.append("# The conversation so far\n" + "\n".join(f"{who}: {text}" for who, text in before))
    parts.append(f"# The biologist now says\n{said}")
    return "\n\n".join(parts)


def carried_over(desk: Desk, old: Sequence[AnyMessage]) -> str:
    """What replaces a long history. Built from stored entries, so no value can move to
    another cluster, and the biologist's own words stay as they were typed."""
    first = next((m for m in old if isinstance(m, HumanMessage)), None)
    said = [m.text for m in old if isinstance(m, HumanMessage) and m.text.startswith("The biologist says")]
    parts = ["Earlier steps were removed to save room. Nothing was lost: this is what they stored.",
             first.text if first is not None else ""]
    if desk.case is not None and desk.role == "literature_reviewer":      # not told where the case stands
        parts.append("# Quotes stored so far\n" + ("\n".join(f"- {q.data['id']} {q.data['paper']}" for q in desk.case.of("quote") if q.data["id"] in desk.quoted) or "None."))
    elif desk.case is not None:
        parts.append("# The case so far\n" + view.case_text(desk.case, desk.book, call_only=desk.role == "challenger",
                                                            who=desk.role == "case_lead"))
    if desk.flags:
        parts.append("# Flagged so far\n" + "\n".join(f"- {f['id']} {', '.join(f['clusters'])}: {f['text']}" for f in desk.flags))
    if desk.requests:
        parts.append("# Tests asked for\n" + "\n".join(f"- {r['key']}" for r in desk.requests))
    if desk.opened:
        parts.append(f"# Papers opened\n{', '.join(sorted(desk.opened))}")
    return "\n\n".join(p for p in [*parts, *said] if p)
