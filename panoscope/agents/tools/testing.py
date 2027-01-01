"""Testing: run an approved test, or ask for one."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict

from panoscope import tests_library
from panoscope.agents.answer import entry_problem
from panoscope.agents.desk import Desk
from panoscope.agents.tools import Refused, say, tool
from panoscope.cases.bench import now
from panoscope.cases.store import STUDY, Case, test_key, units_of
from panoscope.cases.view import test_line


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanation: Annotated[str, say("its ID, such as e1, or a short name if it is new")]
    expects: Annotated[Literal["supports", "argues_against"],
                       say("what the test would say about its doubt if this explanation were true")]


def approved(desk: Desk) -> str:
    out = ["Approved tests here. Each asks about one doubt:"]
    for c in tests_library.for_analysis(desk.analysis):
        out.append(f"- {c.id}: {c.question} Settings: "
                   + ("; ".join(f"{k} = {v}" for k, v in c.params.items()) or "none") + ".")
    return "\n".join(out)


def _subject(desk: Desk, params: dict[str, Any]) -> str:
    """The case a test belongs to: the open one, that of the cluster it names, or that of the whole study."""
    u = params.get("unit")
    if desk.role == "case_lead" and isinstance(u, str) and u in desk.book.units and desk.page != STUDY:
        return u
    return desk.subject or (desk.case.subject if desk.case else desk.page)


def _ready(desk: Desk, test: str, settings: dict[str, Any]) -> dict[str, Any]:
    """The settings as a case stores them, once the test can run here. This comes before anything is stored: a prediction for
    a test that can never run would stay in the case as an open point."""
    params, card = desk.bench.clean(test, settings), tests_library.get(test).CARD
    if card not in tests_library.for_analysis(desk.analysis):
        raise Refused(f"{test} is not approved for {desk.analysis}")
    if lacking := [p for p, what in card.params.items() if what.endswith("(required)") and p not in params]:
        raise Refused(f"{test} needs {', '.join(lacking)}")
    return params


@tool(extra=approved)
def run_test(
        desk: Desk,
        test: Annotated[str, say("an approved test")],
        settings: Annotated[dict[str, Any], say("the test's settings, such as {'unit': 'c8'}")],
        predictions: Annotated[list[Prediction], say(
            "what each explanation expects, unless you already stated it; needed before the test can run")] = [],  # noqa: B006
) -> str:
    """Run one approved test on this study's data. Every explanation's prediction is stored first, then the test runs.

    The outcome is about the doubt the test addresses: supports it, argues against it, or cannot tell. "Cannot tell"
    is never a pass. The same test with the same settings returns the stored result."""
    params = _ready(desk, test, settings)
    subject = _subject(desk, params)
    if not subject:
        raise Refused("say which cluster this is about, with the 'unit' setting")
    case = desk.about(subject)
    key = test_key(test, params)
    ran = any(e.data["key"] == key for e in case.of("test"))
    if not ran or case.any_order:
        for p in predictions:
            eid = _known(desk, case, p.explanation)
            if not any(x.data["key"] == key and x.data["explanation"] == eid for x in case.of("prediction")):
                case.predict(eid, test, params, p.expects, desk.role, now())
    desk.emit({"step": "test", "text": tests_library.get(test).CARD.question, "about": subject})
    entry, again = desk.bench.run(case, test, params, desk.role)
    if desk.case is None or desk.role == "case_lead":
        desk.case = case
    card = tests_library.get(test).CARD
    trust = card.rates.sentence() if card.rates else "How often it is right has not been measured."
    note = "This had already been run; here is the stored result.\n" if again else ""
    return f"{note}{test_line(entry)}\nHow far to trust it: {trust} {card.can_mislead}"


def _known(desk: Desk, case: Case, name: str) -> str:
    """An explanation's ID. A new one from the conversation is added, resting on the cluster's
    top markers: whatever the cluster is, it has to explain those."""
    ids = case.explanation_ids
    if name.strip() in ids:
        return name.strip()
    for x in case.standing():
        if x["name"].strip().lower() == name.strip().lower():
            return x["id"]
    if desk.role != "case_lead":
        raise Refused(f"no explanation {name!r}; propose it first. There are: {', '.join(ids) or 'none'}")
    if why := entry_problem(name, desk.book, units_of(case.subject)):      # as for one that is proposed
        raise Refused(why)
    e = case.explain(name, False, "Raised in conversation.",
                     [f.id for f in desk.book.leading(units_of(case.subject), case.analysis, 3)[:3]], desk.role, now())
    return e.data["id"]


@tool(extra=approved)
def propose_test(
        desk: Desk,
        test: Annotated[str, say("an approved test")],
        settings: Annotated[dict[str, Any], say("its settings, such as {'unit': 'c8'}")],
        reason: Annotated[str, say("the doubt it would settle, in one sentence")],
) -> str:
    """Ask for an approved test to be run. You do not see the result: code runs it after you finish, and its outcome
    decides whether your objection stands. Name the test in that objection's settled_by."""
    params = _ready(desk, test, settings)
    if not reason.strip():
        raise Refused("say which doubt it would settle")
    key = test_key(test, params)
    if any(r["key"] == key for r in desk.requests):
        return f"{key} is already asked for."
    desk.requests.append({"key": key, "test": test, "settings": params, "reason": reason.strip()})
    return f"Asked for {key}."
