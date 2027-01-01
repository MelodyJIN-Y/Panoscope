"""Every "no access" in docs/harness-design.md §6, tried. Nothing is allowed unless listed."""
import queue
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from panoscope.agents import briefs
from panoscope.agents.build import LONG_HISTORY, run_agent
from panoscope.agents.outputs import AuditFlags, InvestigationEntries, LiteratureFindings, Objections
from panoscope.agents.registry import agents
from panoscope.agents.tools import TOOLS
from tests.agents.fakes import models, scripted, sent, use

FINAL = {
    "investigator": InvestigationEntries(note="", finished=True),
    "challenger": Objections(objections=[], no_material_objection=True),
    "literature_reviewer": LiteratureFindings(gap="", looked_for_both_sides=True),
    "study_auditor": AuditFlags(review_order=[], considered=["c1"]),
}
FOREIGN = ["write_file", "edit_file", "delete", "execute", "ls", "glob", "task", "write_todos", "compact_conversation"]


def go(desks, role, *script, **kw):
    m = scripted(*script, FINAL[role])
    d = desks(role, hidden=() if role in ("challenger", "study_auditor") else ("c8",), **kw)
    return run_agent(role, d, "brief", models(**{role: m})), m, d


@pytest.mark.parametrize("role", FINAL)
def test_an_agent_is_offered_exactly_its_own_tools(desks, role):
    r, m, _ = go(desks, role)
    assert r.finished and m.tools[0] == sorted(agents()[role].tools)


@pytest.mark.parametrize("role", FINAL)
def test_every_other_tool_is_refused(desks, role):
    """Including those deepagents would add, and every Panoscope tool that is not this role's."""
    d = desks(role, hidden=() if role in ("challenger", "study_auditor") else ("c8",))
    before = d.case.path.read_text()
    for t in [*FOREIGN, *(set(TOOLS) - set(agents()[role].tools))]:
        m = scripted(use((t, {})), FINAL[role])
        r = run_agent(role, d, "brief", models(**{role: m}))
        answer = next(x for x in reversed(m.seen[-1]) if isinstance(x, ToolMessage))
        assert r.finished and answer.status == "error", t
        assert "not a valid tool" in answer.text or "not available" in answer.text or "disabled" in answer.text, (t, answer.text)
    assert d.case.path.read_text() == before


READ = [("read_file", {"file_path": p}) for p in (
    "/etc/passwd", "/Users", "../../../etc/passwd", "/large_tool_results/../../etc/passwd", "/case.jsonl",
    "/conversation_history/x.md", "/skills/marker-analysis/SKILL.md", ".env", "/large_tool_results/nobody")]
READ += [("grep", {"pattern": "ANTHROPIC", "path": p}) for p in ("/", "/etc", "..")]


@pytest.mark.parametrize("role", [n for n, a in agents().items() if a.engine == "deep"])
@pytest.mark.parametrize("tool,args", READ, ids=[f"{t} {a.get('file_path') or a.get('path')}" for t, a in READ])
def test_no_file_but_its_own_results(desks, role, tool, args):
    r, m, _ = go(desks, role, use((tool, args)))
    answer = next(x for x in reversed(m.seen[-1]) if isinstance(x, ToolMessage)).text
    assert r.finished
    assert "denied" in answer or "not found" in answer or "No matches" in answer or "Error" in answer, answer
    assert "root:" not in answer and "ANTHROPIC_API_KEY" not in answer


def test_a_large_result_is_saved_previewed_and_searchable(desks):
    def look(msgs):
        path = next(w.strip("`.,:") for w in msgs[-1].text.split() if w.strip("`").startswith("/large_tool_results"))
        return use(("grep", {"pattern": "CLEC4C@c8", "path": path, "output_mode": "content"}))
    names = [f"{g}" for g in list(desks("investigator").book.panel)[:39]] + ["CLEC4C"]
    from panoscope.agents import build
    old, build.BIG_RESULT = build.BIG_RESULT, 500
    try:
        r, m, _ = go(desks, "investigator", use(("query_evidence", {"about": "c8", "names": names})), look)
    finally:
        build.BIG_RESULT = old
    preview, found = [next(x for x in reversed(s) if isinstance(x, ToolMessage)).text for s in m.seen[1:3]]
    assert r.finished and "CLEC4C is not on this panel" in found
    assert "CLEC4C is not on this panel" not in preview or len(preview) < 4000


def test_an_explanation_that_names_the_call_reaches_the_investigator_without_the_name(desks):
    """The Study Auditor and the biologist may know the call. A cell type that is only suggested is an explanation, and stays."""
    d, later = desks("investigator"), queue.SimpleQueue()
    later.put("also consider this explanation: the Dendritic call rests on a neighbour")
    m = scripted(FINAL["investigator"])
    run_agent("investigator", d, briefs.investigation(d, "The pDC call of c8 rests on HLA-DRA in the cells beside it"),
              models(investigator=m), inbox=later)
    text = sent(m.seen[-1])
    assert "The [name withheld] call of c8 rests on HLA-DRA in the cells beside it" in text
    assert "the [name withheld] call rests on a neighbour" in text
    assert "Could it be a dendritic cell?" in briefs.investigation(d, "Could it be a dendritic cell?")


def test_the_supplied_label_never_reaches_the_investigator(desks):
    """Not in its brief, its evidence, its case, a test's summary or a refusal."""
    d = desks("investigator")
    d.case.explain("B cells", False, "x", [d.book.top_markers("c8", 1)[0].id], "investigator", "t")
    m = scripted(
        use(("query_evidence", {"about": "c8"}), ("query_evidence", {"about": "c8", "names": ["label@c8", "band@c8"]}),
            ("read_case", {}), ("read_case", {"cluster": "c6"})), FINAL["investigator"])
    r = run_agent("investigator", d, briefs.investigation(d), models(investigator=m))
    text = sent(m.seen[-1])
    assert r.finished and "hidden until the biologist asks" in text and "no access to others" in text
    from panoscope.agents.evidence import plain
    label = plain(d.book.builds["c8"].label.cell_type)
    for line in text.splitlines():
        assert not ("c8" in line and label.lower() in line.lower()), line


def test_the_challenger_sees_the_call_but_not_the_reasoning(desks):
    d = desks("challenger", hidden=())
    d.case.explain("Sure to be pDC", False, "I am certain of this", [d.book.top_markers("c8", 1)[0].id], "investigator", "t")
    d.case.append("open_question", "investigator", {"question": "secret doubt", "why_open": "x", "settled_by": "y"}, "t")
    m = scripted(use(("read_case", {})), FINAL["challenger"])
    run_agent("challenger", d, briefs.challenge(d), models(challenger=m))
    text = sent(m.seen[-1])
    assert "The supplied label for c8 is Dendritic" in text and "LILRA4 is a marker of c8" in text or "TCL1A" in text
    for private in ("Sure to be pDC", "I am certain", "secret doubt", "untested"):
        assert private not in text


def test_the_literature_reviewer_is_told_only_the_question(desks):
    d = desks("literature_reviewer")
    b = briefs.literature(d, "Do plasmacytoid dendritic cells carry TCL1A in breast tissue?")
    assert "c8" not in b and "LILRA4" not in b and "case" not in b.lower()


def test_a_run_changes_no_evidence(desks):
    d = desks("investigator")
    before = d.book.fingerprint
    go(desks, "investigator", use(("query_evidence", {"about": "c8"})))
    from panoscope.agents.evidence import Book
    assert Book(d.study).fingerprint == before


# ------------------------------------------------- history is only added to
class Bound:
    """Issues thinking blocks signed with what came before them, and checks every one it is
    sent back, as the API does: an edited earlier turn is a refused request."""

    def __init__(self, *script):
        self.script, self.n, self.refused, self.sent_back = list(script), 0, [], 0
        self.model = scripted(*[self.step] * len(script))

    @staticmethod
    def _mark(messages):
        def flat(m):
            c = m.content if isinstance(m.content, str) else [b for b in m.content if b.get("type") != "thinking"]
            return [m.type, c, [(t["name"], t["args"]) for t in getattr(m, "tool_calls", [])]]
        return json.dumps([flat(m) for m in messages], sort_keys=True, default=str)

    def step(self, messages):
        for i, m in enumerate(messages):
            for b in m.content if isinstance(m.content, list) else ():
                if b.get("type") == "thinking":
                    self.sent_back += 1
                    if b["signature"] != self._mark(messages[:i]):
                        self.refused.append(i)
        r = self.script[self.n]
        self.n += 1
        text = r.model_dump_json() if hasattr(r, "model_dump_json") and not isinstance(r, AIMessage) else r.content
        blocks = [{"type": "thinking", "thinking": "", "signature": self._mark(messages)}]
        return AIMessage(blocks + ([{"type": "text", "text": text}] if text else []), tool_calls=getattr(r, "tool_calls", []),
                         response_metadata={"model_provider": "anthropic", "model_name": "claude"})


def many(n):
    genes = ["LILRA4", "SPIB", "PLD4", "TCL1A", "IL3RA", "CLEC4C", "IRF7", "CD3E", "MS4A1", "EPCAM", "KRT8", "ERBB2",
             "CD4", "CD8A", "FOXP3", "KIT", "CPA3", "VWF", "PECAM1", "LYZ"]
    return [use(("query_evidence", {"about": "c8", "names": [g]})) for g in genes[:n]]


def test_no_earlier_turn_is_ever_edited(desks):
    b = Bound(*many(3), FINAL["challenger"], *many(5)[3:], FINAL["challenger"])
    tries = []
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=b.model),
                  review=lambda o: tries.append(1) or (["again"] if len(tries) == 1 else []))
    assert r.finished and b.sent_back > 10 and not b.refused


def test_a_long_history_is_replaced_from_entries_by_code(desks, monkeypatch):
    """No model writes the summary, no value moves, and the request stays valid afterwards."""
    from panoscope.agents import build
    monkeypatch.setattr(build, "LONG_HISTORY", 9_000)
    d = desks("investigator")
    top = d.book.top_markers("c8", 2)
    first = use(("propose_explanation", dict(name="mixed with c6", technical=True, explains="Two types.",
                                             evidence=[f.id for f in top])))
    b = Bound(first, *many(20), FINAL["investigator"])
    r = run_agent("investigator", d, "THE BRIEF", models(investigator=b.model))
    assert r.finished, (r.ended, r.steps[-1])
    last = sent(b.model.seen[-1])
    assert LONG_HISTORY > 9_000 and "Nothing was lost: this is what they stored" in last
    assert "e1 mixed with c6 (technical): untested. Two types." in last and "THE BRIEF" in last
    assert len(b.model.seen) == 22                         # no extra call was made to write a summary
    assert b.sent_back and not b.refused
    assert isinstance(b.model.seen[-1][0], SystemMessage) and isinstance(b.model.seen[-1][1], HumanMessage)
