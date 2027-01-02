"""The loop around every agent: limits, repeats, repairs, steering, failures. No model is called."""
import threading

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from panoscope.agents.build import run_agent
from panoscope.agents.outputs import InvestigationEntries, Objection, Objections
from panoscope.agents.registry import SKILLS, skill_text
from tests.agents.fakes import models, scripted, sent, use

NONE = Objections(objections=[], no_material_objection=True)
DONE = InvestigationEntries(note="", finished=True)


def ask(gene):
    return use(("query_evidence", {"about": "c8", "names": [gene]}))


def test_a_plain_agent_uses_tools_and_finishes(desks):
    m = scripted(ask("LILRA4"), NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.finished and r.output == NONE
    assert m.tools[0] == ["propose_test", "query_evidence", "read_case"]
    assert "[LILRA4@c8] LILRA4 is a marker of c8" in sent(m.seen[1])
    rec = r.record()
    assert [s["tool"] for s in rec["steps"]] == ["query_evidence"] and rec["calls"] == 2 and rec["usd"] > 0
    assert rec["skills"]["names"] == ["how-calls-go-wrong", "marker-analysis"]


@pytest.mark.req("CLAUDE-ST-02")
@pytest.mark.parametrize("analysis, methods", [("marker-analysis", ["markers-jazzpanda"]), ("gene-set-analysis", ["genesets-jazzpanda"])])
def test_an_agent_is_sent_the_skills_of_its_own_analysis(desks, analysis, methods):
    m = scripted(DONE)
    r = run_agent("investigator", desks("investigator", hidden=(), analysis=analysis), "brief", models(investigator=m))
    assert r.record()["skills"]["names"][-2:] == [analysis, *methods]
    said = sent(m.seen[0])
    assert all(skill_text((SKILLS / analysis / p,)) in said for p in ("", *methods))


def test_a_failed_draft_goes_back_once_and_may_use_tools_again(desks):
    seen = []
    def review(o):
        seen.append(o)
        return ["cite the measurement"] if len(seen) == 1 else []
    m = scripted(NONE, ask("LILRA4"), NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m), review=review)
    assert r.finished and r.sent_back == [["cite the measurement"]]
    assert "nobody has seen it" in sent(m.seen[1]) and "cite the measurement" in sent(m.seen[1])


def test_two_failed_drafts_end_it(desks):
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=scripted(NONE, NONE)),
                  review=lambda o: ["no"])
    assert r.ended == "its answer failed the checks twice" and r.output is None


@pytest.mark.parametrize("bad", ["not json", '{"objections": 3}', Objections.model_construct(
    objections=[Objection(kind="rival", text="x", evidence=["a"], settled_by="", withdraw_if="", matters="some")] * 4,
    no_material_objection=False)], ids=["prose", "wrong type", "too many"])
def test_a_malformed_answer_is_a_failed_draft(desks, bad):
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=scripted(bad, NONE)))
    assert r.finished and r.sent_back == [["it is not in the required form"]]


def test_asking_the_same_thing_again_gets_the_stored_answer_and_then_ends(desks):
    m = scripted(*[ask("LILRA4") for _ in range(5)])
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.ended == "it kept repeating the same step" and len(m.seen) == 3
    assert "You already asked this" in sent(m.seen[2])


def test_the_step_limit_asks_for_an_answer_from_what_there_is(desks):
    genes = ["LILRA4", "SPIB", "PLD4", "TCL1A", "IL3RA", "CLEC4C", "IRF7", "CD3E", "MS4A1", "EPCAM"]
    m = scripted(*map(ask, genes[:7]), NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.finished and "steps for this run are used up" in sent(m.seen[-1])
    m = scripted(*map(ask, genes))
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.ended == "it used all its steps"
    at_once = AIMessage("", tool_calls=[c for g in genes for c in ask(g).tool_calls])          # all before it could read a refusal
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=scripted(at_once, NONE)))
    assert r.finished


def test_a_prediction_and_its_test_in_one_message_run_in_order(desks):
    d = desks("investigator")
    top = [f.id for f in d.book.top_markers("c8", 2)]
    test = {"test": "panel_capability", "settings": {"gene": "CLEC4C"}}
    m = scripted(
        use(("propose_explanation", dict(name="B cells", technical=False, explains="x", evidence=top)),
            ("propose_explanation", dict(name="mixed", technical=True, explains="x", evidence=top)),
            ("state_prediction", dict(explanation="e1", expects="supports", **test)),
            ("state_prediction", dict(explanation="e2", expects="argues_against", **test)),
            ("run_test", test)),
        use(("request_finish", {})), DONE)
    r = run_agent("investigator", d, "brief", models(investigator=m))
    assert r.finished, (r.ended, r.steps)
    assert [e.kind for e in d.case.entries] == ["opened", "explanation", "explanation", "prediction", "prediction", "test"]
    assert not any(s["refused"] for s in r.steps) and d.may_finish


def test_a_broken_tool_is_tried_twice_and_is_never_a_result(desks, monkeypatch):
    d, n = desks("challenger", hidden=()), []
    def broken(*a, **k):
        n.append(1)
        raise OSError("/Users/someone/secret.csv")
    monkeypatch.setattr(type(d.book), "gene", broken)
    m = scripted(ask("LILRA4"), NONE)
    r = run_agent("challenger", d, "brief", models(challenger=m))
    assert r.finished and len(n) == 2
    assert "could not run (OSError). That is not a result" in sent(m.seen[1]) and "secret" not in sent(m.seen[1])


def test_a_result_that_may_not_be_sent_is_withheld_and_the_run_goes_on(desks, monkeypatch):
    from panoscope.agents.tools import reading
    monkeypatch.setattr(reading, "lines", lambda facts: "1,c1,4\n2,c1,9\n4,c2,7")
    m = scripted(ask("LILRA4"), NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.finished and "[left out: a table of cells]" in sent(m.seen[1]) and "2,c1,9" not in sent(m.seen[1])


def test_what_a_person_types_is_cleaned_before_it_is_sent(desks):
    import queue
    box = queue.SimpleQueue()
    box.put("Look at c6 too. The file is /Users/ana/cells.csv.")
    m = scripted(NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "Is c8 right? It sits at (847.26, 326.19).", models(challenger=m), inbox=box)
    got = sent(m.seen[0])
    assert r.finished and "Is c8 right? [left out: a position]" in got and "Look at c6 too. [left out: a file path]" in got


def test_the_biologist_can_redirect_or_stop_a_run(desks):
    import queue
    box, stop = queue.SimpleQueue(), threading.Event()
    def step(_msgs):
        box.put("check bleed first")
        return ask("LILRA4")
    def then(_msgs):
        stop.set()
        return ask("SPIB")
    m = scripted(step, then, NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m), stop=stop, inbox=box)
    assert "The biologist says, while you work: check bleed first" in sent(m.seen[1])
    assert r.ended == "stopped by the biologist" and len(m.seen) == 2 and len(r.steps) == 2


def _refusal(name: str, status: int, words: str) -> Exception:
    return type(name, (Exception,), {"status_code": status})(words)


@pytest.mark.parametrize("reply,ended", [
    (RuntimeError("503"), "the model could not be reached (RuntimeError)"),
    (_refusal("AuthenticationError", 401, "invalid x-api-key"), "the model key was refused (AuthenticationError)"),
    (_refusal("BadRequestError", 400, "Your credit balance is too low to access the Anthropic API."),
     "the account behind the model key has no credit left (BadRequestError)"),
    (_refusal("BadRequestError", 400, "tools.0: unknown field"), "the provider refused the request (BadRequestError)"),
    (_refusal("RateLimitError", 429, "slow down"), "the provider's limit was reached, so try again in a few minutes (RateLimitError)"),
    (_refusal("OverloadedError", 529, "Overloaded"), "the provider is overloaded or down, so try again in a few minutes (OverloadedError)"),
    (AIMessage("", response_metadata={"stop_reason": "refusal"}), "the model declined to answer"),
    (AIMessage("", tool_calls=[{"name": "query_evidence", "args": {"about": "c"}, "id": "1"}],
               response_metadata={"stop_reason": "max_tokens"}), "the answer was cut off")])
def test_every_failure_has_an_honest_ending(desks, reply, ended):
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=scripted(reply)))
    assert r.ended == ended and r.output is None and not r.steps
    assert r.record()["provider_said"] == (str(reply) if hasattr(reply, "status_code") else "")      # to be found when it is needed


def test_out_of_time(desks, monkeypatch):
    from panoscope.agents.harness import Run
    monkeypatch.setattr(Run, "left", property(lambda self: -1.0))
    m = scripted(NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    assert r.ended == "out of time" and not m.seen


def test_a_tool_message_always_answers_its_call(desks):
    m = scripted(use(("query_evidence", {"about": "c8"}), ("no_such_tool", {}), ("query_evidence", {"about": "c99"})), NONE)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models(challenger=m))
    answers = [x for x in m.seen[1] if isinstance(x, ToolMessage)]
    assert r.finished and len(answers) == 3
    assert "no cluster 'c99'" in answers[2].text


def test_the_design_document_prints_the_instructions_the_agents_are_really_given():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    said = (root / "docs/agent-specs.md").read_text("utf-8")
    for f in [root / "panoscope/agents/RULES.md", *(root / "panoscope/agents").glob("*/AGENT.md")]:
        assert f"```markdown\n{f.read_text('utf-8').strip()}\n```" in said, f"docs/agent-specs.md does not print {f} as it is"
