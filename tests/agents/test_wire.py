"""The real Anthropic client against a fake server: what would leave this machine."""
import json

import pytest

pytest.importorskip("langchain_anthropic")
httpx = pytest.importorskip("httpx2")

from panoscope.agents import models as M  # noqa: E402
from panoscope.agents.build import run_agent  # noqa: E402
from panoscope.agents.outputs import InvestigationEntries, Objections  # noqa: E402

THINK = {"type": "thinking", "thinking": "", "signature": "sig-1"}


def server(*replies):
    """Plays replies in order; keeps every request body."""
    got, left = [], list(replies)

    def handle(request):
        got.append((dict(request.headers), json.loads(request.content)))
        content, stop = left.pop(0)
        return httpx.Response(200, json={
            "id": f"msg_{len(got)}", "type": "message", "role": "assistant", "model": "x", "content": content,
            "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 20, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 0}})
    return got, httpx.MockTransport(handle)


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-test")

    def make(*replies):
        import anthropic
        got, transport = server(*replies)

        def client(role, s):
            m = M._make(role, s)
            m._client = anthropic.Anthropic(api_key="sk-ant-api03-test", http_client=httpx.Client(transport=transport), max_retries=0)
            return m
        return got, M.Models(client)
    return make


CALL = {"type": "tool_use", "id": "toolu_1", "name": "query_evidence", "input": {"about": "c8", "names": ["LILRA4"]}}


@pytest.mark.req("ARCH-11.2-02")
@pytest.mark.parametrize("role,final", [
    ("challenger", Objections(objections=[], no_material_objection=True)),
    ("investigator", InvestigationEntries(note="", finished=True))])
def test_the_request_that_would_be_sent(desks, wired, role, final):
    got, models = wired(([THINK, CALL], "tool_use"),
                        ([{**THINK, "signature": "sig-2"}, {"type": "text", "text": final.model_dump_json()}], "end_turn"))
    r = run_agent(role, desks(role, hidden=() if role == "challenger" else ("c8",)), "brief", models)
    assert r.finished and r.output == final, r.ended
    first, second = (b for _, b in got)

    # only settings the current models accept
    s = M.setting(role)
    assert first["model"] == s.model and first["max_tokens"] == s.max_tokens
    assert first["output_config"]["effort"] == s.effort
    assert not {"temperature", "top_p", "top_k"} & set(first)
    assert first.get("thinking", {"type": "adaptive"})["type"] == "adaptive"      # the only kind these models take
    assert first.get("tool_choice", {"type": "auto"})["type"] == "auto"
    assert first["messages"][-1]["role"] == "user" and second["messages"][-1]["role"] == "user"      # no prefill
    schema = first["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False and "maxItems" not in json.dumps(schema).replace("{maxItems", "")

    # the second request extends the first, and returns the model's turn as it came
    def bare(x):
        return json.loads(json.dumps(x), object_hook=lambda d: {k: v for k, v in d.items() if k != "cache_control"})
    assert bare(second["system"]) == bare(first["system"]) and bare(second["tools"]) == bare(first["tools"])
    def blocks(m):
        c = m["content"]
        return [{"type": "text", "text": c}] if isinstance(c, str) else c
    assert blocks(bare(second["messages"][0])) == blocks(bare(first["messages"][0]))
    turn = bare(second["messages"][1])["content"]
    assert turn[0] == THINK and {k: turn[1][k] for k in ("type", "id", "name", "input")} == CALL
    assert second["messages"][2]["content"][0]["type"] == "tool_result"

    # the stable part is cached, and what was used is counted
    assert "cache_control" in json.dumps([first["system"], first["tools"]])
    assert r.meter.tokens["cache_read"] == 2000 and r.meter.usd > 0
    assert not any("x-stainless-never" in h for h, _ in got)


def test_nothing_private_in_headers_or_body(desks, wired):
    final = Objections(objections=[], no_material_objection=True)
    got, models = wired(([{"type": "text", "text": final.model_dump_json()}], "end_turn"))
    d = desks("challenger", hidden=())
    from panoscope.agents import briefs
    run_agent("challenger", d, briefs.challenge(d), models)
    text = json.dumps(got[0][1]) + json.dumps({k: v for k, v in got[0][0].items() if k != "x-api-key"})
    import getpass
    for private in (d.study.id, getpass.getuser(), "/Users/", "sample1"):
        assert private not in text, private


def test_a_schema_failure_is_retried_as_a_failed_draft(desks, wired):
    final = Objections(objections=[], no_material_objection=True)
    ok = ([{"type": "text", "text": final.model_dump_json()}], "end_turn")
    got, models = wired(([{"type": "text", "text": '{"objections": ['}], "schema_enforcement_failed"), ok)
    r = run_agent("challenger", desks("challenger", hidden=()), "brief", models)
    assert r.finished and len(got) == 2 and r.sent_back == [["it is not in the required form"]]
