"""Nothing that identifies a cell, a person or this machine reaches a model, and money has a limit."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from panoscope.agents import models as M
from panoscope.agents.evidence import Book
from panoscope.data.study import Study
from tests.agents.fakes import models, scripted, use

GUARD = M.Guard(names=frozenset({"PATIENT-0042", "sampleA"}), cell_ids=frozenset({"zz-cell-77"}))

FORBIDDEN = {
    "a cell ID": ["cell aaaaficg-1 is odd", "AAACCTGAGAAACCAT-1 looks odd", "look at zz-cell-77"],
    "a position": ["it sits at x=847.26", "found near (847.26, 326.19)", '{"x_centroid": 3}'],
    "a table of cells": ["1,c1,4\n2,c1,9\n4,c2,7", '1\t0.0\t2.0\n2\t1.0\t0.0\n3\t0.0\t0.0'],
    "a file path": ["see /Users/someone/data/x.csv", "in C:\\data\\x.csv", "from ~/lab/x"],
    "a key": ["sk-ant-api03-abcdefghijklmnop1234"],
    "a study, sample or patient name": ["PATIENT-0042 responded", "only in sampleA"],
}


@pytest.mark.req("CLAUDE-AG-01")
@pytest.mark.parametrize("kind,text", [(k, t) for k, ts in FORBIDDEN.items() for t in ts])
@pytest.mark.parametrize("wrap", [HumanMessage, lambda t: ToolMessage(t, tool_call_id="1"),
                                  lambda t: use(("query_evidence", {"about": t})),
                                  lambda t: HumanMessage([{"type": "text", "text": t}])],
                         ids=["human", "tool", "call", "blocks"])
def test_refused_wherever_it_hides(kind, text, wrap):
    fake = scripted("never reached")
    model, meter = models(investigator=fake).get("investigator", GUARD)
    with pytest.raises(M.BoundaryRefused, match=kind) as e:
        model.invoke([HumanMessage("hello"), wrap(text)])
    assert not fake.seen and meter.refused == [kind] and meter.calls == 0
    assert text not in str(e.value)


def test_a_samples_name_in_our_own_instructions_is_only_a_word_and_anything_else_there_is_refused():
    guard = M.Guard(names=frozenset({"Luminal"}))
    model, meter = models(investigator=scripted("fine")).get("investigator", guard)
    assert model.invoke([SystemMessage("Rule out luminal cells first."), HumanMessage("hello")]).text == "fine"
    with pytest.raises(M.BoundaryRefused, match="file path"):
        model.invoke([SystemMessage("See /Users/someone/x.csv"), HumanMessage("hello")])


def test_images_are_never_sent():
    model, _ = models(investigator=scripted("no")).get("investigator")
    with pytest.raises(M.BoundaryRefused, match="image"):
        model.invoke([HumanMessage([{"type": "image", "source": {}}])])


@pytest.mark.req("CLAUDE-AG-01")
def test_everything_the_book_says_may_be_sent():
    b = Book(Study.open("xenium_hbreast_sample1"))
    g = M.Guard.for_study(b.study)
    facts = [b.gene(x, u) for u in b.units for x in [*b.panel, "CLEC4C"]] + [f for u in b.units for f in b.programs(u)]
    facts += [b.band(u) for u in b.units] + [b.markers_of(t, u) for u in b.units for t in b.reference]
    assert not [f.text for f in facts if g.finds(f.text)]
    assert not g.finds("\n".join(f"[{f.id}] {f.text}" for f in facts[:300]))


def test_spending_stops_at_the_limit_and_survives_a_restart(tmp_path):
    path = tmp_path / "spend.jsonl"
    led = M.Ledger(path)
    led.set_limit(0.0005, "now")
    big = AIMessage("a", usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})
    model, meter = models(investigator=scripted(big, "b")).get("investigator", ledger=led)
    model.invoke("x")
    assert meter.usd == pytest.approx((100 * 4 + 10 * 20) / 1e6) and led.spent == pytest.approx(meter.usd)
    with pytest.raises(M.OverBudget):
        model.invoke("x")
    assert M.Ledger(path).spent == pytest.approx(led.spent) and M.Ledger(path).limit == 0.0005


def test_cached_input_is_cheaper():
    u = {"input_tokens": 1000, "output_tokens": 0, "input_token_details": {"cache_read": 900, "cache_creation": 100}}
    assert M.cost("claude-opus-5-6", u) == pytest.approx((100 * 5 + 900 * 0.2) / 1e6)
    assert M.cost("somebody-elses-model", u) is None


def test_keys(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert "no model key" in M.Models().why_not()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-oat01-x")
    assert "subscription" in M.Models().why_not()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-x")
    assert M.Models().why_not() == ""


@pytest.mark.req("ARCH-11-03")
def test_every_role_has_a_model_and_a_price():
    from pathlib import Path
    roles = {p.parent.name for p in Path(M.__file__).parent.glob("*/AGENT.md")}
    assert set(M.config()["roles"]) == roles
    assert {M.setting(r).model for r in roles} <= set(M.config()["prices"])
    assert M.setting("challenger").model != M.setting("investigator").model
