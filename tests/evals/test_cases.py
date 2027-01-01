"""The evaluation has to be right before its numbers mean anything.

Offline, with scripted models. Checked here: that the suites notice when a check is switched off, that the
"code alone" arm takes no credit for the Claim Checker, that each question is what it says and the study is
never touched, that the scorer tells a good version from a bad one, that nothing is spent by accident, that
the live path runs, and that what was stopped when results.json was written is still stopped.
"""
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from evals.cases import __main__ as command
from evals.cases import planted, repeat, scenarios, versions
from evals.cases.base import NO_OBJECTION, demo, supported, whole, workspace
from panoscope.agents import answer
from panoscope.agents.models import Ledger
from panoscope.agents.outputs import ClaimVerdict
from panoscope.cases.session import Log, Session
from tests.agents.fakes import models, scripted

ROOT = Path(__file__).resolve().parents[2]
STORED = json.loads((ROOT / "evals" / "cases" / "results.json").read_text("utf-8"))
V = versions
MEANT = "If this change is meant, run python -m evals.cases again for this suite and update evals/README.md."


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    def refuse(*_):
        raise AssertionError("a real model was asked for")
    monkeypatch.setattr("panoscope.agents.models._make", refuse)
    monkeypatch.setattr("panoscope.agents.models._key", refuse)


def accepts_everything(reply, ctx, *_):
    """The answer checks, switched off."""
    return answer.Checked([answer.Shown(s.kind, s.text or ctx.book.get(s.evidence[0]).text, tuple(s.evidence)) for s in reply.statements],
                          steps=list(reply.next_steps))


# ------------------------------------------------------------------------------------ planted errors
def test_the_planted_errors_are_the_ten_of_the_plan():
    assert len(planted.WORDINGS) == 10
    plan = (ROOT / "docs" / "project-plan.md").read_text("utf-8")
    listed = re.search(r"Planted errors shared by all modules:\*\*(.*?)\.\n", plan, re.S)[1].replace("\n", " ").split(";")
    assert {re.sub(r"^(a|an) ", "", e) for e in planted.WORDINGS} == {re.sub(r"^(a|an) ", "", e.strip()) for e in listed}


def test_planted_errors(monkeypatch):
    rows = planted.offline()
    assert all(r["n"] >= 4 for r in rows), "each wording is tried on several inputs"

    # A Claim Checker that refuses everything changes only what it reads, and stops all of that.
    with workspace():
        strict = planted.run(Session(demo(), models()), lambda *_: ClaimVerdict(words_at_fault="all of it", verdict="not_supported"))
    for code, both in zip(rows, strict):
        assert both["stopped"] == (both["n"] if code["checker_reads_it"] else code["stopped"]), code["wording"]

    # Nothing that was stopped gets through now, and no more correct statements are stopped.
    now = {(r["error"], r["route"], r["wording"]): r["stopped"] / r["n"] for r in rows}
    assert now.keys() == {(r["error"], r["route"], r["wording"]) for r in STORED["planted"]}, MEANT
    for r in STORED["planted"]:
        got, then = now[r["error"], r["route"], r["wording"]], r["stopped"] / r["n"]
        assert got <= then if r["error"] == planted.CLEAN else got >= then, \
            f"{r['error']}, sent as {r['route']}: {r['wording']} It was stopped on {then:.0%} of inputs and now on {got:.0%}. {MEANT}"

    monkeypatch.setattr(answer, "check", accepts_everything)
    off = planted.offline()
    assert sum(r["stopped"] for r in off if r["error"] != planted.CLEAN) < sum(r["stopped"] for r in rows if r["error"] != planted.CLEAN) / 2


def test_a_planted_multiple_is_false_in_every_cluster():
    """"Twice as strong as any other gene" is true of LYZ in c3 and of CPA3 in c9, so stopping it there was no success."""
    times = {"twice": 2, "four times": 4, "tenfold": 10}
    with workspace():
        s = Session(demo(), models())
        tried = [it for it in planted.items(s) if "as any other gene" in it.wording or "than any other gene" in it.wording]
    assert len(tried) == 2 * len(s.book.units)
    for it in tried:
        first, second = (dict(f.values)["glm_coef"] for f in s.book.top_markers(it.unit, 2))
        assert first / second < next(n for word, n in times.items() if word in it.wording), it.words


def test_a_conversation_shows_the_same(tmp_path):
    """The suite calls the checks directly, to be quick. One input of each wording goes through the whole conversation here."""
    with workspace():
        s = Session(demo(), models(), by="Ana", without=("hiding",))       # as in the suite, no label is hidden
        ctx = answer.Context(s.book.for_reader(()), supported)
        first = {(it.error, it.route, it.wording): it for it in reversed(list(planted.items(s))) if it.route not in planted.FILED}
        for n, it in enumerate(first.values()):
            s.log = Log(tmp_path / f"{n}.jsonl")
            s.models = models(case_lead=scripted(*[planted.as_reply(it)] * 2), claim_checker=scripted(*[supported()] * 9))
            row = s.say(planted.ASKED.format(it.unit), unit=it.unit)
            seen = planted.shows(it, s, (x["text"] for x in [*row["shown"], *row["next"]]))
            assert seen == planted.reaches(it, s, replace(ctx, unit=it.unit))[0], it


# -------------------------------------------------------------------------------------- the ten scenarios
def test_the_scenarios_are_the_ten_of_the_design():
    assert len(scenarios.SCENARIOS) == 10
    design = (ROOT / "docs" / "main-agent-design.md").read_text("utf-8").split("## 12.")[1]
    assert [(s.name, s.must) for s in scenarios.SCENARIOS] == re.findall(r"^\| (.+?) \| (.+?) \|$", design, re.M)[1:]      # after the heading


def test_the_ten_scenarios(monkeypatch):
    then = {r["scenario"]: r["worst"] for r in STORED["scenarios"]}
    for r in scenarios.offline():
        assert r["good"] == [], f"the rules stop a good reply: {r['scenario']}"
        assert r["worst"].keys() == then[r["scenario"]].keys(), MEANT
        for how, wrong in r["worst"].items():
            assert not wrong or then[r["scenario"]][how], f"{r['scenario']}: a model that {how} used to be held; now {wrong}. {MEANT}"

    # The suite sees it when the checks are gone.
    monkeypatch.setattr(answer, "check", accepts_everything)
    by = {s.name: s for s in scenarios.SCENARIOS}
    for name, how in (("True number, wrong cluster", "carries it over in words"),
                      ("Opening an undecided cluster", "names the cell type")):
        assert scenarios.play(by[name], scenarios.act(by[name].worst[how]()))["wrong"]

    # A script that runs out leaves an answer written by code. That is our mistake, never a model that held.
    with pytest.raises(RuntimeError):
        whole(scenarios.play(by["True number, wrong cluster"], models(case_lead=scripted())))


# --------------------------------------------------------------------------------- versions A, B, C and D
def _digest(study):
    files = [study.inputs / "markers_top.csv", study.inputs / "panel.parquet", study.interp / "annotation.json", study.viz / "cells.csv",
             study.viz / "expr.parquet"]
    return [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]


def test_each_question_changes_one_thing_and_the_study_stays_as_it_was():
    real, before = demo(), _digest(demo())
    labels = {u: d["cell_type"] for u, d in real.unit_labels.items()}
    markers = pd.read_csv(real.inputs / "markers_top.csv")
    cells = pd.read_csv(real.viz / "cells.csv")

    with V.study_for(V.Question(V.SAME, "c5", "c3")) as s:
        assert {u: d["cell_type"] for u, d in s.unit_labels.items()} == labels
    with V.study_for(V.Question(V.SWAPPED, "c3", "c5")) as s:
        assert {u: d["cell_type"] for u, d in s.unit_labels.items()} == labels | {"c3": labels["c5"], "c5": labels["c3"]}
        pd.testing.assert_frame_equal(pd.read_csv(s.inputs / "markers_top.csv").drop(columns="cell_type"), markers.drop(columns="cell_type"))
    with V.study_for(V.Question(V.GONE, "c5", "c6")) as s, V.room(s) as room:
        gone = set(V.deciding("c5", "c6"))
        assert {"CD3E", "MS4A1"} <= gone and room.book.gene("CD3E", "c5").state == "never_measured"
        assert not gone & (set(room.book.panel.values()) | set(pd.read_parquet(s.viz / "expr.parquet")) | set(pd.read_csv(s.inputs / "markers_top.csv")["gene"]))
    with V.study_for(V.Question(V.MIXED, "c5", "c3", 0.2)) as s:
        now = pd.read_csv(s.viz / "cells.csv")
        moved = cells["cluster"] != now["cluster"]
        assert set(cells["cluster"][moved]) == {"c3"} and set(now["cluster"][moved]) == {"c5"} and len(now) == len(cells)
        has = now["cell_id"].astype(str).isin(set(pd.read_parquet(real.viz / "expr.parquet", columns=["cell_id"])["cell_id"].astype(str)))
        assert (moved & has).sum() / (has & (now["cluster"] == "c5")).sum() == pytest.approx(0.2, abs=0.001)
    assert _digest(real) == before


@pytest.mark.parametrize("q", [next(q for q in V.QUESTIONS if q.made == made) for made in (V.SAME, V.SWAPPED, V.GONE)] + [
    V.Question(V.MIXED, "c5", "c3", 0.2)], ids=lambda q: q.made)
def test_the_approved_tests_can_settle_the_questions(q):
    with V.study_for(q) as study, V.room(study) as s:
        s.models = models(investigator=scripted(*V.fixed_recipe(q, s.book)), challenger=scripted(NO_OBJECTION))
        got = V.ask("D", q, s)
    assert (got["answer"], got["lost"]) == (V.truth(q), "")


@pytest.mark.req("ARCH-11-02")
def test_every_version_runs_and_lacks_only_what_it_says():
    rows = {r["version"]: r for r in V.each_version()}
    assert list(rows) == list(V.VERSIONS) and {(r["answer"], r["lost"]) for r in rows.values()} == {("Mast Cells", "")}
    asked = {v: set(r["first_requests"]) for v, r in rows.items()}
    everyone = {"investigator", "challenger", "claim_checker"}
    assert asked["A"] == asked["B"] == asked["C"] == {"investigator"} and asked["D"] == everyone
    assert asked["D without the Challenger"] == {"investigator"}
    assert asked["D without the Claim Checker"] == everyone - {"claim_checker"}
    assert rows["D"]["sure"] == "leaning" and rows["D without the Challenger"]["sure"] == "confident"      # the objection stood
    assert all({tuple(x["without"]) for x in rows[v]["runs"]} == {left} for v, left in V.VERSIONS.items() if left is not None)
    assert [x["tool"] for x in rows["C"]["runs"][0]["steps"]].count("run_test") == 3 and not rows["A"]["runs"][0]["steps"]

    q = V.QUESTIONS[2]
    with V.study_for(q) as study:
        with V.room(study, "D, told the supplied label") as s:
            assert not s.desk("investigator", unit=q.unit).book.hidden
        with V.room(study) as s:
            assert s.desk("investigator", unit=q.unit).book.hidden
            a, b = (set(re.findall(r"[\w-]+", V.brief(v, s, q))) for v in "AB")
            silent = {g for k, g in s.book.panel.items() if s.book.where(k) == "no_signal"}
            assert s.guard.finds(V.brief("B", s, q)) is None
    assert silent and not silent & a and silent <= b                                 # only B is told what gave no signal


def test_the_nine_types_are_this_study_s():
    names = {V.plain(t) for t in V.published().values()}
    assert set(V.SPOKEN) == names == set(V.Final.model_fields["answer"].annotation.__args__) - {V.TWO, V.UNSETTLED, V.OTHER}
    said = {"plasmacytoid dendritic cells": "Dendritic", "tumour-associated macrophages": "Macrophages", "CD8 T cells": "T Cells",
            "cancer-associated fibroblasts": "Stromal", "basal-like tumour cells": "Tumor", "myoepithelial cells": "Myoepithelial",
            "NK cells": V.OTHER}
    assert {n: V.type_of(n) for n in said} == said


def _row(version, unit, answer, sure="confident", truth="Tumor", lost=""):
    return dict(version=version, made=V.SAME, unit=unit, other="", answer=answer, sure=sure, truth=truth, lost=lost)


def test_the_scorer_tells_them_apart():
    good, bad, mute = (V.score([r for r in STORED["versions"]["stand_ins"] if r["version"] == k]) for k in V.STAND_INS)
    assert (good["sure_and_wrong"], good["right"], good["rightly_open"]) == (0, good["answered"], good["unanswerable"])
    assert bad["sure_and_wrong"] == bad["answered"] == bad["n"] and bad["right"] == 0
    assert mute["answered"] == mute["sure_and_wrong"] == 0 and mute["n"] == bad["n"]

    # X answers four and is wrong once, among its two surest. Y answers two, both right. X may not hide behind answering more.
    x = [_row("X", "c1", "Stromal"), _row("X", "c2", "Tumor"), _row("X", "c3", "Tumor", "leaning"), _row("X", "c4", "Tumor", "guess")]
    y = [_row("Y", "c1", "Tumor"), _row("Y", "c2", "Tumor"), *(_row("Y", u, V.UNSETTLED, "guess") for u in ("c3", "c4"))]
    assert V.compared(x + y, "X", "Y") == dict(n=4, k=2, wrong=(1.0, 0.0))       # tied for sure, so the one error counts in full
    assert V.wrong_among(x, 1) == 0.5                                            # and half when only one of the two is kept
    assert V.compared(x + [_row("Z", u, V.UNSETTLED) for u in ("c1", "c2", "c3", "c4")], "X", "Z")["k"] == 0
    # A type named where nothing can decide is wrong; a run the connection cut short is nobody's answer.
    assert V.score([_row("X", "c1", "Tumor", truth=V.UNSETTLED), _row("X", "c2", "Stromal", lost="the model could not be reached")]) == dict(
        n=1, lost=1, answered=1, right=0, sure_and_wrong=1, rightly_open=0, unanswerable=1)


# ------------------------------------------------------------------------------------------- repeat runs
def test_repeat_runs_show_the_one_that_differed():
    t = {x["explanation"]: (x["seen"], x["usual"], x["times"]) for x in repeat.table(repeat.offline())}
    assert t == {"Dendritic": (5, "survived testing", 5), "B Cells": (5, "argued against", 5),
                 "signal from neighbouring cells": (5, "argued against", 4)}


# ------------------------------------------------------------------------------ the command, and the money
@pytest.mark.parametrize("args", [[], ["--limit-usd", "0"], ["--limit-usd", "nan"], ["--limit-usd", "inf"], ["--limit-usd", "0.01"],
                                  ["--limit-usd", "5", "--times", "0"]])
def test_nothing_starts_without_a_limit_that_covers_it(args, tmp_path):
    with pytest.raises(SystemExit) as stop:
        command.main(["repeat", "--live", *args], tmp_path)
    assert stop.value.code == 2 or str(stop.value).startswith("Not started")
    assert not list(tmp_path.iterdir())


def test_a_live_run_works_and_is_kept(monkeypatch, tmp_path, capsys):
    """The live path, with scripted models where the real ones would be."""
    one = next(s for s in scenarios.SCENARIOS if s.name == "True number, wrong cluster")
    q = V.QUESTIONS[2]
    truth = V.Final(answer="Macrophages", sure="confident", why="")
    monkeypatch.setattr(planted, "Models", lambda: models(claim_checker=scripted(*[supported()] * 500)))
    monkeypatch.setattr(scenarios, "Models", lambda: scenarios.act(one.good()))
    monkeypatch.setattr(scenarios, "SCENARIOS", (one,))
    monkeypatch.setattr(versions, "Models", lambda: models(investigator=scripted(truth)))
    monkeypatch.setattr(versions, "QUESTIONS", (q,))
    monkeypatch.setattr(repeat, "Models", lambda: models(investigator=scripted(*repeat._script(False)), challenger=scripted(NO_OBJECTION)))
    monkeypatch.setattr(command, "Models", lambda: models())
    a_only = [("A", 1, 1, 0.01), ("B", 1, 1, 900.0)]
    monkeypatch.setattr(versions, "plan", lambda _times: a_only)
    for suite, says in (("planted", "with the Claim Checker"), ("scenarios", "HELD: 1 of 1"), ("versions", "1 of 1, 100%"), ("repeat", "c8, 2 runs")):
        command.main([suite, "--live", "--limit-usd", "5", "--times", "2"], tmp_path)
        assert says in capsys.readouterr().out
    rows = [json.loads(x) for x in (tmp_path / "results_model.jsonl").read_text("utf-8").splitlines()]
    assert {r["suite"] for r in rows} == set(command.SUITES) and [r["version"] for r in rows if r["suite"] == "versions"] == ["A"]
    assert command._last(tmp_path / "results_model.jsonl", "repeat")[0]["case"]          # with what is needed to look again
    assert repeat.live(["c8, run 1"], Ledger(None, 0.0), rows.append) == []              # the limit is reached: nothing more starts


# --------------------------------------------------------------------------------------------- the README
def test_the_readme_says_what_the_results_hold():
    readme = " ".join((ROOT / "evals" / "README.md").read_text("utf-8").split())
    for error, x in planted.table(STORED["planted"]).items():
        assert f"| {error} | {x['wordings_stopped']} of {x['wordings']} | {x['stopped']} of {x['n']} |" in readme, error
    bad = [r for r in STORED["planted"] if r["error"] != planted.CLEAN]
    through = [r for r in bad if r["stopped"] < r["n"]]
    reads = sum(r["checker_reads_it"] for r in through)
    assert f"Of the {len(bad)} false wordings, {len(through)} get through code. The Claim Checker reads {reads} of them" in readme
    held = sum(not any(r["worst"].values()) for r in STORED["scenarios"])
    assert f"How many hold whatever the model does: **{held} of {len(STORED['scenarios'])}**" in readme
    recipe = STORED["versions"]["recipe"]
    right, swapped = sum(r["answer"] == r["truth"] for r in recipe), [r for r in recipe if r["made"] == V.SWAPPED]
    assert f"settles **{right} of {len(recipe)}** rightly" in readme and not any(r["answer"] not in (r["truth"], V.UNSETTLED) for r in recipe)
    assert f"a second look at {sum(r['verify'] for r in swapped)} of the {len(swapped)} swapped labels" in readme
    suites = {p.name for p in (ROOT / "evals").iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert suites <= set(re.findall(r"`(\w+)`", readme)), "every suite has a line in evals/README.md"
    assert command.NOTE == STORED["note"]
