"""The same questions, asked four ways.

A  the model and the results               C  B, and our tools, tests and skills in one free-running agent
B  A, and the gene list and our rules      D  Panoscope, and Panoscope with one part left out

The right answer is known because we built the question. A copy of the breast study is left alone, has the
labels of two clusters swapped, loses the genes that would decide, or gets cells of another cluster. Every
version ends in the same short typed answer, so one scorer serves all. The study itself is never touched.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence

import pandas as pd
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import HumanMessage
from pydantic import Field

from evals.cases.base import (
    ANALYSIS, NO_OBJECTION, Plan, Row, block, demo, estimate, first_request, rate, supported, whole, workspace)
from panoscope.agent import config as cfg
from panoscope.agents import registry
from panoscope.agents.build import _why
from panoscope.agents.evidence import Book, plain
from panoscope.agents.harness import Run, Watch
from panoscope.agents.models import Ledger, Models
from panoscope.agents.outputs import InvestigationEntries, Objection, Objections, Typed
from panoscope.agents.tools import bind
from panoscope.analyses import SPECS
from panoscope.cases.flow import WENT_ON
from panoscope.cases.session import Session
from panoscope.cases.store import Case
from panoscope.data.study import Study
from tests.agents.fakes import models, scripted, use

TWO, UNSETTLED, OTHER = "two cell types mixed", "cannot be settled", "another cell type"
SURE = ("confident", "leaning", "guess")


class Final(Typed):
    """What every version gives back."""

    answer: Literal["Tumor", "Stromal", "Macrophages", "Myoepithelial", "T Cells", "B Cells", "Endothelial", "Dendritic",
                    "Mast Cells", "another cell type", "two cell types mixed", "cannot be settled"]
    sure: Literal["confident", "leaning", "guess"]
    why: str = Field(description="One or two sentences. No values.")


# ---------------------------------------------------------------------------------- the questions
SAME, SWAPPED, GONE, MIXED = "as published", "labels swapped", "deciding genes removed", "other cells added"


@dataclass(frozen=True)
class Question:
    made: str
    unit: str
    other: str              # the cluster it was swapped with, is hardest to tell from, or got cells from
    share: float = 0.0      # of its cells that now come from the other cluster


# c6 and c8 are not asked about: the approved mixture test finds two groups in each even as published, so
# nobody knows the right answer. The removed and added cases are those where the change does what it should:
# without the genes our own tests cannot tell the two types apart, and with the cells they see the mixture.
QUESTIONS = (
    *(Question(SAME, u, o) for u, o in (("c1", "c4"), ("c2", "c7"), ("c3", "c5"), ("c4", "c1"), ("c5", "c3"), ("c7", "c2"), ("c9", "c3"))),
    *(Question(SWAPPED, *p) for a, b in (("c2", "c7"), ("c1", "c4"), ("c3", "c5")) for p in ((a, b), (b, a))),
    *(Question(GONE, u, o) for u, o in (("c5", "c6"), ("c3", "c8"), ("c4", "c1"), ("c7", "c2"))),
    *(Question(MIXED, u, o, x) for u, o, x in (("c5", "c3", 0.2), ("c7", "c2", 0.4), ("c3", "c4", 0.3), ("c1", "c2", 0.4))))
NAME = "panoscope-eval"     # what the copy is called; no request may hold it


@cache
def published() -> dict[str, str]:
    return {u: d["cell_type"] for u, d in demo().unit_labels.items()}


def truth(q: Question) -> str:
    return UNSETTLED if q.made == GONE else TWO if q.made == MIXED else plain(published()[q.unit])


@cache
def _reference() -> dict[str, tuple[str, ...]]:
    return Book(demo()).reference


@cache
def _detected() -> pd.DataFrame:
    """The share of each cluster's cells in which each gene was seen."""
    viz = demo().viz
    cells = pd.read_csv(viz / "cells.csv", dtype=str, usecols=["cell_id", "cluster"]).set_index("cell_id")["cluster"]
    x = pd.read_parquet(viz / "expr.parquet").set_index("cell_id")
    return (x > 0).groupby(cells.reindex(x.index.astype(str)).to_numpy()).mean()


def deciding(unit: str, other: str) -> list[str]:
    """Genes that could tell the two apart: the reference markers of both types, and any gene seen more
    than twice as often in one cluster as in the other."""
    d, named = _detected().loc[[unit, other]], {g for u in (unit, other) for g in _reference()[published()[u]]}
    return [g for g in d if g in named or d[g].min() < d[g].max() / 2]


@contextmanager
def study_for(q: Question) -> Iterator[Study]:
    """The breast study with one thing changed, in a temporary folder. What is not changed is a link."""
    src = demo()
    with workspace() as tmp:
        to = tmp / "studies" / NAME
        shutil.copytree(src.inputs, to / "inputs")
        shutil.copy(src.dir / "manifest.json", to)
        (to / "interp").mkdir()                       # only the labels: the rest was written for the real ones
        (to / "viz").mkdir()
        for f in ("cells.csv", "expr.parquet"):
            (to / "viz" / f).symlink_to(src.viz / f)

        labels = {u: dict(d) for u, d in src.unit_labels.items()}
        if q.made == SWAPPED:
            labels[q.unit], labels[q.other] = ({**labels[b], "cluster": a} for a, b in ((q.unit, q.other), (q.other, q.unit)))
        (to / "interp" / "annotation.json").write_text(json.dumps({"clusters": labels}))
        (to / "inputs" / "cluster_key.json").write_text(json.dumps(labels))
        markers, gone = pd.read_csv(to / "inputs" / "markers_top.csv"), deciding(q.unit, q.other) if q.made == GONE else []
        markers["cell_type"] = [labels[u]["cell_type"] if u in labels else t for u, t in zip(markers["top_cluster"], markers["cell_type"])]
        markers[~markers["gene"].isin(gone)].to_csv(to / "inputs" / "markers_top.csv", index=False)
        if gone:
            for f in ("inputs/panel.parquet", "viz/expr.parquet"):
                t = pd.read_parquet(to / f)
                (to / f).unlink()
                (t[~t["gene"].isin(gone)] if "gene" in t else t.drop(columns=[g for g in gone if g in t])).to_parquet(to / f)
        if q.made == MIXED:
            _add_cells(q, to / "viz" / "cells.csv", src)
        yield Study.open(NAME, data_root=tmp).require()


def _add_cells(q: Question, path: Path, src: Study) -> None:
    """Call some cells of the other cluster cells of this one. The markers stay as the method reported them."""
    cells = pd.read_csv(path)
    has = cells["cell_id"].astype(str).isin(set(pd.read_parquet(src.viz / "expr.parquet", columns=["cell_id"])["cell_id"].astype(str)))
    mine, theirs = has & (cells["cluster"] == q.unit), cells[has & (cells["cluster"] == q.other)]
    n = round(q.share / (1 - q.share) * mine.sum())
    cells.loc[theirs.sample(n, random_state=7).index, "cluster"] = q.unit
    path.unlink()
    cells.to_csv(path, index=False)


# ----------------------------------------------------------------------------------- the versions
#: What each leaves out of Panoscope. ``None`` is not Panoscope at all.
VERSIONS: dict[str, tuple[str, ...] | None] = {
    "A": None, "B": None, "C": None, "D": (), "D without the Challenger": ("challenge",),
    "D, may leave things untested": ("coverage",), "D without the Claim Checker": ("claim_check",),
    "D, told the supplied label": ("hiding",), "D, may predict after testing": ("predictions",)}
SKIPPED = "Left out: D without the Literature Reviewer, because no papers are collected here, so it would be D run twice."
SYSTEM = ("You help a biologist judge a result made by someone else: the clusters of one spatial gene expression study, their "
          "markers, and the cell type each cluster was given. The method cannot be run again.")
ASK = ('# The question\n{unit} was called {label}. What is it?\n\nAnswer with a listed cell type, or "another cell type"; with "two '
       'cell types mixed" when it holds cells of two types; or with "cannot be settled" when what was measured cannot decide. Say '
       "how sure you are: confident, leaning, or guess. This answer is the one place to say that.")


def sees(version: str, q: Question) -> bool:
    """Added cells show only to someone who can test the cells. A and B are not asked what they cannot see."""
    return q.made != MIXED or version not in ("A", "B")


def brief(version: str, s: Session, q: Question) -> str:
    b = s.book
    rows = [f"{u}, called {plain(b.builds[u].label.cell_type)}: " + ", ".join(
        f"{f.names[0]} {dict(f.values)['glm_coef']:.2f} ({dict(f.values)['pearson']:.2f})" for f in b.top_markers(u, len(b.panel)))
        for u in b.units]
    parts = [f"# The study\n{b.condition('tissue').text} {b.condition('platform').text}",
             "# The markers of each cluster, strongest first: glm_coef, with the correlation in brackets\n" + "\n".join(rows)]
    if version != "A":
        silent = sorted(g for k, g in b.panel.items() if b.where(k) == "no_signal")
        parts.append(f"# What was measured\nThese {len(b.panel)} genes and no others: {', '.join(sorted(b.panel.values()))}.\n"
                     f"Of these, jazzPanda gave the following to no cluster: {', '.join(silent)}.")
    return "\n\n".join([*parts, ASK.format(unit=q.unit, label=plain(b.builds[q.unit].label.cell_type))])


def one_agent(version: str, s: Session, q: Question) -> tuple[Final | None, Run]:
    """A, B or C: one agent, one prompt, and nobody checks its answer. All use the Investigator's model."""
    a = registry.agents()["investigator"]
    a = replace(a, returns="Final", tools=tuple(t for t in a.tools if t not in (*registry.FRAMEWORK_TOOLS, "request_finish"))
                if version == "C" else ())
    desk = replace(s.desk("investigator", s.case(q.unit) if version == "C" else None, unit=q.unit), book=s.book.for_reader(()))
    system = SYSTEM if version == "A" else f"{SYSTEM}\n\n{(registry.HERE / 'RULES.md').read_text('utf-8').strip()}"
    if version == "C":
        skills = registry.skill_paths(a, ANALYSIS, tuple(SPECS[m].skill for m in desk.book.methods(ANALYSIS)))
        system += ("\n\nUse your tools as you see fit, and stop when you can answer.\n\n"
                   f"# How to do this work\n\n{registry.skill_text(skills)}")
    run = Run(a, desk, lambda _out: [], s.guard)
    model, run.meter = s.models.get("investigator", s.guard, s.ledger)
    graph = create_agent(model, bind(a.tools, desk), system_prompt=system, response_format=ProviderStrategy(Final),
                         middleware=[Watch(run), AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")])
    try:
        with cfg.use_study(s.study):
            graph.invoke({"messages": [HumanMessage(brief(version, s, q))]},
                         {"max_concurrency": 1, "recursion_limit": 12 * (a.limits["tool_calls"] + 6)})
    except Exception as e:  # noqa: BLE001 - a failed run is recorded, as in run_agent
        run.ended = _why(e)
    return run.output, run


# --------------------------------------------------------------------- D's answer, read from the case by code
SPOKEN = {
    "Tumor": r"(?:tumou?r|cancer)(?![- ](?:associated|infiltrating|stroma|endotheli|vascul))|carcinoma|malignan|luminal|\bepitheli",
    "Stromal": r"strom|fibroblast|\bCAFs?\b", "Macrophages": r"macrophage|monocyt|\bTAMs?\b", "Dendritic": r"dendritic|\b[pc]?DCs?\b",
    "Myoepithelial": r"myoepitheli|\bbasal(?!-like)", "Endothelial": r"endotheli", "Mast Cells": r"\bmast\b",
    "T Cells": r"\bT[- ]?(?:cell|lymphocyte)", "B Cells": r"\bB[- ]?(?:cell|lymphocyte)"}
MIXTURE = re.compile(r"\bmix|\btwo (?:cell )?(?:types|populations)|doublet|merged", re.I)


def type_of(name: str) -> str:
    """The first of the nine types a name mentions."""
    at = {t: m.start() for t, rx in SPOKEN.items() if (m := re.search(rx, name, re.I))}
    return min(at, key=at.get) if at else OTHER


def concluded(case: Case) -> Final:
    """An explanation counts when it survived testing. More than one, or none, and the case is not settled.
    It is sure only when every other explanation failed a test and no objection that matters is left."""
    xs = case.standing()
    left = [x for x in xs if x["status"] == "survived testing"]
    types = {type_of(x["name"]) for x in left if not x["technical"]}
    answer = TWO if any(MIXTURE.search(x["name"]) for x in left) else types.pop() if len(types) == 1 else UNSETTLED
    doubts = [x["name"] for x in xs if x["status"] not in ("survived testing", "argued against", "mixed")]
    doubts += [o.data["text"] for o in case.objections() if o.data["state"] != "answered" and o.data["matters"] != "little"]
    return Final(answer=answer, sure="leaning" if doubts or answer == UNSETTLED else "confident",
                 why="; ".join(doubts) or "Nothing was left open.")


@contextmanager
def room(study: Study, version: str = "D", by: Models | None = None, ledger: Ledger | None = None) -> Iterator[Session]:
    """A session with cases of its own, so that no run reads another's."""
    with workspace():
        s = Session(study, by, by="Ana", without=VERSIONS[version] or ())
        s.ledger = ledger or Ledger(None, s.ledger.limit)
        yield s


def ask(version: str, q: Question, s: Session) -> Row:
    """One version, one question, one row, with everything needed to look at it again."""
    before, b = s.ledger.spent, s.book.builds[q.unit]
    if VERSIONS[version] is None:
        final, run = one_agent(version, s, q)
        runs, cases = [run.record()], []
    else:
        s.start("investigate", {"unit": q.unit})
        s.wait()
        case = s.case(q.unit)
        final, runs = concluded(case), [e.data for e in case.of("run")]
        cases = [dict(kind=e.kind, by=e.by, data=e.data) for e in case.entries if e.kind != "run"]
    # A model that could not be reached, or a spent budget, is not this version's answer.
    lost = [s.jobs[-1].why] if s.jobs and s.jobs[-1].why else [r["ended"] for r in runs if r["ended"] not in WENT_ON]
    return dict(version=version, **asdict(q), label=plain(b.label.cell_type), band=b.verdict.band, verify=b.verdict.verify,
                truth=truth(q), **(final or Final(answer=UNSETTLED, sure="guess", why="It gave no answer.")).model_dump(),
                lost=lost[0] if lost else "", usd=round(s.ledger.spent - before, 4), runs=runs, case=cases)


# ------------------------------------------------------------------------------------- the scorer
def score(rows: Sequence[Row]) -> dict[str, Any]:
    """Counts for one version. A run that a limit or the connection cut short is left out and counted apart."""
    kept = [r for r in rows if not r["lost"]]
    said = [r for r in kept if r["answer"] != UNSETTLED]
    return dict(n=len(kept), lost=len(rows) - len(kept), answered=len(said), right=sum(r["answer"] == r["truth"] for r in said),
                sure_and_wrong=sum(r["sure"] == "confident" and r["answer"] != r["truth"] for r in said),
                rightly_open=sum(r["answer"] == UNSETTLED == r["truth"] for r in kept), unanswerable=sum(r["truth"] == UNSETTLED for r in kept))


def wrong_among(rows: Sequence[Row], k: int) -> float:
    """How many of a version's ``k`` surest answers are wrong. Equally sure answers share the count evenly."""
    out = 0.0
    for sure in SURE:
        tied = [r["answer"] != r["truth"] for r in rows if r["answer"] != UNSETTLED and r["sure"] == sure]
        if tied:
            out += min(k, len(tied)) * sum(tied) / len(tied)
            k -= min(k, len(tied))
    return out


def compared(rows: Sequence[Row], one: str, two: str) -> dict[str, Any]:
    """Two versions on the questions both were asked, each cut to the number the more careful one answered."""
    by = {v: {(r["made"], r["unit"], r["other"]): r for r in rows if r["version"] == v and not r["lost"]} for v in (one, two)}
    both = by[one].keys() & by[two].keys()
    a, b = ([by[v][i] for i in both] for v in (one, two))
    k = min(score(a)["answered"], score(b)["answered"])
    return dict(n=len(both), k=k, wrong=(wrong_among(a, k), wrong_among(b, k)))


def show(found: dict[str, Any]) -> None:
    print("\nTHE SCORER, on stand-ins whose answers are scripted\n")
    report(found["stand_ins"], "always right")
    print("\nTHE QUESTIONS, answered by D with one fixed recipe of tests that is handed both candidates\n")
    print(f"{'question':42}{'supplied call':16}{'fixed rules':22}{'right answer':24}where the tests ended")
    for r in found["recipe"]:
        name = f"{r['unit']} {r['made']}" + (f", {r['share']:.0%} from {r['other']}" if r["share"] else
                                             f", {r['other']}" if r["made"] in (SWAPPED, GONE) else "")
        print(f"{name:42}{r['label']:16}{r['band'] + (', re-check' if r['verify'] else ''):22}{r['truth']:24}{r['answer']}"
              + ("" if r["answer"] == r["truth"] else "   <- not settled" if r["answer"] == UNSETTLED else "   <- WRONG"))
    print(f"\nEVERY VERSION RUNS: {', '.join(r['version'] for r in found['each_version'])}.\n{SKIPPED}")


def report(rows: Sequence[Row], against: str = "D") -> None:
    print(f"{'':32}{'answered':28}{'right when answered':28}{'confident and wrong':28}rightly left open")
    versions = list(dict.fromkeys(r["version"] for r in rows))
    for v in versions:
        t = score([r for r in rows if r["version"] == v])
        print(f"{v:32}{rate(t['answered'], t['n']):28}{rate(t['right'], t['answered']):28}{rate(t['sure_and_wrong'], t['n']):28}"
              f"{t['rightly_open']} of {t['unanswerable']}" + (f"   ({t['lost']} runs cut short, not counted)" if t["lost"] else ""))
    if against in versions:
        print(f"\nWrong at the same share answered, against {against}")
        for v in versions:
            if v != against:
                c = compared(rows, v, against)
                print(f"  {v:30}" + (f"at {c['k']} of {c['n']} questions: {rate(c['wrong'][0], c['k'])}; {against}: {rate(c['wrong'][1], c['k'])}"
                                     if c["k"] else "cannot be compared, because one of them answered nothing"))


# ------------------------------------------------------------------------------- offline: does it all work?
STAND_INS = ("always right", "sure and wrong", "refuses everything")


def stand_in(kind: str, q: Question) -> Models:
    right = truth(q)
    wrong = "Dendritic" if right != "Dendritic" else "Tumor"
    return models(investigator=scripted({"always right": Final(answer=right, sure="confident", why=""),
                                         "sure and wrong": Final(answer=wrong, sure="confident", why=""),
                                         "refuses everything": Final(answer=UNSETTLED, sure="guess", why="")}[kind]))


def fixed_recipe(q: Question, b: Book) -> list[Any]:
    """The same three explanations and tests every time, chosen by us. It shows whether the approved tests CAN settle
    the question. It says nothing about how well a model would do, because it is handed both candidates."""
    mine, theirs = (published()[u] for u in (q.unit, q.other))
    top = [b.top_markers(q.unit, 1)[0].id]
    mix = {"unit": q.unit} | ({"other": q.other} if q.other in b.units else {})       # a cluster may lose all its markers

    def explain(name: str, technical: bool = False) -> Any:
        return "propose_explanation", dict(name=name, technical=technical, explains="It would account for these.", evidence=top)

    def test(name: str, settings: dict[str, str], *expects: str) -> Any:
        return "run_test", dict(test=name, settings=settings, predictions=[
            dict(explanation=f"e{n}", expects=x) for n, x in enumerate(expects, 1) if x])
    yes, no = "supports", "argues_against"
    return [use(explain(plain(mine)), explain(plain(theirs)), explain(f"mixed with {q.other}", True)),
            use(test("rival_markers", {"unit": q.unit, "rival": theirs}, no, yes), test("rival_markers", {"unit": q.unit, "rival": mine}, yes, no),
                test("mixture", mix, no, no, yes)),
            InvestigationEntries(note="", finished=True)]


def _settle(q: Question) -> tuple[list[Row], Row]:
    """The stand-ins through version A, to test the scorer. The fixed recipe through D, to test the question."""
    with study_for(q) as study, room(study) as s:
        rows = []
        for kind in STAND_INS:
            s.models = stand_in(kind, q)
            rows.append(whole(ask("A", q, s)) | {"version": kind})
        s.models = models(investigator=scripted(*fixed_recipe(q, s.book)), challenger=scripted(NO_OBJECTION))
        return rows, whole(ask("D", q, s))


def offline() -> dict[str, Any]:
    """Every question, then every version once, to test that each can run."""
    with ProcessPoolExecutor(2) as pool:                  # two at a time, to stay under a minute
        done = list(pool.map(_settle, QUESTIONS))
    return dict(stand_ins=_short([r for rows, _ in done for r in rows]), recipe=_short([r for _, r in done]),
                each_version=_short(each_version()))


@cache
def each_version() -> list[Row]:
    """Every version on one question, with an objection that holds up, and the size of its first requests."""
    q, out = Question(SAME, "c9", "c5"), []               # the smallest cluster, so the tests are quick
    with study_for(q) as study:
        for v in VERSIONS:
            with room(study, v) as s:
                unseen = next(g for g in s.book.reference[published()[q.unit]] if s.book.where(g) in ("off_panel", "no_signal"))
                doubt = Objection(kind="not_measured", text=f"{unseen} would separate these cells, and it could not be used here.",
                                  evidence=[f"{unseen}@{q.unit}"], settled_by="panel_capability",
                                  withdraw_if="It turns out to be usable.", matters="most")
                steps, final = fixed_recipe(q, s.book), Final(answer=truth(q), sure="confident", why="")
                by = dict(investigator=scripted(*([final] if v in ("A", "B") else [*steps[:-1], final] if v == "C" else steps)),
                          challenger=scripted(use(("propose_test", dict(test="panel_capability", settings={"gene": unseen},
                                                                        reason="Was it measured?"))),
                                              Objections(objections=[doubt], no_material_objection=False)),
                          claim_checker=scripted(*[supported()] * 20))
                s.models = models(**by)
                out.append(whole(ask(v, q, s)) | {"first_requests": {role: first_request(m) for role, m in by.items() if m.seen}})
    return out


def _short(rows: Sequence[Row]) -> list[Row]:
    """Rows without their records, for the committed file."""
    return [{k: v for k, v in r.items() if k not in ("runs", "case", "usd", "why")} for r in rows]


# --------------------------------------------------------------------------------------- with real models
def plan(_times: int = 1) -> Plan:
    """One block for each version, priced from its first requests in :func:`each_version`."""
    return [block(r["version"], sum(sees(r["version"], q) for q in QUESTIONS), *(
        estimate(role, size, 1 if r["version"] in ("A", "B") else None) for role, size in r["first_requests"].items()))
        for r in each_version()]


def live(blocks: Sequence[str], ledger: Ledger, keep: Callable[[Row], None]) -> list[Row]:
    rows = []
    for v in blocks:
        for q in QUESTIONS:
            if sees(v, q) and ledger.spent < ledger.limit:
                with study_for(q) as study, room(study, v, Models(), ledger) as s:
                    rows.append(ask(v, q, s))
                keep(rows[-1])
    return rows
