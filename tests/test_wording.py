"""Corpus A25: the "live citation" wording is gone everywhere a reader or the model
sees it, replaced by "looked up from a real source at build or top-up, never from
memory". A citation is no longer fetched while the biologist reads, so promising one
"live" describes a path that does not exist.

Scope: the README, the current docs and skills (``docs/archive`` is superseded and
excluded), and every string the package renders or sends to the model. Docstrings and
comments are developer notes and are left out.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
LIVE = re.compile(r"(?i)live[- ]cit|cite[sd]? live|live citation")

DOCS = [REPO / "README.md", *sorted((REPO / "docs").glob("*.md")),
        *sorted((REPO / "panoscope" / "skills").rglob("SKILL.md"))]


def _strings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                  and n.body and isinstance(n.body[0], ast.Expr)
                  and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
            and isinstance(n.value, str) and id(n) not in docstrings]


@pytest.mark.req("CORP-A25")
@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(REPO)))
def test_no_document_promises_a_live_citation(path):
    assert not LIVE.findall(path.read_text())


@pytest.mark.parametrize("path, untrue, instead", [
    # Every panel gene is read, at one of two depths, so the cost does grow with the panel.
    ("ARCHITECTURE.md", r"No other panel gene|not with panel size|strongest available|scope per §8\.1", "`docs/harness-design.md` §13"),
    # The agents read papers collected beforehand, and the biologist's own words leave the computer too.
    ("docs/llm-access.md", r"live-PubMed|marker names, jazzPanda statistics", "the list in `harness-design.md` §6"),
], ids=["genes and cost of the papers", "what is sent and looked up"])
def test_a_corrected_statement_points_to_the_document_that_owns_it(path, untrue, instead):
    text = (REPO / path).read_text(encoding="utf-8")
    assert not re.findall(untrue, text) and instead in text


def test_the_plan_says_that_its_costs_were_worked_out_for_another_model():
    plan = (REPO / "docs" / "project-plan.md").read_text(encoding="utf-8")
    wording = next(part for part in plan.split("\n\n") if "Opus 5.5" in part)
    roles = yaml.safe_load((REPO / "panoscope" / "agents" / "models.yaml").read_text(encoding="utf-8"))["roles"]
    assert "`agents/models.yaml`" in wording
    assert not [r for r, m in roles.items() if "opus-5-5" in m["model"]], "an agent uses it now, so the sentence has to change"


@pytest.mark.req("CORP-A25")
@pytest.mark.parametrize("path", sorted((REPO / "panoscope").rglob("*.py")),
                         ids=lambda p: str(p.relative_to(REPO)))
def test_no_rendered_or_prompted_string_promises_a_live_citation(path):
    assert not [s for s in _strings(path) if LIVE.search(s)]
