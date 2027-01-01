"""The skills for neighbours, communication, co-expression, regions and patterned genes."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import panoscope
from panoscope.analyses import ANALYSES, methods_for
from panoscope.tests_library import for_analysis

SKILLS = Path(panoscope.__file__).parent / "skills"
MINE = ("neighbourhood-analysis", "cell-communication", "gene-coexpression", "spatial-domains",
        "spatially-variable-genes")
METHODS = [s for a in MINE for s in methods_for(a)]
ANALYSIS_PATHS = [SKILLS / a / "SKILL.md" for a in MINE]
METHOD_PATHS = [SKILLS / s.analysis / s.skill / "SKILL.md" for s in METHODS]

#: Bands, their scores and the re-check flag belong to code. A skill that names one invites
#: the model to choose it.
BANNED = re.compile(r"(?i)\bconfiden(t|ce)\b|very high|medium-high|\bverify\b|\bband(s)?\b")
DOI = re.compile(r"\b10\.\d{4,9}/\S+")
HEADINGS = ("What the numbers mean", "What they do not mean", "A missing row",
            "Settings that change the result", "Common misreadings", "Its paper")


def _id(path: Path) -> str:
    return path.parent.name


def _parts(path: Path) -> tuple[dict, str]:
    _, head, body = path.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(head), body


@pytest.mark.parametrize("path", [*ANALYSIS_PATHS, *METHOD_PATHS], ids=_id)
def test_frontmatter_names_the_folder(path):
    meta, body = _parts(path)
    assert set(meta) == {"name", "description"}
    assert meta["name"] == path.parent.name and len(meta["name"]) <= 64
    assert meta["description"].strip() and body.strip()


@pytest.mark.parametrize("path", [*ANALYSIS_PATHS, *METHOD_PATHS], ids=_id)
def test_a_skill_never_hands_the_model_what_code_decides(path):
    """No band or flag, and no number in the prose: a number is a threshold or a study's result."""
    text = path.read_text(encoding="utf-8")
    assert not BANNED.findall(text)
    prose = re.sub(r"`[^`]*`|(?m:^\d\. )", "", _parts(path)[1].split("Its paper")[0])
    assert not re.findall(r".*\d.*", prose)


@pytest.mark.parametrize("path", [*ANALYSIS_PATHS, *METHOD_PATHS], ids=_id)
def test_length(path):
    low, high = (40, 90) if path in ANALYSIS_PATHS else (25, 60)
    assert low <= len(path.read_text(encoding="utf-8").splitlines()) <= high


@pytest.mark.parametrize("analysis", MINE)
def test_an_analysis_skill_names_every_rivals_test_and_only_approved_ones(analysis):
    text = _parts(SKILLS / analysis / "SKILL.md")[1]
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", text))
    assert {r.test for r in ANALYSES[analysis].rivals if r.test} <= named
    assert named <= {card.id for card in for_analysis(analysis)}
    assert not DOI.findall(text)                        # an analysis skill cites no paper


@pytest.mark.parametrize("spec", METHODS, ids=lambda s: s.skill)
def test_a_method_skill_explains_its_own_declaration(spec):
    text = _parts(SKILLS / spec.analysis / spec.skill / "SKILL.md")[1]
    assert all(re.search(rf"(?m)^{h}$", text) for h in HEADINGS)
    assert f"`{spec.statistic}`" in text
    cited = DOI.findall(text)
    assert cited and all(d in spec.citation for d in cited)


def test_no_method_skill_is_left_without_a_declaration():
    on_disk = {p.parent.name for a in MINE for p in (SKILLS / a).glob("*/SKILL.md")}
    assert on_disk == {s.skill for s in METHODS}
