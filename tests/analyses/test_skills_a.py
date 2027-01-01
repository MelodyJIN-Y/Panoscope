"""The skills for markers, gene sets, expression and abundance, and the shared ones."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import panoscope
from panoscope import tests_library
from panoscope.analyses import ANALYSES, SPECS, methods_for

SKILLS = Path(panoscope.__file__).parent / "skills"
MINE = ("marker-analysis", "gene-set-analysis", "differential-expression", "differential-abundance")
SHARED = ("choosing-tests", "how-calls-go-wrong", "reading-literature", "study-review",
          "discussing-a-result", "converting-platform-data")
METHODS = [s for a in MINE for s in methods_for(a)]
PATHS = [*(SKILLS / a / "SKILL.md" for a in MINE),
         *(SKILLS / s.analysis / s.skill / "SKILL.md" for s in METHODS),
         *(SKILLS / "shared" / s / "SKILL.md" for s in SHARED)]

#: Bands, their scores and the re-check flag belong to code. A skill that names one invites
#: the model to choose it.
BANNED = re.compile(r"(?i)\bconfiden(t|ce)\b|very high|medium-high|\bverify\b|\bband(s)?\b")
IDENTIFIER = re.compile(r"(?i)\bpmid\b\s*:?\s*\d+|\b10\.\d{4,9}/\S+")
TEST_IDS = {
    "panel_capability", "neighbour_bleed", "mixture", "rival_markers", "same_cell",
    "replicate_agreement", "few_genes_drive_it", "set_overlap", "replicate_driven",
    "composition_shift", "shared_total", "chance_adjacency", "within_reach", "label_sensitivity",
    "pattern_within_type", "domain_or_cell_type"}


def _id(path: Path) -> str:
    return path.parent.name


@pytest.mark.parametrize("path", PATHS, ids=_id)
def test_frontmatter_names_the_folder(path):
    _, head, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = yaml.safe_load(head)
    assert set(meta) == {"name", "description"}
    assert meta["name"] == path.parent.name and len(meta["name"]) <= 64
    assert meta["description"].strip() and body.strip()


@pytest.mark.parametrize("path", PATHS, ids=_id)
def test_a_skill_never_hands_the_model_what_code_decides(path):
    assert not BANNED.findall(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", PATHS, ids=_id)
def test_every_identifier_is_in_the_method_declaration(path):
    declared = SPECS.get(path.parent.name.replace("-", "_"))
    text = path.read_text(encoding="utf-8")
    cited = [m.group().rstrip(".,;)") for m in IDENTIFIER.finditer(text)]
    if declared is None:
        assert not cited                       # analysis and shared skills cite no paper
    else:
        assert cited and all(i in declared.citation for i in cited)


@pytest.mark.parametrize("analysis", MINE)
def test_an_analysis_skill_names_the_test_for_every_rival(analysis):
    text = (SKILLS / analysis / "SKILL.md").read_text(encoding="utf-8")
    assert {r.test for r in ANALYSES[analysis].rivals if r.test} <= set(re.findall(r"`(\w+)`", text))


def test_the_donor_is_the_replicate_in_every_skill_and_declaration():
    """The package check refuses several samples of one donor as replicates, so nothing may tell an agent or a team to count samples."""
    said = {str(p): " ".join(p.read_text(encoding="utf-8").split()) for p in SKILLS.rglob("SKILL.md")}
    said |= {s.name: " ".join((s.measures, *s.assumptions)) for s in SPECS.values()}
    wrong = re.compile(r"(?i)samples? (is|are|was|were|as) (the |biological )?replicates?|replicate is the sample")
    assert [k for k, text in said.items() if wrong.search(text)] == []
    for a in ("differential-expression", "differential-abundance"):
        assert "The replicate is the donor, never the sample or the cell. " in said[str(SKILLS / a / "SKILL.md")]


def test_the_marker_skill_does_not_count_a_gene_against_cells_that_hold_it():
    """jazzPanda gives each gene to one cluster, so a gene listed elsewhere may still be strong here."""
    text = (SKILLS / "marker-interpretation" / "SKILL.md").read_text(encoding="utf-8")
    [rule] = [line for line in text.splitlines() if "genuine evidence *against*" in line]
    assert "unless this cluster's cells hold it" in rule


@pytest.mark.parametrize("analysis", ANALYSES)
def test_an_analysis_skill_names_only_tests_that_may_run_for_it(analysis):
    text = (SKILLS / analysis / "SKILL.md").read_text(encoding="utf-8")
    assert set(re.findall(r"`(\w+)`", text)) & TEST_IDS <= {c.id for c in tests_library.for_analysis(analysis)}


@pytest.mark.parametrize("name", [*MINE, *(f"shared/{s}" for s in SHARED if s != "converting-platform-data")])
def test_only_approved_tests_are_named(name):
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)*)`", text))
    assert named <= TEST_IDS | {"supports", "argues_against", "cannot_tell"}


def test_no_method_skill_is_left_without_a_declaration():
    on_disk = {p.parent.name for a in MINE for p in (SKILLS / a).glob("*/SKILL.md")}
    assert on_disk == {s.skill for s in METHODS}
