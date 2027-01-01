"""Agent files, read and validated. The top block of each AGENT.md is the only place
tools, skills and limits are written; the text under it is what the model reads.

Validation is a build failure, not a warning: an unknown tool, a tool nobody owns, an
unknown skill, or an agent with no failure result stops everything.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Mapping

import yaml

from panoscope.agents import outputs

HERE = Path(__file__).parent
SKILLS = HERE.parent / "skills"
ENGINES = ("plain", "deep", "single_call")
FRAMEWORK_TOOLS = ("read_file", "grep")          # from deepagents, restricted to an agent's own large results
DELEGATING = {"start_investigation", "ask_literature", "ask_challenger"}
FAILURES = ("show_error_and_retry", "keep_entries_mark_incomplete", "mark_not_challenged", "mark_not_fully_checked",
            "mark_study_check_incomplete", "label_reasoning_not_checked", "study_not_loaded_name_the_problem")


class BadAgent(ValueError):
    """An agent file that may not be used."""


@dataclass(frozen=True)
class Agent:
    name: str
    engine: str
    tools: tuple[str, ...]
    skills: tuple[str, ...]
    case_skills: tuple[str, ...]       # "analysis" and/or "methods": chosen by code from the case
    receives: str
    returns: str
    limits: Mapping[str, int]
    on_failure: str
    views: Mapping[str, str]
    prompt: str                        # RULES.md + the body
    fingerprint: str


def parse(path: Path) -> Agent:
    raw = path.read_text("utf-8")
    if not raw.startswith("---\n") or "\n---\n" not in raw[4:]:
        raise BadAgent(f"{path}: no top block")
    head, body = raw[4:].split("\n---\n", 1)
    d = yaml.safe_load(head)
    name = path.parent.name
    if d.get("name") != name:
        raise BadAgent(f"{path}: named {d.get('name')!r}, but its folder is {name!r}")
    for k in ("engine", "tools", "receives", "returns", "limits", "on_failure"):
        if k not in d:
            raise BadAgent(f"{name}: {k} is missing")
    if d["engine"] not in ENGINES:
        raise BadAgent(f"{name}: unknown engine {d['engine']!r}")
    if d["on_failure"] not in FAILURES:
        raise BadAgent(f"{name}: unknown failure result {d['on_failure']!r}")
    if not isinstance(d["limits"].get("seconds"), int):
        raise BadAgent(f"{name}: needs a time limit")
    if d["tools"] and not isinstance(d["limits"].get("tool_calls"), int):
        raise BadAgent(f"{name}: has tools but no limit on tool calls")
    if not hasattr(outputs, d["returns"]):
        raise BadAgent(f"{name}: returns {d['returns']!r}, which is not in outputs.py")
    if set(d["tools"]) & set(FRAMEWORK_TOOLS) and d["engine"] != "deep":
        raise BadAgent(f"{name}: only a deep agent has large results to read back")
    if DELEGATING & set(d["tools"]) and name != "case_lead":
        raise BadAgent(f"{name}: only the Case Lead may start another agent")
    for s in d.get("skills") or ():
        if not (SKILLS / "shared" / s / "SKILL.md").is_file():
            raise BadAgent(f"{name}: no shared skill {s!r}")
    rules = (HERE / "RULES.md").read_text("utf-8")
    return Agent(name, d["engine"], tuple(d["tools"]), tuple(d.get("skills") or ()), tuple(d.get("case_skills") or ()),
                 d["receives"], d["returns"], dict(d["limits"]), d["on_failure"], dict(d.get("views") or {}),
                 f"{rules.strip()}\n\n{body.strip()}\n", hashlib.sha256((rules + raw).encode()).hexdigest())


@cache
def agents() -> dict[str, Agent]:
    """Every agent, checked against the tools that exist."""
    from panoscope.agents.tools import TOOLS

    found = {p.parent.name: parse(p) for p in sorted(HERE.glob("*/AGENT.md"))}
    used = {t for a in found.values() for t in a.tools}
    if unknown := used - set(TOOLS) - set(FRAMEWORK_TOOLS):
        raise BadAgent(f"no such tool: {', '.join(sorted(unknown))}")
    if unowned := set(TOOLS) - used:
        raise BadAgent(f"no agent uses: {', '.join(sorted(unowned))}")
    return found


def skill_paths(agent: Agent, analysis: str | None, methods: tuple[str, ...] = ()) -> tuple[Path, ...]:
    """The skill folders for this run: the agent's own, then those of the case, chosen by code.
    ``methods`` are skill names, such as ``markers-jazzpanda``."""
    out = [SKILLS / "shared" / s for s in agent.skills]
    if analysis:
        if "analysis" in agent.case_skills:
            out.append(SKILLS / analysis)
        if "methods" in agent.case_skills:
            out += [SKILLS / analysis / m for m in methods]
    for p in out:
        if not (p / "SKILL.md").is_file():
            raise BadAgent(f"{agent.name}: no skill at {p.relative_to(SKILLS)}")
    return tuple(out)


def skill_text(paths: tuple[Path, ...]) -> str:
    """Skills as prompt text, for agents that do not load them on demand."""
    return "\n\n".join((p / "SKILL.md").read_text("utf-8").split("\n---\n", 1)[-1].strip() for p in paths)


def skill_fingerprint(paths: tuple[Path, ...]) -> str:
    return hashlib.sha256(b"".join((p / "SKILL.md").read_bytes() for p in paths)).hexdigest()
