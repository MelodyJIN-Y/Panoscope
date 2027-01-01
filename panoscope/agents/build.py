"""An agent file becomes a running agent. The only file that uses deepagents.

A plain agent gets its own tools and nothing else. A deep agent also gets its own large
results back through ``read_file`` and ``grep``, and has long histories replaced by code.
Everything else deepagents would add, such as writing files, a shell and a general helper
that inherits its parent's state, is switched off here.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Sequence

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from panoscope.agents import briefs, outputs
from panoscope.agents.desk import Desk
from panoscope.agents.harness import Run, Watch
from panoscope.agents.models import BoundaryRefused, Guard, Ledger, Models, NoModel, OverBudget, refused, status
from panoscope.agents.registry import FRAMEWORK_TOOLS, Agent, agents, skill_fingerprint, skill_paths, skill_text
from panoscope.agents.tools import bind
from panoscope.analyses import SPECS

BIG_RESULT = 6_000        # tokens; a larger one is saved and previewed
LONG_HISTORY = 60_000     # tokens; a longer one is replaced by the case, from its entries
KEPT = 6                  # latest messages that stay as they were
OWN_RESULTS = "/large_tool_results"
SWITCHED_OFF = frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob"})


def _deep(agent: Agent, desk: Desk, model: Any, tools: list, system: str, watch: Watch, form: Any) -> Any:
    from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
    from deepagents.backends import StateBackend
    from deepagents.middleware import FilesystemMiddleware, FilesystemPermission, SummarizationMiddleware

    register_harness_profile(model._get_ls_params().get("ls_provider", "anthropic"), HarnessProfile(
        excluded_tools=SWITCHED_OFF, general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))
    backend = StateBackend()
    rules = [FilesystemPermission(operations=["read"], paths=[f"{OWN_RESULTS}/**"], mode="allow"),
             FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny")]
    return create_deep_agent(
        model, tools, system_prompt=system, permissions=rules, backend=backend, response_format=form,
        middleware=[FilesystemMiddleware(backend=backend, tools=list(FRAMEWORK_TOOLS), permissions=rules,
                                         tool_token_limit_before_evict=BIG_RESULT),
                    SummarizationMiddleware(model=model, backend=backend, trigger=("tokens", LONG_HISTORY),
                                            keep=("messages", KEPT), trim_tokens_to_summarize=None,
                                            summarizer=lambda old: briefs.carried_over(desk, old)),
                    watch])


def run_agent(name: str, desk: Desk, brief: str, models: Models, *,
              review: Callable[[BaseModel], list[str]] | None = None, guard: Guard | None = None,
              ledger: Ledger | None = None, stop: threading.Event | None = None,
              inbox: "queue.SimpleQueue[str] | None" = None) -> Run:
    """Run one agent to its end. Never raises for what a model or a limit did: see ``Run.ended``."""
    agent = agents()[name]
    if desk.role != name:
        raise ValueError(f"this desk was made for {desk.role}, not {name}")
    guard = guard or (Guard.for_study(desk.study) if desk.study else Guard())
    run = Run(agent, desk, review or (lambda _o: []), guard, stop or threading.Event(), inbox or queue.SimpleQueue())
    try:
        model, run.meter = models.get(name, guard, ledger)
    except NoModel as e:
        run.ended = str(e)
        return run

    methods = tuple(SPECS[m].skill for m in desk.book.methods(desk.analysis)) if desk.book else ()
    paths = skill_paths(agent, desk.analysis if desk.book else None, methods)
    system = agent.prompt + (f"\n# How to do this work\n\n{skill_text(paths)}\n" if paths else "")
    run.skills = {"names": [p.name for p in paths], "fingerprint": skill_fingerprint(paths)[:16] if paths else ""}
    tools = bind([t for t in agent.tools if t not in FRAMEWORK_TOOLS], desk)
    form = ProviderStrategy(getattr(outputs, agent.returns))
    watch = Watch(run)
    if agent.engine == "deep":
        graph = _deep(agent, desk, model, tools, system, watch, form)
    else:
        graph = create_agent(model, tools, system_prompt=system, response_format=form, middleware=[
            watch, AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")])
    steps = agent.limits.get("tool_calls", 0)
    try:
        graph.invoke({"messages": [HumanMessage(guard.without(brief))]},
                     {"max_concurrency": 1, "recursion_limit": 12 * (steps + 6)})
    except Exception as e:  # noqa: BLE001 - every way a model call fails has one honest ending
        run.ended = _why(e)
        run.provider_said = str(e)[:500] if status(e) else ""
    run.ended = run.ended or "it stopped without an answer"
    return run


def _why(e: Exception) -> str:
    return str(e) if isinstance(e, (BoundaryRefused, NoModel, OverBudget)) else refused(e)


def claim_checker(models: Models, guard: Guard, ledger: Ledger | None = None) -> Callable[[str, Sequence[str]], outputs.ClaimVerdict]:
    """The Claim Checker as a function. Raises when it has no verdict, so the caller labels the sentence."""
    def check(text: str, facts: Sequence[str]) -> outputs.ClaimVerdict:
        run = run_agent("claim_checker", Desk("claim_checker"), briefs.claim(text, facts), models, guard=guard, ledger=ledger)
        if not run.finished:
            raise RuntimeError(run.ended)
        return run.output
    return check
