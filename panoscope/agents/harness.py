"""One run of one agent: its limits, the checks around every step, and the record it leaves.

The agent decides what to do next. This decides whether it may, for how long, and what
counts as finished:

- a draft that fails its checks goes back once, with the reasons, and may use tools again;
- the same request with nothing changed since returns the stored result, and a third ends the run;
- a tool that breaks is tried once more, then reported as "could not run", never as a result;
- a biologist's message is added at the next step, and stopping keeps what was found.

History is only ever added to. The API refuses a request whose earlier turns were edited.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware, ModelResponse, hook_config
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from panoscope.agents.desk import Desk
from panoscope.agents.evidence import UnknownEvidence
from panoscope.agents.models import Guard, Meter
from panoscope.agents.registry import FRAMEWORK_TOOLS, Agent
from panoscope.agents.tools import Refused
from panoscope.agents.words import unlabelled
from panoscope.analyses import NotThisMethod
from panoscope.cases.bench import now
from panoscope.cases.store import CaseError, units_of, version
from panoscope.convert import CannotInspect, ConversionRefused
from panoscope.tests_library.base import CannotRun

SAYS_NO = (Refused, UnknownEvidence, CaseError, CannotRun, NotThisMethod, CannotInspect, ConversionRefused)
REPAIRS = 1              # drafts that may be sent back
REPEATS = 3              # the same request, with nothing changed since, this many times ends the run
OVERRUNS = 3             # messages that ask for more after the limit before the run is ended for it
CUT = {"max_tokens": "the answer was cut off", "model_context_window_exceeded": "the conversation grew too long",
       "refusal": "the model declined to answer"}


@dataclass
class Run:
    agent: Agent
    desk: Desk
    review: Callable[[BaseModel], list[str]] = lambda _out: []       # what is wrong with a draft; empty accepts it
    guard: Guard = field(default_factory=Guard)
    stop: threading.Event = field(default_factory=threading.Event)
    inbox: "queue.SimpleQueue[str]" = field(default_factory=queue.SimpleQueue)
    meter: Meter | None = None
    skills: dict[str, Any] = field(default_factory=dict)
    # what happened
    output: BaseModel | None = None      # accepted
    draft: BaseModel | None = None       # the last one, accepted or not
    ended: str = ""                      # "finished", or why not
    provider_said: str = ""              # its own words when it refused, for the lab's record
    steps: list[dict[str, Any]] = field(default_factory=list)
    sent_back: list[list[str]] = field(default_factory=list)
    started: str = field(default_factory=now)
    began: float = field(default_factory=time.monotonic)
    _calls: int = 0
    _over: int = 0
    _told: bool = False      # has this message of the model been counted as one that asks for more than the limit
    _seen: dict[str, tuple[int, str]] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def finished(self) -> bool:
        return self.ended == "finished"

    @property
    def left(self) -> float:
        return self.agent.limits["seconds"] - (time.monotonic() - self.began)

    def record(self, **more: Any) -> dict[str, Any]:
        """What a reader needs to see how this result came about. Stays with the lab."""
        m = self.meter
        return dict(role=self.agent.name, prompt=self.agent.fingerprint[:16], skills=self.skills, libraries=_libraries(),
                    tools=list(self.agent.tools), ended=self.ended, provider_said=self.provider_said, started=self.started,
                    seconds=round(time.monotonic() - self.began, 1), steps=self.steps, sent_back=self.sent_back,
                    limits=dict(self.agent.limits), model=m.model if m else "", calls=m.calls if m else 0,
                    tokens=dict(m.tokens) if m else {}, usd=m.usd if m else None,
                    never_sent=list(m.refused) if m else [], **more)


@cache
def _libraries() -> dict[str, str]:
    return {n: version(n) for n in ("deepagents", "langchain", "langchain-anthropic", "langgraph", "anthropic")}


class Watch(AgentMiddleware):
    """Wraps every model call and every tool call of one run."""

    def __init__(self, run: Run) -> None:
        super().__init__()
        self.run = run

    # ---------------------------------------------------------------- before a step
    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        r = self.run
        if not r.ended:
            gone = r.agent.name == "investigator" and not r.desk.book.stands       # its work is tests, and none runs on results that are gone
            r.ended = "stopped by the biologist" if r.stop.is_set() else "out of time" if r.left <= 0 else \
                "the study was built again or given a result" if gone else ""
        if r.ended:
            return {"jump_to": "end"}
        said = []
        while not r.inbox.empty():
            words = unlabelled(r.inbox.get(), r.desk.book, units_of(r.desk.subject))
            said.append(HumanMessage(f"The biologist says, while you work: {r.guard.without(words)}"))
        return {"messages": said} if said else None

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self.run.draft, self.run._told = None, False
        try:
            out = handler(request)
        except StructuredOutputError as e:            # it did not fit the form: a failed draft, not a crash
            return ModelResponse([e.ai_message], None)
        self.run.draft = getattr(out, "structured_response", None)
        return out

    # ----------------------------------------------------------------- after a draft
    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        r = self.run
        ai = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
        if why := CUT.get(ai.response_metadata.get("stop_reason", "")):
            r.ended = why                             # a cut-off tool call must not run either
            return {"jump_to": "end"}
        if ai.tool_calls:
            return None
        problems = ["it is not in the required form"] if r.draft is None else r.review(r.draft)
        if not problems:
            r.output, r.ended = r.draft, "finished"
            return None
        r.sent_back.append(problems)
        if len(r.sent_back) > REPAIRS:
            r.ended = "its answer failed the checks twice"
            return {"jump_to": "end"}
        return {"jump_to": "model", "messages": [HumanMessage(
            "That was not accepted, and nobody has seen it:\n- " + "\n- ".join(problems)
            + "\nYou may use your tools again. Then send the whole output again, corrected.")]}

    # ------------------------------------------------------------------ around a tool
    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        r, call = self.run, request.tool_call
        name, args = call["name"], call["args"]
        with r._lock:                                 # one at a time, in the order asked: a prediction before its test
            r._calls += 1
            if r._calls > r.agent.limits["tool_calls"]:
                r._over += not r._told           # it may ask for five things at once, before it can have read the first refusal
                r._told = True
                if r._over >= OVERRUNS:
                    r.ended = "it used all its steps"
                return self._say(call, "Refused: your steps for this run are used up. Give your output now, from what "
                                       "you have, and say what is left open.", refused=True)
            size = len(r.desk.case.entries) if r.desk.case is not None else 0
            key = json.dumps([name, args, size, len(r.desk.requests), len(r.desk.flags)], sort_keys=True, default=str)
            n, before = r._seen.get(key, (0, ""))
            if n:
                r._seen[key] = (n + 1, before)
                if n + 1 >= REPEATS:
                    r.ended = "it kept repeating the same step"
                return self._say(call, f"You already asked this and nothing has changed since. The answer was:\n{before}")
            out, refused = self._run(request, handler)
            text = out if isinstance(out, str) else out.text if isinstance(out, ToolMessage) else ""
            if (kept := r.guard.without(text)) != text:         # one line of a paper must not cost all of it
                kind = r.guard.finds(kept)
                out = f"Refused: this result held {kind}, which is never sent to a model." if kind else kept
                refused = refused or bool(kind)
            text = out if isinstance(out, str) else text
            r._seen[key] = (1, text)
            return self._say(call, out, refused) if isinstance(out, str) else self._note(call, text, False) or out

    def _run(self, request: Any, handler: Any) -> tuple[Any, bool]:
        for last in (False, True):
            try:
                out = handler(request)
            except SAYS_NO as e:
                return f"Refused: {e}", True
            except Exception as e:  # noqa: BLE001 - its type is recorded; its text may hold a path
                if last:
                    return f"This could not run ({type(e).__name__}). That is not a result, for or against.", True
                continue
            return out, isinstance(out, ToolMessage) and out.status == "error"
        raise AssertionError

    def _say(self, call: Any, text: str, refused: bool = False) -> ToolMessage:
        self._note(call, text, refused)
        return ToolMessage(text, tool_call_id=call["id"], name=call["name"], status="error" if refused else "success")

    def _note(self, call: Any, text: str, refused: bool) -> None:
        shown = {} if call["name"] in FRAMEWORK_TOOLS else {"result": text[:400]}
        self.run.steps.append(dict(at=now(), tool=call["name"], inputs=call["args"], refused=refused, **shown))
