"""Models that answer from a script. No network, no key."""
from __future__ import annotations

import copy
import json
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from panoscope.agents.models import Models


class Scripted(BaseChatModel):
    """Plays ``script`` in order. An item is a message, an exception to raise, a typed reply,
    or a function of the messages seen so far that returns one of those."""

    script: Any
    seen: Any = None              # every request, as sent
    tools: Any = None             # tool names offered on each request
    formats: Any = None

    def model_post_init(self, ctx: Any) -> None:
        self.seen, self.tools, self.formats = [], [], []
        self.profile = {"structured_output": True, "max_input_tokens": 200_000}

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, stop=None, **kw):
        return {"ls_provider": "scripted", "ls_model_name": "scripted"}

    def bind_tools(self, tools, **kw):
        return self.bind(offered=list(tools), **{k: v for k, v in kw.items() if k == "response_format"})

    def _generate(self, messages, stop=None, run_manager=None, offered=(), **kw):
        self.seen.append(list(messages))
        self.tools.append(sorted(convert_to_openai_tool(t)["function"]["name"] for t in offered))
        self.formats.append(kw.get("response_format"))
        r: Any = self.script.pop(0) if self.script else AssertionError("the script ran out")
        if callable(r) and not isinstance(r, type):
            r = r(messages)
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, str):
            r = AIMessage(r)
        elif not isinstance(r, AIMessage):
            r = AIMessage(r.model_dump_json())
        r.usage_metadata = r.usage_metadata or {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        return ChatResult(generations=[ChatGeneration(message=r)])


def scripted(*items: Any) -> Scripted:
    return Scripted(script=list(items))


_n = iter(range(10**9))


def use(*calls: tuple[str, dict], text: str = "") -> AIMessage:
    return AIMessage(text, tool_calls=[{"name": n, "args": a, "id": f"t{next(_n)}"} for n, a in calls])


def models(**by_role: Scripted) -> Models:
    """Scripted models by role; a role nobody scripted fails loudly."""
    return Models(lambda role, s: copy.copy(by_role[role]))       # a fresh model each run, one script


def sent(messages) -> str:
    """Everything in a request, as text."""
    return "\n".join(m.content if isinstance(m.content, str) else json.dumps(m.content) for m in messages)


Factory = Callable[..., Scripted]
