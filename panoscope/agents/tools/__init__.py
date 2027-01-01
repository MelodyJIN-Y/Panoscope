"""Every tool an agent can be given. One tool, one job; a verb first, never an analysis or a package.

The first parameter of a tool is its :class:`Desk`, which no model sees. The docstring and
the parameter notes are what the model reads. A tool answers in text; it says no by raising
:class:`Refused`, whose message is written for the model.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Iterable, get_type_hints

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from panoscope.agents.desk import Desk

__all__ = ["TOOLS", "Desk", "Refused", "Tool", "bind", "say", "tool"]


class Refused(ValueError):
    """The request is not allowed or cannot be met. Safe to show a model."""


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[..., str]
    takes: type[BaseModel]
    doc: str
    extra: Callable[[Desk], str] | None      # what depends on the case, such as which tests are approved


TOOLS: dict[str, Tool] = {}


def say(text: str) -> Any:
    """A note on one parameter, for the model."""
    return Field(description=text)


def tool(fn: Callable[..., str] | None = None, *, extra: Callable[[Desk], str] | None = None) -> Any:
    if fn is None:
        return lambda f: tool(f, extra=extra)
    hints = get_type_hints(fn, include_extras=True)
    ps = list(inspect.signature(fn).parameters.values())[1:]
    takes = create_model(fn.__name__, __config__=ConfigDict(extra="forbid"),
                         **{p.name: (hints[p.name], ... if p.default is p.empty else p.default) for p in ps})
    TOOLS[fn.__name__] = Tool(fn.__name__, fn, takes, inspect.getdoc(fn) or "", extra)
    return fn


def bind(names: Iterable[str], desk: Desk) -> list[StructuredTool]:
    """The named tools, tied to one desk."""
    out = []
    for n in names:
        t = TOOLS[n]
        out.append(StructuredTool.from_function(
            func=lambda _t=t, **kw: _t.fn(desk, **kw), name=n, args_schema=t.takes,
            description=t.doc + (f"\n\n{t.extra(desk)}" if t.extra else "")))
    return out


from panoscope.agents.tools import (  # noqa: E402,F401 - registers every tool
    directing, drafting, literature, loading, reading, submitting, testing,
)
