"""Every model call goes through here: which model, what may be sent, and what it cost.

:class:`Meter` is attached to the model itself, so an agent, a summary step and the Claim
Checker all pass the same check. A request that holds single-cell data, a file path or a
key is refused before it leaves the machine. The refusal names the kind of thing found,
never the thing.

Inference is billed to an API key the user owns. A consumer subscription login is refused
(docs/llm-access.md).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from panoscope.agents.guard import Guard
from panoscope.data import files

os.environ.setdefault("LANGSMITH_TRACING", "false")       # traces would send prompts to an outside service
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")


class NoModel(RuntimeError):
    """No model can be used. The app then shows evidence and code-written answers."""


class BoundaryRefused(RuntimeError):
    """The request held something that may never be sent."""


class OverBudget(RuntimeError):
    """The study's spending limit is reached."""


#: What a refusal means for the person, by its HTTP status. An error without one never reached the provider.
_REFUSED = {401: "the model key was refused", 402: "the account behind the model key cannot pay", 403: "this key may not use this model",
            404: "the provider does not know this model", 413: "the request was too long for the model",
            429: "the provider's limit was reached, so try again in a few minutes"}


def status(e: Exception) -> int:
    code = getattr(e, "status_code", None)
    return code if isinstance(code, int) else 0


def _no_credit(e: Exception) -> bool:
    return "credit balance" in str(e).casefold()


def refused(e: Exception) -> str:
    """What went wrong with a model call, for the person who asked."""
    code = status(e)
    if _no_credit(e):
        said = "the account behind the model key has no credit left"
    elif code >= 500:
        said = "the provider is overloaded or down, so try again in a few minutes"
    else:
        said = _REFUSED.get(code, "the provider refused the request" if code >= 400 else "the model could not be reached")
    return f"{said} ({type(e).__name__})"


def for_good(e: Exception) -> bool:
    """Whether every later call would end the same way: the key, the account or the model's name has to be put right first."""
    return status(e) in (401, 402, 403, 404) or _no_credit(e)


@dataclass(frozen=True, slots=True)
class Setting:
    model: str
    effort: str = ""
    max_tokens: int = 16000


@cache
def config() -> dict[str, Any]:
    return yaml.safe_load((Path(__file__).parent / "models.yaml").read_text("utf-8"))


def setting(role: str) -> Setting:
    c = config()
    s = c["roles"][role]
    return Setting(os.getenv(f"PANOSCOPE_MODEL_{role.upper()}") or s["model"], s.get("effort", ""), c["max_tokens"])


def _priced(model: str) -> None:
    if model not in config()["prices"]:
        raise NoModel(f"{model} has no price, so a study's spending limit could not hold. Add it to agents/models.yaml, "
                      "with 0 for a model that costs nothing")


def cost(model: str, usage: dict[str, Any]) -> float | None:
    """US$ at list price, or ``None`` for a model whose price is not in the config."""
    p = config()["prices"].get(model)
    if p is None:
        return None
    d = usage.get("input_token_details") or {}
    read = d.get("cache_read", 0) or 0
    write = d.get("cache_creation", 0) or 0
    fresh = max(usage.get("input_tokens", 0) - read - write, 0)
    return (fresh * p[0] + write * p[1] + read * p[2] + usage.get("output_tokens", 0) * p[3]) / 1e6


# ---------------------------------------------------------------- what is about to be sent
def _leaves(v: Any) -> Iterable[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, (dict, list, tuple)):
        for x in v.values() if isinstance(v, dict) else v:
            yield from _leaves(x)


def _texts(messages: Iterable[Any]) -> Iterable[str]:
    """What the conversation holds. The system message is not here: see :meth:`Meter.on_chat_model_start`."""
    for m in messages:
        if isinstance(m, SystemMessage):
            continue
        c = m.content
        if isinstance(c, str):
            yield c
        for b in c if isinstance(c, list) else ():
            if isinstance(b, str):
                yield b
            elif b.get("type") in ("image", "image_url", "file", "document", "audio"):
                raise BoundaryRefused("the request held an image or a file, which is never sent")
            elif b.get("type") not in ("thinking", "redacted_thinking"):      # signed, returned unread
                yield json.dumps(b, ensure_ascii=False) if "text" not in b else str(b["text"])
        for t in getattr(m, "tool_calls", None) or ():
            yield json.dumps(t["args"], ensure_ascii=False)
            yield from _leaves(t["args"])          # as written too: JSON hides line breaks and quotes


# ------------------------------------------------------------------------------ spending
class Ledger:
    """What one study has cost, on disk, so a restart does not reset the limit and everyone who spends counts together."""

    def __init__(self, path: Path | None, limit: float | None = None) -> None:
        self.path, self._usual, self._lock = path, limit, threading.RLock()
        self._rows: list[dict[str, Any]] = []
        self._size = 0
        self._now()                                    # a damaged file is said when the study opens, not when money is spent

    def _now(self) -> list[dict[str, Any]]:
        """Every row there is. Another window, or a build in a terminal, may have added some since."""
        with self._lock:
            size = self.path.stat().st_size if self.path is not None and self.path.is_file() else 0
            if self.path is not None and size != self._size:
                self._rows, self._size = files.rows(self.path), size
            return self._rows

    @property
    def limit(self) -> float:
        given = next((d["limit"] for d in reversed(self._now()) if "limit" in d), self._usual)
        return float(config()["spending_limit_usd"] if given is None else given)

    @property
    def spent(self) -> float:
        return sum(d.get("usd") or 0.0 for d in self._now())

    def set_limit(self, usd: float, at: str) -> None:
        if not 0 <= usd <= 100_000:
            raise ValueError("a spending limit is an amount in US$")
        self._write({"at": at, "limit": usd})

    def add(self, usd: float | None, **what: Any) -> None:
        self._write({"usd": usd, **what})

    def _write(self, d: dict[str, Any]) -> None:
        with self._lock:
            files.add_row(self.path, d) if self.path is not None else self._rows.append(d)


@dataclass
class Meter(BaseCallbackHandler):
    """Attached to a model for one run: checks each request, adds up what it used."""

    role: str
    model: str
    guard: Guard = field(default_factory=Guard)
    ledger: Ledger = field(default_factory=lambda: Ledger(None))
    calls: int = 0
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0, "cache_read": 0})
    usd: float | None = 0.0
    refused: list[str] = field(default_factory=list)

    raise_error = True          # a refusal must stop the call, not be logged beside it
    run_inline = True

    def on_chat_model_start(self, serialized: Any, messages: list[list[Any]], **kw: Any) -> None:
        # Instructions and tool descriptions ship with Panoscope. A sample's name in one of them is only a word there.
        ours = [json.dumps((kw.get("invocation_params") or {}).get("tools") or [], default=str),
                *(m.text for batch in messages for m in batch if isinstance(m, SystemMessage))]
        self.check(ours, (t for batch in messages for t in _texts(batch)))

    def check(self, ours: Iterable[str], theirs: Iterable[str]) -> None:
        """Before anything is sent: may it be paid for, and does it hold something that never goes to a model?"""
        _priced(self.model)
        if self.ledger.spent >= self.ledger.limit:
            raise OverBudget(f"this study's spending limit of US${self.ledger.limit:.2f} is reached; you can raise it under the conversation")
        ours = list(ours)
        for text in [*ours, *theirs]:
            if kind := self.guard.finds(text, names=text not in ours):
                self.refused.append(kind)
                raise BoundaryRefused(f"the request held {kind}, which is never sent to a model")
        self.calls += 1

    def on_llm_end(self, response: Any, **kw: Any) -> None:
        for gen in (g for gs in response.generations for g in gs):
            if u := getattr(getattr(gen, "message", None), "usage_metadata", None):
                self.used(u)

    def used(self, u: dict[str, Any]) -> None:
        """Count one answer, from the usage the provider reports."""
        self.tokens["input"] += u.get("input_tokens", 0)
        self.tokens["output"] += u.get("output_tokens", 0)
        self.tokens["cache_read"] += (u.get("input_token_details") or {}).get("cache_read", 0) or 0
        c = cost(self.model, u)
        self.usd = None if c is None or self.usd is None else self.usd + c
        self.ledger.add(c, role=self.role, model=self.model, tokens=u.get("total_tokens", 0))

    def __hash__(self) -> int:
        return id(self)


# -------------------------------------------------------------------------------- models
def _key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    k = os.getenv("ANTHROPIC_API_KEY", "")
    if k.startswith("sk-ant-oat"):
        raise NoModel("that is a subscription login, not an API key")
    if not k:
        raise NoModel("no model key is set (your own ANTHROPIC_API_KEY)")
    return k


def _make(role: str, s: Setting) -> BaseChatModel:
    if ":" in s.model:
        from langchain.chat_models import init_chat_model
        try:
            return init_chat_model(s.model, max_tokens=s.max_tokens)
        except (ImportError, ValueError) as e:             # its package is not installed, or nobody has such a provider
            raise NoModel(f"{s.model} cannot be used here: {e}") from e
    from langchain_anthropic import ChatAnthropic
    from panoscope.agents.registry import agents
    extra = {"effort": s.effort} if s.effort else {}
    wait = max(10, min(300, 2 * agents()[role].limits["seconds"]))      # one call that hangs must not outlast its run
    return ChatAnthropic(model=s.model, api_key=_key(), max_tokens=s.max_tokens, max_retries=1 if wait < 120 else 2,
                         timeout=wait, **extra)


@dataclass
class Models:
    """Where agents get their models. Tests hand in scripted ones."""

    make: Callable[[str, Setting], BaseChatModel] = _make

    def get(self, role: str, guard: Guard | None = None, ledger: Ledger | None = None) -> tuple[BaseChatModel, Meter]:
        s = setting(role)
        model = self.make(role, s)
        meter = Meter(role, s.model, guard or Guard(), ledger or Ledger(None))
        model.callbacks = [*(model.callbacks or []), meter]
        return model, meter

    def why_not(self) -> str:
        """Empty when a model can be used; otherwise the reason, for the biologist."""
        if self.make is not _make:
            return ""
        try:
            used = {setting(r).model for r in config()["roles"]}
            for model in sorted(used):
                _priced(model)
            if any(":" not in m for m in used):
                _key()
        except NoModel as e:
            return str(e)
        return ""
