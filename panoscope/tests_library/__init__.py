"""The registry of approved tests. Adding one is a module with ``CARD`` and ``run``, and a line here."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Any

from panoscope.tests_library.base import (
    CannotRun, Card, Outcome, Rates, TestContext, TestResult,
)

__all__ = ["TESTS", "get", "for_analysis", "run",
           "CannotRun", "Card", "Outcome", "Rates", "TestContext", "TestResult"]

_NAMES = (
    "panel_capability", "neighbour_bleed", "mixture", "rival_markers", "same_cell",
    "replicate_agreement", "few_genes_drive_it", "set_overlap", "replicate_driven",
    "composition_shift", "shared_total", "chance_adjacency", "within_reach",
    "label_sensitivity", "pattern_within_type", "domain_or_cell_type",
)


@cache
def _load() -> dict[str, ModuleType]:
    """On first use, so importing a card or a result type does not import every test."""
    out = {}
    for n in _NAMES:
        m = import_module(f"panoscope.tests_library.{n}")
        if m.CARD.id != n:
            raise ValueError(f"{n}: card id is {m.CARD.id!r}")
        out[n] = m
    return out


def __getattr__(name: str):
    if name == "TESTS":
        return _load()
    raise AttributeError(name)


def get(name: str) -> ModuleType:
    try:
        return _load()[name]
    except KeyError:
        raise CannotRun(f"no approved test named {name!r}; known: {', '.join(_load())}") from None


def for_analysis(analysis: str) -> tuple[Card, ...]:
    return tuple(m.CARD for m in _load().values()
                 if "*" in m.CARD.analyses or analysis in m.CARD.analyses)


def run(name: str, ctx: TestContext, **params: Any) -> TestResult:
    """Run one approved test. Refuses unknown tests and undeclared or missing parameters."""
    m = get(name)
    unknown = set(params) - set(m.CARD.params)
    if unknown:
        raise CannotRun(f"{name} takes {', '.join(m.CARD.params) or 'no parameters'}; "
                        f"not {', '.join(sorted(unknown))}")
    missing = [p for p, what in m.CARD.params.items()
               if what.endswith("(required)") and params.get(p) in (None, "")]
    if missing:
        raise CannotRun(f"{name} needs {', '.join(missing)}")
    r = m.run(ctx, **{k: v for k, v in params.items() if v is not None})

    def written(text: str) -> str:
        for name in sorted(ctx.names, key=len, reverse=True):           # NKT_Cells before T_Cells
            text = text.replace(name, ctx.names[name])
        return text
    return replace(r, summary=written(r.summary), missing=tuple(map(written, r.missing)))
