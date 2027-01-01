"""The approved tests: what one is, what it is handed, and what it may return.

A test asks ONE question that could undermine a result ("is this signal bleeding in from
the cells next door?") and answers ``supports`` (the doubt), ``argues_against`` (the
doubt) or ``cannot_tell``. It is deterministic, versioned, and declares when it cannot
answer. It never changes a method's number, and nothing it returns can raise a band.

A test ships only with planted cases showing how often it is right, wrong and unable to
tell; the measured rates live on its card (:attr:`Card.rates`), never typed by hand
without the run that produced them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Mapping, Protocol

import pandas as pd


class Outcome(StrEnum):
    """About the DOUBT the test addresses, not about the call."""

    SUPPORTS = "supports"
    ARGUES_AGAINST = "argues_against"
    CANNOT_TELL = "cannot_tell"


@dataclass(frozen=True, slots=True)
class Rates:
    """Measured on planted cases by ``evals/test_library``; ``None`` means not measured."""

    planted: int                 # cases where the doubt was true
    clean: int                   # cases where it was not
    caught: int                  # planted -> supports
    false_alarms: int            # clean -> supports
    unable: int                  # either -> cannot_tell
    source: str = ""             # the run that produced them

    def sentence(self) -> str:
        return (f"On planted cases it caught {self.caught} of {self.planted}, raised a false alarm "
                f"on {self.false_alarms} of {self.clean} clean ones, and could not tell on {self.unable} of all "
                f"{self.planted + self.clean}.")


@dataclass(frozen=True, slots=True)
class Card:
    """What a person reviews before a test may be used."""

    id: str                      # names the doubt: neighbour_bleed, replicate_driven
    version: str
    question: str                # one plain sentence
    analyses: tuple[str, ...]    # analysis ids it serves; ("*",) for all
    needs: tuple[str, ...]       # data it cannot run without: cells, expression, labels, ...
    params: Mapping[str, str]    # name -> what it is; required ones end in "(required)"
    cannot_answer: str           # when it returns cannot_tell
    can_mislead: str             # how it can be wrong
    rates: Rates | None = None


@dataclass(frozen=True, slots=True)
class TestResult:
    __test__ = False             # not a pytest class

    test: str
    version: str
    subject: str                 # what it was run on, as text: "c8", "GZMB in c8", "c8 vs c6"
    outcome: Outcome
    summary: str                 # one or two plain sentences, written by code
    numbers: tuple[tuple[str, float], ...] = ()     # SORTED (name, value)
    missing: tuple[str, ...] = ()                   # what would let it answer
    settings: tuple[tuple[str, str], ...] = ()      # thresholds, distances, seed

    def __post_init__(self) -> None:
        object.__setattr__(self, "numbers", tuple(sorted(self.numbers)))
        object.__setattr__(self, "settings", tuple(sorted(self.settings)))
        if self.outcome is Outcome.CANNOT_TELL and not self.missing:
            raise ValueError(f"{self.test}: cannot_tell must say what is missing")


class CannotRun(ValueError):
    """The request itself is wrong (unknown cluster or gene, missing parameter)."""


@dataclass(frozen=True)
class TestContext:
    """Everything a test may read. Plain tables, so a planted case is easy to build.

    Tables a study does not have are ``None``; the test then answers ``cannot_tell`` and
    names the table. No test opens a file.
    """

    __test__ = False

    units: tuple[str, ...]                          # clusters
    cells: pd.DataFrame | None = None               # cell_id, cluster, x, y (micrometres) [, sample]
    expression: pd.DataFrame | None = None          # cell_id + one column per measured gene (may be a subsample of cells)
    labels: Mapping[str, str] = field(default_factory=dict)          # unit -> cell type
    canonical: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # cell type -> marker genes
    state: Callable[[str, str], str] | None = None  # (gene, unit) -> MeasuredState value
    detail: Callable[[str], str] | None = None      # gene -> "observed_in:c1" | "off_panel" | "no_signal" | "control"
    gene_sets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # set -> measured member genes
    set_scores: pd.DataFrame | None = None          # unit, gene_set, score, leading_edge (tuple) [, usable, size: counts of its genes; left_out: those not counted]
    by_sample: pd.DataFrame | None = None           # sample, condition, unit, gene, value (per-sample effect or mean)
    abundance: pd.DataFrame | None = None           # sample, condition, unit, n_cells
    domains: pd.DataFrame | None = None             # cell_id, domain
    samples: tuple[str, ...] = ()
    doubtful: frozenset[str] = frozenset()          # units whose call is undecided or flagged
    rows: Mapping[str, pd.DataFrame] = field(default_factory=dict)   # other method output, by analysis id
    names: Mapping[str, str] = field(default_factory=dict)           # cell type or gene set -> how a sentence writes it
    logged: bool = True                             # expression holds logged amounts; False when the study does not say on what scale it is


class LibraryTest(Protocol):
    CARD: Card

    def run(self, ctx: TestContext, **params: Any) -> TestResult: ...
