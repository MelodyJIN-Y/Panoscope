"""What one run may touch, and what it leaves behind.

A tool reaches the study only through its desk. The desk is made by code for one study,
one role and one case, so nothing an agent writes can name another study, another case or
a file. Nothing here can save a decision, a note, a band or ``verify``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from panoscope.agents.evidence import Book
from panoscope.analyses import ANALYSES
from panoscope.cases.bench import Bench, now
from panoscope.cases.store import OVERTAKEN, STUDY, Case, CaseError
from panoscope.data.study import Study


def _nothing(_event: dict[str, Any]) -> None:
    return None


@dataclass
class Desk:
    role: str
    study: Study | None = None                           # None only while a study is being loaded
    book: Book | None = None                             # what THIS reader may see
    bench: Bench | None = None
    analysis: str = "marker-analysis"
    subject: str = ""                                    # the cluster (or pair) this is about
    case: Case | None = None
    corpus: Any = None                                   # corpus.store.Corpus, Literature Reviewer only
    folder: Path | None = None                           # Data Converter only
    start: Callable[[str, dict[str, Any]], str] | None = None      # the app's background runner, Case Lead only
    emit: Callable[[dict[str, Any]], None] = _nothing    # one line per step, for the person watching
    # left behind, for code to check and store
    cards: list[dict[str, Any]] = field(default_factory=list)       # drafts only the biologist can confirm
    requests: list[dict[str, Any]] = field(default_factory=list)    # tests asked for by a Challenger or Auditor
    flags: list[dict[str, Any]] = field(default_factory=list)
    opened: set[str] = field(default_factory=set)        # papers read in this run
    searches: list[Any] = field(default_factory=list)    # corpus.retrieve.Retrieval, one for each search of the papers
    quoted: dict[str, str] = field(default_factory=dict)            # quotes given for this question, and how each bears on it
    sought: dict[str, None] = field(default_factory=dict)           # genes those searches named, by their symbol here
    may_finish: bool = False
    mapping: Any = None                                  # convert.FormatMapping
    tried: tuple[Any, ...] = ()                          # convert.ConversionCheck, from the last try
    said: str = ""                                       # what the biologist just typed, Case Lead only
    told: str = ""                                       # everything they typed in this conversation, Case Lead only
    offered: bool = False                                # the last answer offered to show the supplied call
    without: frozenset[str] = frozenset()                # parts left out, for the evaluation only
    worked_on: dict[str, Case] = field(default_factory=dict)        # every case this run asked for, by id

    def about(self, unit: str, analysis: str = "") -> "Case":
        """The open case on a cluster, opened by code when there is none. One that was changed after it was written can never
        be signed, so a new one continues it."""
        analysis = analysis or self.analysis
        case = self.case
        if case is None or (case.subject, case.analysis) != (unit, analysis):
            case = Case.latest(self.study.id, unit, analysis)
            if case is None or case.signed or case.broken_at() is not None or case.opened["evidence"] != self.book.fingerprint:
                case = self.open(unit, analysis, case.id if case else "")
        self.worked_on[case.id] = case
        return case

    def open(self, unit: str, analysis: str, continues: str = "") -> "Case":
        """A new case on the results as they were read here. When those have changed since, it would come after a case on the new
        ones and take its place."""
        if not self.book.stands:
            raise CaseError(OVERTAKEN)
        return Case.open_new(self.study.id, unit, analysis, evidence=self.book.fingerprint, at=now(), by=self.role,
                             continues=continues, without=self.without)

    @property
    def page(self) -> str:
        """What work started from here is about when nobody names a cluster. Only a cell type always needs one."""
        return self.subject or ("" if self.analysis == "marker-analysis" else STUDY)

    @property
    def question(self) -> str:
        return ANALYSES[self.analysis].question
