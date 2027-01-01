"""What each agent returns. Typed, because prose cannot be checked.

Every field is required, even when it may be empty: a model can silently skip an
optional one. Limits a schema cannot carry (at most two next steps, three objections)
are enforced here on the way in, so breaking one is a failed answer, not a long one.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Typed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Statement(Typed):
    """One sentence of a reply."""

    kind: Literal["measured", "curated", "literature", "lab", "inference", "general", "talk"] = Field(
        description="measured, curated, literature, lab: name the evidence IDs and code writes the sentence. "
                    "inference: your reasoning from evidence or earlier statements. general: textbook knowledge, "
                    "not about this study. talk: a short courtesy with no science in it.")
    text: str = Field(description="For inference, general and talk. Never type a value. Empty for the other kinds, "
                                  "because code writes those.")
    direction: Literal["for", "against", "neutral"] = Field(
        description="Whether it speaks for or against the call being discussed.")
    about: list[str] = Field(description="Clusters this concerns, such as c8.")
    evidence: list[str] = Field(description="Evidence IDs, such as ERBB2@c1.")
    premises: list[int] = Field(description="For inference: positions of the earlier statements it rests on, from 0.")


class PositionChange(Typed):
    from_view: str
    to_view: str
    because: Literal["new_evidence", "biologist_knowledge"]
    evidence: list[str] = Field(description="For new_evidence: IDs not discussed before.")
    their_words: str = Field(description="For biologist_knowledge: what they said, word for word.")


class NextStep(Typed):
    text: str = Field(max_length=160, description="An offer in a few words. No values.")
    action: Literal["run_test", "start_investigation", "ask_literature", "ask_challenger", "show_label", "decide"]


class Reply(Typed):
    """The only way to answer the biologist."""

    statements: list[Statement]
    position_change: PositionChange | None = Field(description="Only when your view of a call has changed.")
    next_steps: list[NextStep] = Field(max_length=2, description="At most two, or none.")


class ClaimVerdict(Typed):
    words_at_fault: str = Field(description="The words that go too far, or empty.")
    verdict: Literal["supported", "overstated", "not_supported", "cannot_judge"]


class Objection(Typed):
    kind: Literal["not_measured", "wording", "depends_on_doubtful_call", "technical", "rival", "sample"]
    text: str
    evidence: list[str] = Field(min_length=1, description="Evidence IDs it rests on.")
    settled_by: str = Field(description="What would settle it: a test ID, or an experiment.")
    withdraw_if: str = Field(description="The result that would make you withdraw it.")
    matters: Literal["most", "some", "little"]


class Objections(Typed):
    objections: list[Objection] = Field(max_length=3)
    no_material_objection: bool


class LiteratureFindings(Typed):
    """The quotes themselves are submitted by a tool; this closes the run."""

    gap: str = Field(description="What the corpus does not cover, or empty.")
    looked_for_both_sides: bool


class ReviewItem(Typed):
    why: str
    cluster: str


class AuditFlags(Typed):
    """The flags themselves are submitted by a tool; this closes the run."""

    review_order: list[ReviewItem]
    considered: list[str] = Field(description="Every cluster looked at, including the settled ones.")


class InvestigationEntries(Typed):
    """The entries themselves are submitted by tools; this closes the run."""

    note: str = Field(description="Anything the biologist should know about how it went, or empty.")
    finished: bool


class MappingReport(Typed):
    """The mapping itself is submitted by a tool; this closes the run."""

    ask_a_person: list[str] = Field(description="What the files cannot say: units, controls, which samples share a "
                                                "donor. Empty when nothing is in doubt.")
    ready: bool
