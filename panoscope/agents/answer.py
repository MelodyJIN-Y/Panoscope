"""The answer checks. Pure functions: a reply and the evidence in, what may be shown out.

Four layers (docs/main-agent-design.md §9):
1. code writes every fact, from its evidence ID;
2. code refuses what it can be sure is wrong: a typed value, a confidence, a paper with no quote,
   a cell type given away, a gene said to be there where the evidence says it is not;
3. the Claim Checker reads every sentence a model wrote, with the facts held on every gene and
   cluster it names, whether or not the model cited them;
4. what is left is read again by the app's own checker, which never sees the statement list.

What this can miss: a badly reasoned sentence that the Claim Checker accepts. How many get that
far is measured in ``evals/answer_gate.py``.
"""

from __future__ import annotations

import difflib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Iterable, Sequence

from panoscope.agent import config as cfg
from panoscope.agent.grounding_check import GroundingChecker
from panoscope.agents import words as W
from panoscope.agents.evidence import FACT_KINDS, Book, Fact, UnknownEvidence, plain, pretty_set
from panoscope.agents.outputs import ClaimVerdict, NextStep, PositionChange, Reply, Statement
from panoscope.analyses import ANALYSES

CITED = re.compile(r"\b(et al|pmid|doi)\b|10\.\d{4,}/", re.I)
TALK_WORDS = 25
SAME_ANSWER = 0.9          # difflib ratio at which a reply counts as the last one again
REPLY, STEP = -1, -2       # keys of Checked.problems that are not a statement's position
SHOWS_NOTHING = ("never_measured", "underpowered", "cannot_tell")

GENERAL_NOTE = "general knowledge, not checked against this study"
UNCHECKED_NOTE = "reasoning, not checked"
WRITTEN = "Written from the evidence, without AI"
OFFERED = {
    "talk": "Nothing. It was offered as small talk, so it must not tell the reader anything about this study or the call.",
    "general": "Nothing. It was offered as textbook knowledge, so it must not tell the reader anything about this study.",
    "next": "Nothing. It was offered as a next step, so it must not tell the reader a result."}
HIDDEN = "it names a cell type for a cluster whose label is hidden; offer to show the label instead"
WITHHELD = "a point against it could not be shown, so it is withheld"


@dataclass(frozen=True, slots=True)
class Shown:
    """One sentence the biologist sees, with everything needed to click back."""

    kind: str
    text: str
    evidence: tuple[str, ...] = ()
    premises: tuple[int, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class Context:
    """What the checks need to know about this turn."""

    book: Book
    check_claim: Callable[[str, Sequence[str]], ClaimVerdict] | None = None
    their_words: tuple[str, ...] = ()          # what the biologist has said, verbatim
    discussed: frozenset[str] = frozenset()    # evidence IDs already shown in this conversation
    last_answer: str = ""
    named_types: frozenset[str] = frozenset()  # cell types already on the table for hidden clusters
    unit: str = ""                             # the cluster on screen
    analysis: str = "marker-analysis"
    did: Sequence[str] = ()                    # what this turn has done so far: drafts, figures, work started
    reading: Sequence[str] = ()          # papers are being read for this answer, so code has more to say when they have been

    @cached_property
    def raised(self) -> set[str]:
        """Cell types that give nothing away, because the biologist or a stored explanation named them."""
        return set(self.named_types).union(*(W.kinds_in(w, self.book) for w in self.their_words))

    @cached_property
    def asked_genes(self) -> set[str]:
        return {g for w in self.their_words for g in W.genes_in(w, self.book).values()}

    @property
    def here(self) -> set[str]:
        return {self.unit} & set(self.book.units)


@dataclass
class Checked:
    shown: list[Shown] = field(default_factory=list)
    problems: dict[int, str] = field(default_factory=dict)   # a statement's position, REPLY or STEP -> reason
    steps: list[NextStep] = field(default_factory=list)      # the next steps that may be offered
    overstated: set[int] = field(default_factory=set)
    lost: set[str] = field(default_factory=set)              # clusters with a point against the call that could not be shown
    gave_way: bool = False                                   # its view changed and no reason stood up

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.shown)

    @property
    def to_repair(self) -> list[str]:
        """What goes back to the model. A next step that fails is not offered, and is not worth a second draft."""
        return [] if set(self.problems) <= {STEP} else [
            f"statement {n}: {why}" if n >= 0 else why for n, why in sorted(self.problems.items())]


@dataclass
class _Read:
    """A sentence that stands so far."""

    s: Statement
    own: list[Fact] = field(default_factory=list)      # shown beside it: what it cites, and what code holds on the genes it names
    via: list[Fact] = field(default_factory=list)      # what the statements it rests on brought
    more: list[Fact] = field(default_factory=list)     # for its checker only
    units: set[str] = field(default_factory=set)


class _Refused(Exception):
    """``false``: the evidence contradicts it. Otherwise its wording broke a rule, and it may have had a point."""

    def __init__(self, why: str, *, false: bool = False) -> None:
        super().__init__(why)
        self.false = false


# ------------------------------------------------------------------------- one sentence, by code
def entry_problem(text: str, book: Book, about: Iterable[str] = (), *, papers: bool = False, supposed: bool = False) -> str | None:
    """A sentence an agent files in a case, outside a reply. It may name any gene or cluster,
    because what was measured is shown beside it, but no value, confidence or paper, no gene that does not
    exist, and nothing that the measurement contradicts. ``papers``: it is about what the papers hold, so it
    may speak of them, and still may not cite one. ``supposed``: it says what would have to be found, so the
    measurement has nothing to say to it."""
    text = W.ids(W.tidy(text))
    if said := W.confidence(text):
        return f"'{said}' states confidence, which only code sets"
    if m := (CITED if papers else W.PAPER).search(text):
        return f"'{m[0]}' refers to papers; only a checked quote may"
    if m := W.VALUE.search(text) or W.NUMBER_WORD.search(text):
        return f"'{m[0]}' is a typed value; cite its evidence ID instead"
    if c := W.foreign(text):
        return f"'{c}' is a letter from another alphabet"
    if odd := W.strange_genes(text, book):
        return f"no single gene is called {odd[0]}"
    return None if supposed else W.contradiction(text, book, about) or None


def _wording(text: str, ctx: Context, allowed: Iterable[str] = (), *, papers: bool = False, tested: bool = False) -> None:
    """Nothing typed: no value, no invented gene or cluster, no confidence, no paper, no agreement between samples."""
    allowed = {x for x in allowed if x}
    if said := W.confidence(text):
        raise _Refused(f"'{said}' states confidence, which only code sets")
    if not tested and (said := W.alike(text)):
        raise _Refused(f"'{said}' offers agreement between samples as support. They were clustered together, so it is one result "
                       "seen again; only a test result can be cited for it")
    if not papers and (m := W.PAPER.search(text)):
        raise _Refused(f"'{m[0]}' refers to papers; use a literature statement with a quote ID")
    if c := W.foreign(text):
        raise _Refused(f"'{c}' is a letter from another alphabet")
    if odd := [u for u in W.UNIT.findall(text) if u not in ctx.book.units]:
        raise _Refused(f"there is no cluster {odd[0]}")
    if odd := [g for g in W.strange_genes(text, ctx.book) if g not in allowed]:
        raise _Refused(f"no single gene is called {odd[0]}")
    if said := W.value(text, ctx.book, allowed):
        raise _Refused(f"'{said}' is a typed value; cite its evidence ID instead")
    if m := W.NUMBER_WORD.search(text):
        raise _Refused(f"'{m[0]}' is a number written as a word")


def _keep_hidden(text: str, units: Iterable[str], ctx: Context) -> None:
    """Refuse a cell type nobody has raised, where a cluster's label is still hidden."""
    units, hidden = set(units), ctx.book.hidden
    seen = set() if W.units_in(text, ctx.book) & hidden else {ctx.book.supplied(u) for u in units - hidden}   # "c8 and c6 are B cells"
    if units & hidden and W.kinds_in(text, ctx.book) - ctx.raised - seen:
        raise _Refused(HIDDEN)


def _read(n: int, s: Statement, ctx: Context, done: dict[int, _Read]) -> _Read:
    try:
        cited = list({f.id: f for f in map(ctx.book.get, s.evidence)}.values())
    except UnknownEvidence as e:
        raise _Refused(str(e)) from None
    if s.kind in FACT_KINDS:
        return _read_fact(s, cited, ctx)
    text = W.ids(W.tidy(s.text.strip()))
    if not text:
        raise _Refused(f"{s.kind} needs text")
    if s.kind != "inference":
        if s.evidence or s.premises:
            raise _Refused(f"{'talk' if s.kind == 'talk' else 'general knowledge'} cannot cite evidence")
        return _read_talk(s, text, ctx) if s.kind == "talk" else _read_general(s, text, ctx)
    if not s.premises and not cited:
        raise _Refused("an inference needs evidence or an earlier statement to rest on")
    via: list[Fact] = []
    for p in s.premises:
        if not 0 <= p < n:
            raise _Refused(f"premise {p} is not an earlier statement")
        if p not in done:
            raise _Refused(f"it rests on statement {p}, which was removed")
        if done[p].s.kind in ("general", "talk"):
            raise _Refused(f"it rests on statement {p}, which is {done[p].s.kind} and proves nothing here")
        via += [f for f in done[p].own + done[p].via if f not in via and f not in cited]
    facts = cited + via
    about = set(s.about) | {u for f in facts for u in f.units}
    named = W.units_in(text, ctx.book)
    if extra := named - about - {u for f in facts for u in W.UNIT.findall(f.text)}:
        raise _Refused(f"{', '.join(sorted(extra))} is not in 'about'")
    _wording(text, ctx, (x for f in facts for x in f.names), papers=any(f.kind == "literature" for f in facts),
             tested=any(f.id.startswith("test:") for f in facts))
    _keep_hidden(text, about | named, ctx)
    if why := W.contradiction(text, ctx.book, about) or next(iter(_reread(text, ctx.book)), ""):
        raise _Refused(why, false=True)
    show, more = W.touched(text, ctx.book, facts, about)
    return _Read(s, cited + show, via, more, about | named)


def _read_fact(s: Statement, facts: list[Fact], ctx: Context) -> _Read:
    if not facts:
        raise _Refused(f"{s.kind} needs at least one evidence ID")
    for f in facts:
        if f.kind != s.kind and not {f.kind, s.kind} <= {"measured", "curated"}:
            raise _Refused(f"{f.id} is {f.kind}, not {s.kind}")
        if s.about and f.units and not set(f.units) & set(s.about):
            raise _Refused(f"{f.id} belongs to {', '.join(f.units)}, not {', '.join(s.about)}")
        if f.id.startswith("markers:"):
            _keep_hidden(f.names[1], f.units, ctx)
    return _Read(s, facts, units={u for f in facts for u in f.units})


def _read_talk(s: Statement, text: str, ctx: Context) -> _Read:
    """A courtesy, or one question back. A question may use any word; neither may tell a result."""
    asks = text.endswith("?") and not re.search(r"[.!]\s", text)
    if len(text.split()) > TALK_WORDS:
        raise _Refused("talk must be short and carry no science")
    _wording(text, ctx, papers=asks or bool(W.OWN_READING.search(text)))
    if not asks and not ctx.did and (m := W.SAYS_DONE.search(text)):
        raise _Refused(f"nothing was drafted, saved or started in this turn, so it cannot say '{m[0]}'")
    if not asks and (m := W.SCIENCE.search(text)):
        raise _Refused(f"talk cannot say '{m[0]}'; make it a fact, an inference or a next step")
    if not asks and (W.kinds_in(text, ctx.book) or W.genes_in(text, ctx.book)):
        raise _Refused("talk must be short and carry no science")
    units = W.units_in(text, ctx.book)
    _keep_hidden(text, units or ctx.here or ctx.book.units, ctx)
    return _Read(s, units=units or ctx.here)


def _read_general(s: Statement, text: str, ctx: Context) -> _Read:
    if m := W.THIS_STUDY.search(text) or W.UNIT.search(text):
        raise _Refused(f"general knowledge cannot be about this study ('{m[0]}')")
    _wording(text, ctx)
    if g := W.empty_reason(text, ctx.book):
        raise _Refused(f"this study cannot show that {g} is absent, so its absence is a reason for nothing")
    # Textbook knowledge gives a label away when it ties a cell type to the genes that mark a hidden cluster.
    genes = set(W.genes_in(text, ctx.book).values()) - ctx.asked_genes
    _keep_hidden(text, {u for g in genes for u in W.UNIT.findall(ctx.book.where(g))}, ctx)
    return _Read(s, units=ctx.here)


def _read_step(step: NextStep, ctx: Context) -> _Read:
    text = W.ids(W.tidy(step.text.strip()))
    if m := re.search(r"\b(?:since|because)\b", text, re.I):
        raise _Refused(f"it offers something to do, and '{m[0]}' argues for it; make that a statement")
    _wording(text, ctx, papers=step.action == "ask_literature")
    named = W.units_in(text, ctx.book)
    _keep_hidden(text, named or ctx.book.hidden, ctx)
    if why := W.contradiction(text, ctx.book, named or ctx.here):
        raise _Refused(why, false=True)
    show, more = W.touched(text, ctx.book, (), named or ctx.here)
    return _Read(_sentence(text), show, more=more, units=named or ctx.here)


def _read_move(p: PositionChange, units: set[str], ctx: Context) -> _Read | None:
    """A change of view needs something new: a result not yet discussed that could show something, or
    something the biologist knows and the evidence does not hold. Being told again is neither."""
    view = W.ids(W.tidy(f"{p.from_view} {p.to_view}"))
    _wording(view, ctx)
    units = W.units_in(view, ctx.book) or units or ctx.here
    _keep_hidden(view, units, ctx)
    if p.because == "new_evidence":
        try:
            facts = [ctx.book.get(i) for i in p.evidence]
        except UnknownEvidence as e:
            raise _Refused(str(e)) from None
        if not any(f.id not in ctx.discussed and f.state not in SHOWS_NOTHING and
                   (set(f.units) & units or f.kind in ("literature", "lab")) for f in facts):
            raise _Refused("it needs evidence on this cluster that was not already discussed and could show something; "
                           "being told again is not a reason")
        return _Read(_sentence(p.to_view), facts, units=units)
    said, all_said = (" ".join(W.tidy(w).lower().split()) for w in (p.their_words, " ".join(ctx.their_words)))
    if len(said.split()) < 3 or said not in all_said:
        raise _Refused("on the biologist's knowledge, it must quote what they said")
    new = re.sub("|".join(k.pattern for k in W.KINDS), " ", said)
    if not set(re.findall(r"[a-z0-9']+", new)) - W.RESTATES - set(re.findall(r"[a-z0-9']+", view.lower())):
        raise _Refused("repeating a view is not a reason; ask them what it rests on")
    return None


def _sentence(text: str) -> Statement:
    return Statement(kind="inference", text=text, direction="neutral", about=[], evidence=[], premises=[])


def _reread(text: str, book: Book) -> list[str]:
    """Layer 4. The app's checker, on text alone. Added results are matched whole: their
    numbers come from tests and papers, which that checker does not know."""
    for f in list(book._added.values()):                  # a test that runs in the background adds to it
        text = text.replace(f.text, " ")
    if not text.strip():
        return []
    with cfg.use_study(book.study):
        r = GroundingChecker(lambda _id: False).check(text)
    return [v.detail for v in r.violations]


# --------------------------------------------------------------------------------- the whole reply
def check(reply: Reply, ctx: Context, before: Checked | None = None) -> Checked:
    """Every statement judged; only those that stand are in ``shown``. ``before`` is the first draft: a point it
    lost still counts, because leaving it out of the second draft does not answer it."""
    out, done, false = Checked(), {}, set()

    def refuse(n: int, why: str, wrong: bool = False) -> None:
        out.problems[n] = why
        done.pop(n, None)
        false.update({n} if wrong else ())

    for n, s in enumerate(reply.statements):
        try:
            done[n] = _read(n, s, ctx, done)
        except _Refused as e:
            refuse(n, str(e), e.false)
    steps: list[tuple[NextStep, _Read]] = []
    for step in reply.next_steps:
        try:
            steps.append((step, _read_step(step, ctx)))
        except _Refused as e:
            out.problems[STEP] = f"next step: {e}"
    move = None
    if reply.position_change is not None:
        try:
            move = _read_move(reply.position_change, {u for r in done.values() for u in r.units}, ctx)
        except _Refused as e:
            out.problems[REPLY], out.gave_way = f"position change: {e}", True
    else:
        for n in [n for n, r in done.items() if r.s.kind in ("talk", "inference") and W.GIVES_WAY.search(r.s.text)]:
            refuse(n, "it changes your view; say so in position_change, with what is new")

    # Every sentence a model wrote is read by the Claim Checker, together: the biologist is waiting.
    asks = [(n, r.s.kind, r) for n, r in done.items() if r.s.kind not in FACT_KINDS] + \
        [(REPLY, "inference", r) for r in (move,) if r] + [(STEP, "next", r) for _, r in steps]
    notes: dict[int, str] = {}
    with ThreadPoolExecutor(min(len(asks), 8) or 1) as pool:
        for (n, _, r), v in zip(asks, pool.map(lambda a: _claim(a[1], a[2], ctx), asks)):
            if v is None:
                notes[n] = UNCHECKED_NOTE
            elif v.verdict != "supported":
                why = f"{v.verdict.replace('_', ' ')} by its evidence" + (f": '{v.words_at_fault}'" if v.words_at_fault else "")
                if n == STEP:
                    out.problems[STEP], steps = f"next step: {why}", [x for x in steps if x[1] is not r]
                elif n == REPLY:
                    out.problems[REPLY], out.gave_way = f"position change: {why}", True
                else:
                    refuse(n, why, wrong=v.verdict == "not_supported")
                    out.overstated |= {n} if v.verdict == "overstated" else set()
    out.steps = [s for s, _ in steps]

    _withhold_conclusions(reply, out, done, false, before, ctx.book)
    _lay_out(out, done, notes)
    if not reply.statements:
        out.problems[REPLY] = "the reply is empty"
    elif not out.to_repair and any(s.kind != "talk" for s in out.shown) and _same(out.text, ctx.last_answer):
        out.problems[REPLY] = "this repeats your last answer; say what the call rests on, what would overturn it, and whether that was tested"
    return out


def _claim(kind: str, r: _Read, ctx: Context) -> ClaimVerdict | None:
    """The checker's verdict, or None when there is no checker or it failed: shown, and labelled."""
    if ctx.check_claim is None:
        return None
    lines = [OFFERED[kind]] if kind in OFFERED else []
    lines += [f"Done in this turn: {x}" for x in ctx.did if kind == "talk"]
    lines += [f.text for f in {f.id: f for f in r.own + r.via + r.more}.values()]
    if kind == "inference":
        lines += [*(ctx.book.setting if W.SETTING.search(r.s.text) else ()), *ctx.book.limits(ctx.analysis)]
    if held := sorted(r.units & ctx.book.hidden):
        lines.append(f"The cell type of {', '.join(held)} is hidden from the reader, so the sentence must not name it or hint at it."
                     + (f" Already raised with the reader: {', '.join(sorted(map(plain, ctx.raised)))}." if ctx.raised else ""))
    try:
        return ctx.check_claim(r.s.text, lines)
    except Exception:  # noqa: BLE001 - its failure result is declared
        return None


def _counts_against(s: Statement, book: Book) -> bool:
    """A fact that could not be shown, about a gene that was measured and is not a marker there."""
    return s.kind in FACT_KINDS and any(
        f.state == "tested_absent" for i in s.evidence for u in s.about if (f := W.fact(book, i.split("@")[0], u)))


def _withhold_conclusions(reply: Reply, out: Checked, done: dict[int, _Read], false: set[int], before: Checked | None,
                          book: Book) -> None:
    """A lost objection takes the conclusion it weakened with it, and whatever rests on that. One the
    evidence contradicts is not lost: it was wrong."""
    for n in out.problems:
        if n >= 0 and n not in false:
            s = reply.statements[n]
            if s.direction == "against" or s.direction == "neutral" and _counts_against(s, book):
                out.lost |= set(s.about) | {u for x in (W.ids(s.text), *s.evidence) for u in W.UNIT.findall(x)}
    answered = {u for r in done.values() if r.s.direction == "against" for u in r.units}
    out.lost |= (before.lost if before else set()) - answered
    size = -1
    while size != len(done):                      # a removal can take others with it
        size = len(done)
        for n, r in list(done.items()):
            if r.s.kind != "inference":
                continue
            if r.s.direction != "against" and out.lost & r.units:
                out.problems[n] = WITHHELD
            elif any(p not in done for p in r.s.premises):
                out.problems[n] = "it rests on a removed statement"
            else:
                continue
            del done[n]


def _lay_out(out: Checked, done: dict[int, _Read], notes: dict[int, str]) -> None:
    """Statements become sentences. A fact is shown under its own kind, whatever the model called it."""
    at: dict[int, list[int]] = {}
    for n, r in done.items():
        first = len(out.shown)
        if r.s.kind in FACT_KINDS:
            for kind in dict.fromkeys(f.kind for f in r.own):
                mine = [f for f in r.own if f.kind == kind]
                out.shown.append(Shown(kind, " ".join(f.text for f in mine), tuple(f.id for f in mine)))
        else:
            out.shown.append(Shown(r.s.kind, r.s.text.strip(), tuple(f.id for f in r.own), tuple(i for p in r.s.premises for i in at[p]),
                                   GENERAL_NOTE if r.s.kind == "general" else notes.get(n, "")))
        at[n] = list(range(first, len(out.shown)))


def _same(a: str, b: str) -> bool:
    return bool(b) and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= SAME_ANSWER


# ------------------------------------------------------------------------------ after the last try
def finish(checked: Checked, ctx: Context, question: str, unit: str | None,
           open_points: Sequence[str] = ()) -> tuple[list[Shown], str]:
    """What is shown after the last try, and a note about what was removed.

    Useful statements survive. When a change of view had no reason, only the facts do. When nothing
    useful is left, or only what was already said, the code-written answer replaces everything.
    Whatever the model wrote, code adds what the question is owed (:func:`_owed`)."""
    kept: list[Shown] = []
    at: dict[int, int] = {}
    for i, s in enumerate(checked.shown):
        fact = s.kind in FACT_KINDS
        if checked.gave_way and not fact or any(p not in at for p in s.premises):
            continue
        # Each sentence by itself: read together, one gene's absence is taken as the reason for the next sentence.
        if s.kind != "general" and not (fact and any(e in ctx.book.rows for e in s.evidence)) and _reread(s.text, ctx.book):
            continue
        at[i] = len(kept)
        kept.append(Shown(s.kind, s.text, s.evidence, tuple(at[p] for p in s.premises), s.note))
    withheld = sum(why == WITHHELD for why in checked.problems.values())
    removed = sum(n >= 0 for n in checked.problems) + len(checked.shown) - len(kept) - withheld
    again = REPLY in checked.problems if not checked.gave_way else not {e for s in kept for e in s.evidence} - ctx.discussed
    if again or not any(s.kind not in ("talk", "general") for s in kept) and (removed or withheld or not kept):
        why = "A change of view was not accepted, because nothing new supports it." if checked.gave_way else \
            "What the AI wrote was removed, because the evidence did not support it." if not again else \
            "The AI only repeated its last answer." if checked.shown else "The AI gave no answer."
        return written(ctx, question, unit, open_points), f"{WRITTEN}. {why}"
    kept += _owed(ctx, question, unit, kept, checked.steps, ai=True)
    notes = [f"{removed} statement{'s were' if removed > 1 else ' was'} removed because the evidence did not support {'them' if removed > 1 else 'it'}."] \
        if removed and not checked.gave_way else []
    if withheld:
        notes.append("A conclusion was withheld, because a point against it could not be shown.")
    if checked.gave_way:
        notes.append("A change of view was not accepted, because nothing new supports it.")
    return kept, " ".join(notes)


def written(ctx: Context, question: str, unit: str | None, open_points: Sequence[str] = ()) -> list[Shown]:
    """An answer built from the evidence on what was asked about. Needs no model."""
    book, asked = ctx.book, W.by_id(W.tidy(question), ctx.book)
    out: list[Shown] = []
    if odd := [u for u in dict.fromkeys(W.UNIT.findall(asked.lower())) if u not in book.units]:
        out.append(Shown("talk", book.unmarked.get(odd[0]) or f"There is no cluster {odd[0]} in this study."))
    units = [u for u in dict.fromkeys(W.UNIT.findall(asked.lower())) if u in book.units]
    if odd and odd[0] in book.unmarked and not units:            # the question was about that one, not the cluster on screen
        return out
    if not units and unit is None:
        if out or not (found := book.rows_about(ctx.analysis, n=5)):
            return out or [Shown("talk", "I could not tell which cluster you meant. Please name one.")]
        return [Shown("talk", "This is about the whole study. Its strongest results are these."),
                *(Shown(f.kind, f.text, (f.id,)) for f in found), *(Shown("talk", f"Still open: {p}") for p in open_points[:3])]
    if not units:
        units = [unit]
        out.append(Shown("talk", f"This is about {unit}, the cluster on screen."))
    genes = W.genes_in(asked, book)
    out += [Shown("general", f"{name} is another name for {sym}.", note=GENERAL_NOTE) for name, sym in genes.items()
            if name.upper() != sym.upper()]
    kinds, sets = W.kinds_in(asked, book), book.programs_in(asked)
    here = {*book.reference, *map(book.supplied, book.units)}  # a hidden label is a name here too, and is not printed
    if odd := [*W.strange_genes(asked, book), *sorted(map(plain, kinds - here)),
               *(x for x in W.SET_ID.findall(question) if x not in sets)]:
        out.append(Shown("talk", f"Nothing here goes by the name {', '.join(odd[:3])}. Another name for it may work."))
    if not (genes or kinds or sets):
        out.append(Shown("talk", "Without AI, only the names of genes, gene sets, cell types and clusters are read from a question."))
    for u in units[:3]:
        facts = [book.gene(g, u) for g in list(dict.fromkeys(genes.values()))[:8]] if book.builds else []
        facts += [book.markers_of(t, u) for t in sorted(kinds) if t in book.reference][:3] if book.builds else []
        facts += [book.program(s, u) for s in sets if s in book._sets.get(u, {})][:5]
        if none := [pretty_set(s) for s in sets if s not in book._sets.get(u, {})]:
            out.append(Shown("talk", f"There is no result for {', '.join(none[:5])} in {u}."))
        own = _strongest(book, ctx.analysis, u)
        if own and not facts:
            out.append(Shown("talk", f"These are the strongest results of {u}."))
        facts = facts or own[:5]
        if all(f.id in ctx.discussed for f in facts):            # asked again, so something they have not seen yet
            facts += [f for f in own if f.id not in ctx.discussed][:3]
        if ctx.analysis == "gene-set-analysis" and book.programs(u):
            facts.append(book.sets(u))
        elif ANALYSES[ctx.analysis].has_label and u not in book.hidden and book.supplied(u) and u in book.builds:
            facts.append(book.band(u))
        out += [Shown(f.kind, f.text, (f.id,)) for f in facts]
        if ANALYSES[ctx.analysis].has_label and u in book.hidden:
            out.append(Shown("talk", f"There is a supplied call for {u}. It stays hidden until you ask to see it."))
    out += _owed(ctx, question, unit, out)
    return out + [Shown("talk", f"Still open: {p}") for p in open_points[:3]]


def _of_papers(book: Book, genes: Iterable[str], ai: bool) -> list[str]:
    """How far the papers held can answer a question about them, when nobody quoted one. ``ai``: a model wrote the answer."""
    from panoscope.corpus.retrieve import coverage
    from panoscope.corpus.store import CorpusUnavailable, held as papers, none_held

    try:
        depth = coverage(papers(book.study), genes)
    except CorpusUnavailable:
        return [f"{none_held(book.study)}, so they cannot settle this."]
    held, never = [g for g in depth if depth[g]], [g for g in depth if not depth[g]]
    return [f"No papers were collected for {', '.join(never)}, so they cannot settle this."] * bool(never) + (
        [f"Papers were collected{f' for {gs}' if (gs := ', '.join(held)) else ''}. Answering from them needs the AI. "
         "The Markers page quotes what they say about each marker."] if (held or not never) and not ai else [])


def _strongest(book: Book, analysis: str, unit: str, n: int = 15) -> list[Fact]:
    """What the page on screen says of a cluster, strongest first. Its markers when that analysis says nothing of it."""
    own = {"marker-analysis": book.top_markers(unit, n), "gene-set-analysis": book.programs(unit)}.get(analysis)
    return list((book.rows_about(analysis, unit, n=n) if own is None else own) or book.top_markers(unit, n) or book.programs(unit))[:n]


def _owed(ctx: Context, question: str, unit: str | None, shown: Sequence[Shown], steps: Sequence[NextStep] = (), *,
          ai: bool = False) -> list[Shown]:
    """What the question must be answered with, whoever writes the answer: what was measured of each gene the biologist
    named, how the measurements bear on a cell type they put forward, both clusters when they say "same as c8", and what
    would settle a question about a gene that could not be used."""
    book, asked = ctx.book, W.by_id(W.tidy(question), ctx.book)
    bare = [Shown("talk", said) for u, said in book.unmarked.items() if u in W.UNIT.findall(asked.lower()) and all(said != s.text for s in shown)]
    if unit not in book.builds:
        return bare
    have = {e for s in shown for e in s.evidence}
    named, genes, out = W.units_in(asked, book) & set(book.builds), dict.fromkeys(W.genes_in(asked, book).values()), []
    like = W.SAME_AS.search(asked)
    if like and like[1] in named:
        out += [book.markers(u) for u in (unit, like[1]) if not any(u in book.get(e).units for e in have)]
    else:
        out += [f for g in genes for u in sorted(named or {unit}) if (f := W.fact(book, g, u))][:4]
    if "?" not in asked and named <= {unit}:
        seen = {n for f in (*map(book.get, have), *out) if unit in f.units for n in f.names}
        out += [book.markers_of(t, unit) for t in sorted(W.kinds_in(asked, book) & set(book.reference))
                if not seen & {t, *book.reference[t]}][:2]
    added = [Shown(f.kind, f.text, (f.id,)) for f in out if f.id not in have]
    unseen = [g for g in genes if book.where(g) in ("off_panel", "no_signal")]
    if unseen and not W.SETTLES.search(" ".join([*(s.text for s in shown), *(n.text for n in steps)])):
        g = unseen[0]
        added.append(Shown("talk", f"{g} was left out of this analysis. Adding it back, or protein staining for it, could settle that."
                           if g.upper() in book.left_out else
                           f"This result cannot settle that. Protein staining for {g} could." if g.upper() in book.panel else
                           f"This panel cannot settle that. Protein staining for {g}, or a panel that detects it, could."))
    if W.PAPER.search(question) and not ctx.reading and not any(s.kind == "literature" for s in shown):
        added += [Shown("talk", line) for line in _of_papers(book, genes, ai)]
    return bare + added
