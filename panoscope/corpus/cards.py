"""Cards: what the corpus says per (gene, cell type) and per cell type, rendered by code.

Headline first (the in-window count at the study's modality), then in-window
statements with consensus and dissent both cited, then wider rungs, each labelled.
The study's own dataset papers render apart and are never counted. Absence reads as
``KeyState`` words it: thin only after a full search that ran to its end, never as novelty.
A card supplies no value to the measurement, and dissent is a display flag: it never
reaches ``verify``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Final

from panoscope.corpus.retrieve import KeyState, Support, key_state, key_states, type_key
from panoscope.corpus.store import WIDE, Corpus, QueryStatus, Statement

WINDOW: Final = ("W0", "W0*")
STUDY_MODALITY: Final = ("SAME_PLATFORM", "SAME")
NOT_COUNTED: Final = ("SAME_DATASET", "SPECIES_UNSTATED")
NAMED: Final = 12           # a cell type's card names this many genes; past that it counts them
RUNG_LABELS: Final = {
    "W1": "W1 the setting, no cell-type resolution",
    "W2": "W2 same tissue, other disease state or treatment",
    "W3": "W3 same cell type, other tissue",
    "W4": "W4 other species",
    "W5": "W5 in vitro",
}
READS_AS: Final = ("Literature topically relevant to this gene in this setting. It is not "
                   "confirmation that the marker works in this assay, and it supplies no "
                   "value to the measurement.")


@dataclass(frozen=True, slots=True)
class Card:
    cell_type: str
    platform: str
    state: KeyState
    papers: dict[str, str] = field(default_factory=dict)     # a paper -> whose it is, its tissue and its assay
    wide: dict[str, str] = field(default_factory=dict)       # a rung that was searched on purpose -> how much of it was taken

    @property
    def own(self) -> tuple[Statement, ...]:
        """This dataset's own papers: shown apart, never counted."""
        return tuple(s for s in self.state.statements if "SAME_DATASET" in s.flags)

    @property
    def window(self) -> tuple[Statement, ...]:
        return tuple(s for s in self.state.statements
                     if s.rung in WINDOW and "SAME_DATASET" not in s.flags)

    @property
    def consensus(self) -> tuple[Statement, ...]:
        return tuple(s for s in self.window if s.stance in ("supports", "qualifies"))

    @property
    def dissent(self) -> tuple[Statement, ...]:
        return tuple(s for s in self.window if s.stance == "argues_against")

    @property
    def widened(self) -> dict[str, tuple[Statement, ...]]:
        return {label: got for r, label in RUNG_LABELS.items()
                if (got := tuple(s for s in self.state.statements
                                 if s.rung == r and "SAME_DATASET" not in s.flags))}

    @property
    def headline(self) -> str:
        if self.state.state is not Support.FOUND:
            return self.state.reads_as
        counted = [s for s in self.window if not set(s.flags) & set(NOT_COUNTED)]
        k = len({s.uri for s in counted if s.modality_match in STUDY_MODALITY})
        line = (f"{k} in-window paper(s) at the study modality ({self.platform or 'this assay'})"
                f", {len({s.uri for s in counted})} in window in all")
        if self.own:
            line += (f"; {len({s.uri for s in self.own})} from this dataset's own papers "
                     "(not counted)")
        if self.state.gaps:
            line += f"; search incomplete ({'; '.join(self.state.gaps)})"
        return line

    def lines(self) -> list[str]:
        """The card as text: headline, in window, wider rungs, own dataset papers."""
        out = [self.headline]
        groups = [("In window, consensus", self.consensus), ("In window, dissent", self.dissent),
                  *((f"Widened to {label}", got) for label, got in self.widened.items()),
                  ("This dataset's own papers", self.own)]
        for title, got in groups:
            if got:
                out.append(f"{title}:")
                out += [cite(s, self.papers.get(s.uri, "")) for s in got]
        if self.wide:
            out.append("Searched wider, because too few papers here say something: "
                       + "; ".join(f"{RUNG_LABELS[r]} ({n})" for r, n in sorted(self.wide.items())) + ".")
        return out


def cite(s: Statement, paper: str = "") -> str:
    """One statement with its paper. ``paper`` says whose it is and where it was done: other tissue, or another
    assay, is no support from this one."""
    badges = "".join(f" [{f}]" for f in s.flags
                     if f in ("SPECIES_UNSTATED", "PREPRINT", "ABSTRACT_ONLY"))
    badges += " [LIGHT_SEARCH]" if s.depth == "light" else ""
    return (f'{s.gene} in {s.cell_type or "the tissue"}, {s.predicate.lower()}: '
            f'"{s.span}"{f" ({paper})" if paper else ""} [{s.uri}]{badges}')


def _papers(corpus: Corpus, state: KeyState) -> dict[str, str]:
    return {u: corpus.about(u) for u in dict.fromkeys(s.uri for s in state.statements)}


def _wide(corpus: Corpus, cell_type: str, gene: str = "") -> dict[str, str]:
    """What was searched outside the study's own setting for this type, for one gene or for all, and how much of it was
    taken: the newest few papers of however many there are."""
    c, sums = type_key(cell_type), {}
    for q in corpus.queries:
        if q.channel.startswith(WIDE) and type_key(q.cell_type) == c and gene in ("", q.gene) and q.status is not QueryStatus.NARROWED:
            of = sums.setdefault(q.channel[len(WIDE):], {}).setdefault(q.gene, [0, 0])
            of[0], of[1] = of[0] + q.retrieved, of[1] + q.total
    return {r: "; ".join(f"{g}: {f'the newest {n} of {total:,}' if n < total else total or 'no'} paper{'s' * (total != 1)}"
                         for g, (n, total) in by.items()) for r, by in sums.items()}


def card(corpus: Corpus, gene: str, cell_type: str, platform: str = "") -> Card:
    state = key_state(corpus, gene, cell_type)
    return Card(cell_type, platform, state, _papers(corpus, state), _wide(corpus, cell_type, gene))


def cell_type_card(corpus: Corpus, cell_type: str, platform: str = "") -> Card:
    """Every gene's statements about one cell type in this tissue, gaps unioned. "Nothing
    found" needs every gene searched to its end, and is only as deep as the shallowest."""
    c = type_key(cell_type)
    genes = tuple(dict.fromkeys(q.gene for q in corpus.queries
                                if type_key(q.cell_type) == c and q.gene))
    states = key_states(corpus, genes, cell_type)
    found = tuple(s for k in states for s in k.statements)
    state = (Support.FOUND if found else Support.NONE_FOUND if states and all(
        k.state is Support.NONE_FOUND for k in states) else Support.NOT_BUILT)
    depths = {k.depth for k in states}
    if len(genes) <= NAMED:
        named = ", ".join(genes)
        gaps = tuple(dict.fromkeys(f"{k.gene}: {g}" for k in states for g in k.gaps))
    else:
        named = f"{len(genes)} genes"
        gaps = tuple(f"{g} for {n} gene(s)" for g, n in Counter(
            re.sub(r"^\d+ ", "", g) for k in states for g in k.gaps).most_common())
    key = KeyState(named, cell_type, state, found, gaps, "light" if "light" in depths else next(iter(depths), ""))
    return Card(cell_type, platform, key, _papers(corpus, key), _wide(corpus, cell_type))


def note(c: Card, corpus: Corpus) -> dict:
    """A notes-file entry from a card: summary, first cited pmid, the card lines.

    ``verify`` is always False here: literature, dissent included, never sets it (D1).
    """
    first = next(iter(c.consensus or c.dissent), None)   # never this dataset's own paper
    rec = next(iter(corpus.find(first.uri)), None) if first else None
    pmid = first.uri[5:] if first and first.uri.startswith("pmid:") else None
    summary = c.headline + (f'. "{first.span}"' if first else "")
    if first and not pmid:
        summary += f" [{first.uri}]"        # a pmcid:/doi: paper is still named
    if c.dissent and first is not c.dissent[0]:
        summary += f' Dissent: "{c.dissent[0].span}" [{c.dissent[0].uri}]'
    return {
        "summary": summary,
        "pmid": pmid,
        "citation": ({"pmid": pmid, "title": rec.title, "authors": rec.authors,
                      "year": rec.year} if rec and pmid else None),
        "verify": False,
        "dissent": len(c.dissent),
        "card": c.lines(),
        "reads_as": READS_AS,
    }


def stance_toward(corpus: Corpus, genes: tuple[str, ...], cell_type: str
                  ) -> tuple[tuple[Statement, ...], tuple[Statement, ...], tuple[KeyState, ...]]:
    """(agree, dissent, key states) toward a call of ``cell_type`` on ``genes``, at read time.

    In-window statements only; the study's own dataset papers never count either way.
    """
    cards = [Card(cell_type, "", k) for k in key_states(corpus, genes, cell_type)]
    return (tuple(s for c in cards for s in c.consensus),
            tuple(s for c in cards for s in c.dissent), tuple(c.state for c in cards))
