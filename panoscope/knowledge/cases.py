"""Similar past cases: where to look, never why (docs/memory-design.md §3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Iterable, Mapping


@dataclass(frozen=True)
class CasePointer:
    """A place to look. Not a ``Claim`` and not a ``Source``: it has no authority, no
    statistic and no citation, so nothing downstream can count it as support."""
    is_evidence: ClassVar[bool] = False

    case_id: str
    study: str
    unit: str
    shared_genes: tuple[str, ...]
    called: str = ""                       # "" while the unit in hand is undecided
    ruled_out: tuple[str, ...] = ()        # explanations tested there that failed
    label_hidden: bool = False


def _names(v: Any) -> tuple[str, ...]:
    return tuple(str(x) for x in v) if isinstance(v, (list, tuple, set, frozenset)) else ()


def signed_elsewhere(study: Any) -> tuple[dict[str, Any], ...]:
    """The signed cell-type calls of this lab's other studies, as rows for :func:`similar_cases`. It opens each study
    that has one, for its markers, so it runs when a person asks."""
    from panoscope.agents.evidence import Book
    from panoscope.cases.store import Case
    from panoscope.data.layout import known_studies
    from panoscope.data.study import Study
    from panoscope.pipeline import decisions

    out = []
    for root, sid in known_studies():
        there = Study(id=sid, data_root=root)
        try:
            stands = {u for u, d in decisions.current(sid, there.dir.parent).items() if d.get("state") != decisions.DEFERRED}
            last = {c.subject: c for c in Case.all(sid) if c.analysis == "marker-analysis" and c.signed}
            signed = [c for u, c in last.items() if u in stands and c.decision["action"] != "defer"]     # not one that was taken back
            if sid == study.id or not signed:
                continue
            book = Book(there)
            out += [dict(case_id=c.id, study=sid, unit=c.subject, tissue=there.tissue or "", called=c.decision["label"],
                         genes=[n for f in book.top_markers(c.subject, 12) for n in f.names],
                         ruled_out=[x["name"] for x in c.standing() if x["status"] == "argued against"])
                    for c in signed if c.subject in book.units]
        except Exception:  # noqa: BLE001 - one study that cannot be read does not hide the others
            continue
    return tuple(out)


def similar_cases(cases: Iterable[Mapping[str, Any]], genes: Iterable[str], *, tissue: str | None = None,
                  exclude: tuple[str, str] | None = None, undecided: bool = True,
                  at_least: int = 2, limit: int = 5) -> tuple[CasePointer, ...]:
    """Past cases sharing at least ``at_least`` genes, most shared first.

    Reads ``case_id``, ``study``, ``unit``, ``genes`` and optionally ``tissue``, ``called`` and
    ``ruled_out`` off plain dicts; a row missing one is skipped. Labels stay out while
    ``undecided``. ``exclude`` is the ``(study, unit)`` in hand.
    """
    want = {g.upper() for g in genes}
    out = []
    for c in cases:
        if not isinstance(c, Mapping) or not all(isinstance(c.get(k), str) and c[k]
                                                 for k in ("case_id", "study", "unit")):
            continue
        if (c["study"], c["unit"]) == exclude:
            continue
        if tissue and str(c.get("tissue") or "").casefold() != tissue.casefold():
            continue
        shared = tuple(sorted({g for g in _names(c.get("genes")) if g.upper() in want}))
        called, ruled = str(c.get("called") or ""), _names(c.get("ruled_out"))
        if len(shared) >= at_least:
            out.append(CasePointer(c["case_id"], c["study"], c["unit"], shared,
                                   "" if undecided else called, () if undecided else ruled,
                                   undecided and bool(called or ruled)))
    return tuple(sorted(out, key=lambda p: (-len(p.shared_genes), p.case_id))[:limit])
