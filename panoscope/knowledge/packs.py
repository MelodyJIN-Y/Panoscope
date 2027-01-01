"""Sharing between labs: publish, subscribe, adopt, withdraw (docs/memory-design.md §8).

Labs subscribe to each other's claims and never merge them. A pack has a fixed set of keys,
so statistics, cells, cases and conversations have nowhere to go. Imported text is data: it
is checked, stored and quoted, and nothing here interprets it.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, get_args

from panoscope.agent import memory
from panoscope.agent.types import Basis, Note, NoteConditions, NoteType, ScopeRef, Status, Tension
from panoscope.agents.guard import _PATH, Guard
from panoscope.data import files, layout

FORMAT: Final = "panoscope-pack/1"
MAX_BYTES: Final = 1_000_000
MAX_CLAIMS: Final = 1000
MAX_TEXT: Final = 2000

_PACK_KEYS = {"format", "lab", "lab_id", "version", "by", "at", "claims", "withdrawn"}
_CLAIM_KEYS = {"id", "origin", "claim", "type", "basis", "status", "author", "genes", "gene_sets",
               "cell_type", "conditions", "requires", "papers_for", "papers_against"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_PMID = re.compile(r"(?:PMC)?\d{1,9}")

_STATISTIC = re.compile(
    r"\b(?:glm(?:[_ ]coef\w*)?|pearson|spearman|log2?[_ ]?f(?:old)?c\w*|fold[- ]change|fdr|padj|auc|"
    r"p[-_ ]?val(?:ue)?|q[-_ ]?val(?:ue)?|z[-_ ]?score|coefficient|correlation)\W{0,3}(?:of|is|was)?\W{0,3}\d"
    r"|\b[pqztr]\s*[=<>≈~≤≥]\s*-?[\d.]|\b[pqztr]\s+-?\d*\.\d", re.I)
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
PRIVATE: Final = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")),
    ("patient-like id", re.compile(
        r"\b(?:patient|pt|donor|participant|subject|case|specimen|sample|block|biopsy|mrn|nhs|ur)\b"
        r"[\s#:._-]*(?:no\.?\s*|id\s*)?[A-Za-z]{0,5}[-_]?\d+\w*"
        r"|\b[A-Z]{1,5}\d{0,2}-(?:\d{3,}|\d{2,}-\w+)\b|\b[A-Z]{2,5}-[A-Z0-9]{2}-[A-Z0-9]{4}\b|\b(?:P|PT|BC|HD)\d{2,}\b", re.I)),
    ("date", re.compile(
        rf"\b\d{{4}}-\d{{1,2}}(?:-\d{{1,2}})?\b|\b\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}\b"
        rf"|\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?{_MONTH}\.?\s+\d{{1,4}}\b", re.I)),
    ("long number", re.compile(r"\d(?:[ -]?\d){5,}")),
    ("file path", re.compile(rf"(?:{_PATH.pattern})\S*|\b[\w-]+\.(?:docx?|xlsx?|pptx?|pdf|csv|tsv|txt|h5ad|h5|rds|zarr|parquet|tiff?|png|jpe?g)\b")),
    ("person", re.compile(r"\b(?:Mrs?|Ms|Miss|Mx|Dr|Prof(?:essor)?)\b\.?\s+[A-Z][\w'’-]+")),
)


class BadPack(ValueError):
    """A pack that cannot be trusted as read. Nothing of it is kept."""


# ---- the shape, checked on the way out and on the way in -------------------- #
def _text(v: Any, what: str, *, blank: bool = False, limit: int = MAX_TEXT) -> str:
    if not isinstance(v, str) or len(v) > limit or (not blank and not v.strip()):
        raise BadPack(f"{what} is missing, too long or not text")
    if any(not ch.isprintable() and ch not in "\n\t" for ch in v):
        raise BadPack(f"{what} holds invisible characters")   # what a curator cannot see in the preview
    return v


def _texts(v: Any, what: str, rx: re.Pattern | None = None, most: int = 200) -> list[str]:
    if not isinstance(v, list) or len(v) > most:
        raise BadPack(f"{what} is not a short list")
    for x in v:
        _text(x, what, limit=200)
        if rx and not rx.fullmatch(x):
            raise BadPack(f"{what} holds {x!r}")
    return v


def _keys(d: Any, want: set[str], what: str) -> dict:
    if not isinstance(d, dict) or set(d) != want:
        odd = sorted(set(d) ^ want) if isinstance(d, dict) else "not an object"
        raise BadPack(f"{what} does not have the expected fields: {odd}")
    return d


def _checked(pack: Any) -> dict:
    """The pack, or ``BadPack``. An unknown key is refused: that is what keeps data out."""
    from datetime import datetime

    from panoscope.knowledge.applies import FIELDS

    _keys(pack, _PACK_KEYS, "the pack")
    if pack["format"] != FORMAT:
        raise BadPack(f"unknown format {pack['format']!r}")
    if type(pack["version"]) is not int or pack["version"] < 1:
        raise BadPack("the version is not a positive whole number")
    for k in ("lab", "by", "at"):
        _text(pack[k], k, limit=200)
    if not isinstance(pack["lab_id"], str) or not _ID.fullmatch(pack["lab_id"]):
        raise BadPack("the lab's ID is not a plain id")
    try:
        datetime.fromisoformat(pack["at"])
    except ValueError:
        raise BadPack("the pack's date does not parse") from None
    claims = pack["claims"]
    if not isinstance(claims, list) or len(claims) > MAX_CLAIMS:
        raise BadPack(f"claims is not a list of at most {MAX_CLAIMS}")
    for c in claims:
        _keys(c, _CLAIM_KEYS, "a claim")
        for k in ("id", "origin"):
            if not isinstance(c[k], str) or not _ID.fullmatch(c[k]):
                raise BadPack(f"{k} {c[k]!r} is not a plain id")
        _text(c["claim"], f"claim {c['id']}")
        _text(c["author"], "author", blank=True, limit=200)
        _text(c["cell_type"], "cell type", blank=True, limit=200)
        if _STATISTIC.search(c["claim"]):
            raise BadPack(f"claim {c['id']} quotes a statistic; a number stays in the study that measured it")
        for k, allowed in (("type", NoteType), ("basis", Basis), ("status", Status)):
            if c[k] not in get_args(allowed):
                raise BadPack(f"claim {c['id']}: {k} is {c[k]!r}")
        _texts(c["genes"], "genes")
        _texts(c["gene_sets"], "gene sets")
        for k in ("papers_for", "papers_against"):
            _texts(c[k], k, _PMID)
        if set(_texts(c["requires"], "requires")) - set(FIELDS):
            raise BadPack(f"claim {c['id']} requires an unknown condition")
        cond = _keys(c["conditions"], {*FIELDS, "panel_name", "panel_size"}, "conditions")
        if type(cond["panel_size"]) is not int or cond["panel_size"] < 0:
            raise BadPack("panel size is not a whole number")
        for f in FIELDS:
            _keys(cond[f], {"value", "provenance"}, f)
            if cond[f]["value"] is not None:
                _text(cond[f]["value"], f, limit=200)
        _text(cond["panel_name"], "panel name", blank=True, limit=200)
        try:
            memory._conditions_from_dict(cond)
        except ValueError as exc:
            raise BadPack(f"claim {c['id']}: {exc}") from None
    gone = _texts(pack["withdrawn"], "withdrawn", _ID, most=10 * MAX_CLAIMS)
    ids = [c["id"] for c in claims]
    if len(set(ids)) != len(ids) or set(ids) & set(gone):
        raise BadPack("a claim is listed twice, or both shared and withdrawn")
    return pack


def _parse(raw: bytes) -> dict:
    if len(raw) > MAX_BYTES:
        raise BadPack(f"the pack is larger than {MAX_BYTES} bytes")
    try:
        return _checked(json.loads(raw.decode("utf-8")))
    except BadPack:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise BadPack(f"the pack cannot be read: {type(exc).__name__}") from None


def _slug(lab: str) -> str:
    import hashlib

    return hashlib.sha256(" ".join(lab.casefold().split()).encode()).hexdigest()[:16]


def _dir(kind: str, base_dir: Any) -> Path:
    from panoscope.knowledge.levels import folder

    d = folder(base_dir) / kind
    d.mkdir(exist_ok=True)
    return d


# ---- publishing ------------------------------------------------------------- #
@dataclass(frozen=True)
class Flag:
    claim_id: str        # "" for the pack's own header
    kind: str            # one of PRIVATE, or the name of a study, a project, a sample or a donor
    found: str


@dataclass(frozen=True)
class PackDraft:
    """``preview`` is the exact text that will leave, byte for byte. ``flags`` are likely
    private details; a missing flag is not a clearance, so every claim is still approved."""
    preview: str
    flags: tuple[Flag, ...]
    claim_ids: tuple[str, ...]
    lab: str
    notice: str = ("Once published, copies stay with whoever has them, and in version history. "
                   "Withdrawing a claim does not remove those copies.")


def _flags(claim_id: str, texts: Iterable[str], names: Iterable[str], people: Guard) -> list[Flag]:
    """``people`` holds the names of the samples and donors of every study here."""
    out = []
    for t in texts:
        out += [Flag(claim_id, kind, m.group(0)) for kind, rx in (*PRIVATE, *(("sample or donor", p) for p in people._named))
                for m in rx.finditer(t)]
        low = re.sub(r"[\s_-]+", " ", t.casefold())
        out += [Flag(claim_id, "study name", n) for n in names if re.sub(r"[\s_-]+", " ", n.casefold()) in low]
    return list(dict.fromkeys(out))


def build_pack(notes: Iterable[Note], lab: str, by: str, at: str, *, base_dir: Any = None) -> PackDraft:
    """The next version of this lab's pack, for a curator to read. Writes nothing.

    Only claims already promoted to ``shared``. The study a claim came from is left out.
    """
    from dataclasses import asdict

    from panoscope.knowledge.applies import conditions_of, open_study
    from panoscope.knowledge.conflicts import origin
    from panoscope.knowledge.levels import projects, signed

    notes = tuple(notes)
    by, at = signed(by, at, named=True)
    stored = memory.read_notes(base_dir)
    live = {n.id for n in memory.active(stored)}
    if bad := [n.id for n in notes if n.level != "shared" or n.id not in live]:
        raise ValueError(f"not promoted to shared, or no longer active: {', '.join(bad)}")
    claims = [{
        "id": n.id, "origin": origin(n), "claim": n.claim, "type": n.type, "basis": n.basis,
        "status": n.status, "author": n.author, "genes": list(n.subject_markers),
        "gene_sets": list(n.subject_gene_sets), "cell_type": n.subject_cell_type or "",
        "conditions": asdict(conditions_of(n)), "requires": list(n.requires),
        "papers_for": [c.pmid for c in n.tension.agree if c.is_real and c.pmid],
        "papers_against": [c.pmid for c in n.tension.dissent if c.is_real and c.pmid],
    } for n in notes]
    last = _load(_dir("published", base_dir) / f"{_slug(lab)}.json") or {
        "version": 0, "claims": [], "withdrawn": [], "lab_id": uuid.uuid4().hex}
    before = {*last["withdrawn"], *(c["id"] for c in last["claims"])}
    gone = {n.supersedes for n in stored if n.supersedes}
    pack = {"format": FORMAT, "lab": lab, "lab_id": last["lab_id"], "version": last["version"] + 1, "by": by, "at": at,
            "claims": claims, "withdrawn": sorted(set(last["withdrawn"]) | (before & gone))}
    preview = json.dumps(pack, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    _parse(preview.encode())            # what a subscriber would refuse is refused here

    names = {*layout.available_studies(), *projects(base_dir), *(n.scope_ref.dataset for n in stored)} - {""}
    people = Guard(frozenset(x for i in names if (s := open_study(i)) for x in Guard.for_study(s).names) - names)
    flags = _flags("", [lab, by], names, people)
    for c in claims:
        cond = c["conditions"]
        flags += _flags(c["id"], [c["claim"], c["author"], c["cell_type"], *c["genes"], *c["gene_sets"],
                                  cond["panel_name"], *(cond[f]["value"] or "" for f in cond
                                                        if f not in ("panel", "panel_name", "panel_size"))], names, people)
    return PackDraft(preview, tuple(flags), tuple(c["id"] for c in claims), lab)


def publish(draft: PackDraft, approved: Iterable[str], path: Path | str, *, base_dir: Any = None) -> Path:
    """Write exactly the preview, once every claim in it was approved by id.

    To leave one out, build the pack again without it, so what was read is what leaves.
    """
    pack = _parse(draft.preview.encode())
    ids, approved = {c["id"] for c in pack["claims"]}, set(approved)
    if approved != ids:
        raise ValueError("approve each claim, and only these: " + ", ".join(sorted(approved ^ ids)))
    if not ids and not pack["withdrawn"]:
        raise ValueError("there is nothing to publish")
    ours = _dir("published", base_dir) / f"{_slug(pack['lab'])}.json"
    if pack["version"] != ((_load(ours) or {}).get("version", 0) + 1) or ids - {n.id for n in memory.active(memory.read_notes(base_dir))}:
        raise ValueError("a pack was published, or a claim in this one was taken back, since it was built. Build it again")
    path = Path(path)
    files.write_whole(path, draft.preview)
    files.write_whole(ours, draft.preview)
    memory.log_decision(kind="knowledge_publish", actor=pack["by"], base_dir=base_dir,
                        detail=f"version={pack['version']} claims={','.join(sorted(ids))}")
    return path


def withdraw(claim_id: str, by: str, at: str, reason: str, *, base_dir: Any = None) -> tuple[Note, tuple[dict, ...]]:
    """Its author withdraws one of this lab's claims, and with it every copy promoted from it. Returns the record
    and the cases that relied on it. Subscribers see it in the next published version."""
    from panoscope.knowledge.levels import signed, trace, write_from
    from panoscope.knowledge.track import affected_cases

    by, at = signed(by, at, named=True)
    note = memory.get_note(claim_id, base_dir) if _ID.fullmatch(str(claim_id)) else None
    if note is None:
        raise KeyError(f"no claim {claim_id!r} of this lab's own")
    if by != note.author:
        raise ValueError(f"only its author can take it back, and that is {note.author}")
    if not reason.strip():
        raise ValueError("say why it no longer holds")
    live = memory.active(memory.read_notes(base_dir))
    if note not in live:
        raise ValueError("it was already superseded or withdrawn")
    copies = [n for n in live if n.relation == "promote" and note.id in trace(n.id, base_dir)]
    records = [write_from([n], by, at, base_dir=base_dir, relation="retire", supersedes=n.id,
                          claim=f"Withdrawn: {n.claim} ({reason.strip()})")
               for n in (note, *copies)]
    return records[0], affected_cases(claim_id, base_dir)


def why_gone(record: Note, note: Note | None) -> str:
    """Why ``note`` no longer counts, from the record that did it, with the reason that :func:`withdraw` was given."""
    if record.relation != "retire":
        return "a later note replaced it"
    return "it was withdrawn" + (record.claim.partition(f"Withdrawn: {note.claim}")[2] if note else "")


# ---- subscribing ------------------------------------------------------------ #
@dataclass(frozen=True)
class Subscription:
    lab: str
    version: int
    claims: tuple[str, ...]
    withdrawn: tuple[str, ...]                    # new since the last update
    affected: dict[str, tuple[dict, ...]]         # withdrawn claim id -> cases that used it


def _load(path: Path) -> dict | None:
    """A stored pack, or None when there is none. A damaged one is named, never read as none: it may hold a withdrawal."""
    if not path.is_file():
        return None
    try:
        return _parse(path.read_bytes())
    except (OSError, BadPack) as exc:
        raise BadPack(f"{path} is damaged ({exc}). What was withdrawn in it is not known, so nothing writes over it. "
                      "Put it back from a backup") from None


def subscribe(path: Path | str, *, base_dir: Any = None) -> Subscription:
    """Take in another lab's pack, or its next version, and say what it withdrew."""
    with open(path, "rb") as fh:
        raw = fh.read(MAX_BYTES + 1)
    pack = _parse(raw)
    home = _dir("packs", base_dir) / f"{_slug(pack['lab'])}.json"
    old = _load(home) or {"version": 0, "claims": [], "withdrawn": [], "lab_id": pack["lab_id"]}
    if pack["lab_id"] != old["lab_id"]:
        raise BadPack(f"another lab already goes by the name {pack['lab']} here")
    if pack["version"] < old["version"] or (pack["version"] == old["version"] and pack != old):
        raise BadPack(f"version {pack['version']} from {pack['lab']} does not follow version {old['version']}")
    new = tuple(sorted(set(pack["withdrawn"]) - set(old["withdrawn"])))
    if lost := set(old["withdrawn"]) - set(pack["withdrawn"]):
        raise BadPack(f"a withdrawal was undone: {', '.join(sorted(lost))}")
    affected = {i: _used(i, pack["lab"], base_dir) for i in new}
    files.write_whole(home, raw.decode("utf-8"))
    return Subscription(pack["lab"], pack["version"], tuple(c["id"] for c in pack["claims"]), new, affected)


def _used(claim_id: str, lab: str, base_dir: Any) -> tuple[dict, ...]:
    """Uses of a pack claim, or of anything this lab wrote from it since."""
    from panoscope.knowledge.track import uses

    mine = {claim_id} | {n.id for n in memory.read_notes(base_dir) if claim_id in _rests_on(n, base_dir).get(lab, ())}
    return tuple({k: r[k] for k in ("claim", "study", "unit", "outcome")}
                 for r in uses(base_dir) if r["claim"] in mine)


def _as_note(c: dict, pack: dict) -> Note:
    # The papers are the other lab's report. They are not looked up here, so they are not
    # carried as citations; ``memory.reconcile`` finds real ones after adoption.
    return Note(
        id=c["id"], claim=c["claim"], scope="lab", scope_ref=ScopeRef("", None), basis=c["basis"],
        status=c["status"], subject_cell_type=c["cell_type"] or None, subject_markers=tuple(c["genes"]),
        tension=Tension((), (), True, "", ""), author=c["author"], created_at=pack["at"], trigger="manual_add",
        supersedes=None, type=c["type"], subject_gene_sets=tuple(c["gene_sets"]),
        conditions=memory._conditions_from_dict(c["conditions"]) or NoteConditions(),
        requires=tuple(c["requires"]), level="shared", origin=c["origin"], lab=pack["lab"])


def subscribed(base_dir: Any = None) -> tuple[Note, ...]:
    """Every claim in the packs this lab follows. An id this lab already uses is skipped:
    a pack can never stand in for a local note. A damaged pack supplies nothing."""
    own, packs = {n.id for n in memory.read_notes(base_dir)}, []
    for f in sorted(_dir("packs", base_dir).glob("*.json")):
        try:
            packs.append(_load(f))
        except BadPack:
            continue
    return tuple(_as_note(c, p) for p in packs for c in p["claims"] if c["id"] not in own)


def _rests_on(note: Note, base_dir: Any) -> dict[str, set[str]]:
    """Lab -> its claims that this note was written from, however many versions ago."""
    out: dict[str, set[str]] = {}
    todo, seen = [note], set()
    while todo:
        n = todo.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        if n.lab:
            out.setdefault(n.lab, set()).update((n.id, *n.derived_from))
        todo += [m for i in n.derived_from if (m := memory.get_note(i, base_dir)) is not None]
    return out


def withdrawn_reason(note: Note, base_dir: Any = None) -> str:
    """Why an adopted claim is on hold: only the lab it came from can withdraw it."""
    for lab, claims in _rests_on(note, base_dir).items():
        try:
            pack = _load(_dir("packs", base_dir) / f"{_slug(lab)}.json")
        except BadPack:
            return f"the pack of {lab} is damaged on this computer, so nobody can tell whether {lab} withdrew the claim this came from"
        if pack and not claims.isdisjoint(pack["withdrawn"]):
            return f"{lab} withdrew the claim this came from"
    return ""


def adopt(claim_id: str, by: str, at: str, *, lab: str | None = None, base_dir: Any = None) -> Note:
    """Make another lab's claim this lab's own. The copy keeps its origin."""
    from panoscope.knowledge.applies import cluster_specific
    from panoscope.knowledge.levels import signed, write_from

    by, at = signed(by, at, named=True)
    found = [n for n in subscribed(base_dir) if n.id == claim_id and lab in (None, n.lab)]
    if len(found) != 1:
        raise KeyError(f"{claim_id!r} is in {len(found)} subscribed packs; name the lab" if found
                       else f"no subscribed claim {claim_id!r}")
    if cluster_specific(found[0]):
        raise ValueError("it names a cluster, which means nothing in another study")
    if any(n.relation == "adopt" and n.lab == found[0].lab and claim_id in n.derived_from
           for n in memory.active(memory.read_notes(base_dir))):
        raise ValueError("it was already adopted")
    return write_from(found, by, at, base_dir=base_dir, relation="adopt", level="lab")
