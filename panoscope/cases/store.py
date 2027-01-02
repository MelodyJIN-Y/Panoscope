"""The case file: append-only, typed, and the only record.

One case is one JSONL file. Every line is an entry that carries the digest of the line
before it, so an entry edited, or taken out of the middle, shows. Lines cut off the end, or a
file written again from the start, do not show that way: signing a case also puts its last
digest in ``signed.jsonl``, and a signed case is compared with that. Someone who rewrites both
files is not caught. LangGraph checkpoints are disposable; this is not. Rules are enforced on
the way in, whoever is writing:

- an explanation needs evidence that exists, and cannot be proposed twice;
- a prediction must be stored BEFORE its test runs (the evaluation may leave this rule out, and the case says so);
- a decision has a named person, and nothing can be added after it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, Iterable, Mapping

from panoscope.agent.memory import _default_base as context_dir
from panoscope.data import files

FLOW_VERSION = "1"
STUDY = "study"          # the subject of a case about every cluster at once


def units_of(subject: str) -> tuple[str, ...]:
    """The clusters a case is about: "c8", "c8+c6" for a pair, and none in particular for the whole study."""
    return tuple(u for u in subject.split("+") if u and u != STUDY)
KINDS = ("opened", "explanation", "prediction", "test", "open_question", "literature_question", "quote",
         "literature_status", "objection", "challenge_status", "flag", "step", "note", "view", "revealed", "started", "run",
         "decision")
EXPECTS = ("supports", "argues_against")
OPEN_POINT = {"still open": "the tests could not settle it", "mixed": "the tests disagree", "untested": "not tested"}
OBJECTION = {"stands": "Objection that held up", "open": "Objection not settled"}     # an answered one is closed
ONE_WRITER = threading.RLock()     # ponytail: one lock for all cases in this process; appends are tiny


#: Why work that began before the study's results changed does not go on as if it were about the new ones.
OVERTAKEN = ("this study was built again, or was given a result, since this began, so what was read here may be out of date. Look at its "
             "results as they are now, then decide or ask again")


class CaseError(ValueError):
    """The entry breaks a rule. The message is safe to show a model."""


def version(package: str) -> str:
    """Its installed version. Streamlit changes ``sys.path`` while it draws a page, and a search through the list itself can
    then pass over the place where the package is."""
    return next(iter(distributions(name=package, path=list(sys.path)))).version


@dataclass(frozen=True, slots=True)
class Entry:
    n: int
    kind: str
    by: str                      # agent code name, "code", or "biologist"
    at: str
    data: dict[str, Any]
    prev: str
    digest: str


def _digest(n: int, kind: str, by: str, at: str, data: Mapping[str, Any], prev: str) -> str:
    return hashlib.sha256(json.dumps([n, kind, by, at, data, prev], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cases_dir(study_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", study_id):
        raise CaseError(f"the study folder {study_id!r} needs another name, made of letters, digits, dots, - and _ only")
    return context_dir() / "cases" / study_id


def slug(subject: str) -> str:
    """How a subject stands in the name of its case files."""
    return re.sub(r"[^A-Za-z0-9]+", "-", subject).strip("-")[:60] or "study"


def test_key(test: str, params: Mapping[str, Any]) -> str:
    return f"{test}({', '.join(f'{k}={params[k]}' for k in sorted(params) if params[k] is not None)})"


# By file: its size and time when it was read, the bytes that hold whole entries, and the entries. A page asks for every case many times.
_READ: dict[Path, tuple[tuple[int, int], int, list[Entry]]] = {}


class Case:
    """One case. Reading never writes; every write goes through :meth:`append`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    # ------------------------------------------------------------------ files
    def cut_short(self) -> list["Entry"]:
        """Runs of an agent that began and have no record of how they ended: the case was signed, or the app was closed."""
        es = [e for e in self.entries if e.kind in ("started", "run")]
        return [e for e in es if e.kind == "started" and next((x.kind for x in es if x.n > e.n and x.by == e.by), "") != "run"]

    @property
    def is_study_check(self) -> bool:
        """The Study Auditor's own case. Any other analysis may also be asked of the whole study."""
        return (self.subject, self.analysis) == (STUDY, "marker-analysis")

    @classmethod
    def open_new(cls, study_id: str, subject: str, analysis: str, *, evidence: str, at: str,
                 by: str = "biologist", continues: str = "", without: Iterable[str] = ()) -> "Case":
        folder = cases_dir(study_id)
        folder.mkdir(parents=True, exist_ok=True)
        with ONE_WRITER:
            n, sealed = 1, cls._seals(folder)            # a signed case keeps its number, also when its file is gone
            while (path := folder / f"{analysis}--{slug(subject)}--{n:03d}.jsonl").exists() or path.stem in sealed:
                n += 1
            path.touch(exist_ok=False)
            case = cls(path)
            case.append("opened", by, dict(study=study_id, subject=subject, analysis=analysis, evidence=evidence,
                                           flow=FLOW_VERSION, panoscope=version("panoscope"), continues=continues,
                                           **({"without": sorted(without)} if without else {})), at)
        return case

    @classmethod
    def _files(cls, study_id: str, question: str = "*--*") -> tuple[list["Case"], list[str]]:
        folder, good, bad = cases_dir(study_id), [], []
        for p in sorted(folder.glob(f"{question}--*.jsonl")) if folder.is_dir() else ():
            try:
                if (c := cls(p)).entries:                # a full disk or a stop can leave a file with nothing in it
                    good.append(c)
            except CaseError as e:
                bad.append(str(e))
        return good, bad

    @classmethod
    def all(cls, study_id: str) -> list["Case"]:
        """Every case that can be read. One damaged file must not cost the lab the others."""
        return cls._files(study_id)[0]

    @classmethod
    def damaged(cls, study_id: str) -> list[str]:
        """What is wrong with the case files, for the biologist: one that cannot be read, and a signed one that is gone
        or no longer reads as it was signed."""
        folder, (good, bad) = cases_dir(study_id), cls._files(study_id)
        gone = [f"The signed case {i} is missing from this study's folder, so nobody can check what was decided in it"
                for i in cls._seals(folder) if not (p := folder / f"{i}.jsonl").is_file() or not p.stat().st_size]
        return [*bad, *gone, *(said for c in good if (said := c.fault()))]

    @classmethod
    def lost(cls, study_id: str) -> dict[tuple[str, str], str]:
        """The signed cases that can no longer be relied on: what each is about, as its file is named, and when it was signed,
        with its ID."""
        signed = [c for c in cls.all(study_id) if c.signed]
        at = {i: r["at"] for i, r in cls._seals(cases_dir(study_id)).items()} | {c.id: c.entries[-1].at for c in signed}
        by = {i: (i.rpartition("--")[0], t) for i, t in at.items()}
        sound = {by[c.id] for c in signed if c.broken_at() is None}
        return {k: i for i, k in by.items() if k not in sound}

    @staticmethod
    def _seals(folder: Path) -> dict[str, dict[str, Any]]:
        """What was written down about each case when it was signed, by its ID."""
        return {r["case"]: r for r in reversed(files.rows(folder / "signed.jsonl"))}

    @classmethod
    def load(cls, study_id: str, case_id: str) -> "Case":
        if not re.fullmatch(r"[A-Za-z0-9-]+--[A-Za-z0-9-]+--\d{3}", case_id):
            raise CaseError(f"not a case id: {case_id!r}")
        path = cases_dir(study_id) / f"{case_id}.jsonl"
        if not path.is_file() or not (case := cls(path)).entries:
            raise CaseError(f"no case {case_id!r} in this study")
        return case

    @classmethod
    def latest(cls, study_id: str, subject: str, analysis: str) -> "Case | None":
        mine = cls._line(study_id, subject, analysis)
        return mine[-1] if mine else None

    @classmethod
    def _line(cls, study_id: str, subject: str, analysis: str) -> list["Case"]:
        """Two subjects can share a file name, so the case has the last word."""
        return [c for c in cls._files(study_id, f"{analysis}--{slug(subject)}")[0] if (c.subject, c.analysis) == (subject, analysis)]

    def line(self) -> list["Case"]:
        """Every case on this question about this subject, oldest first. Each one continues the one before it."""
        return self._line(self.path.parent.name, self.subject, self.analysis)

    @property
    def entries(self) -> list[Entry]:
        with ONE_WRITER:
            now = (s := self.path.stat()).st_size, s.st_mtime_ns
            if (held := _READ.get(self.path)) is None or held[0] != now:
                # Only "\n" ends an entry: a sentence may hold the other characters that end a line.
                *lines, last = self.path.read_bytes().split(b"\n")             # ``last`` was cut short as it was written
                held = _READ[self.path] = now, sum(len(x) + 1 for x in lines), [self._entry(n, x) for n, x in enumerate(lines, 1)]
            return held[2]

    def _entry(self, line: int, raw: bytes) -> Entry:
        try:
            return Entry(**json.loads(raw))
        except (ValueError, TypeError):
            raise CaseError(f"line {line} of {self.path.name} cannot be read, so this case cannot be used") from None

    def append(self, kind: str, by: str, data: Mapping[str, Any], at: str) -> Entry:
        if kind not in KINDS:
            raise CaseError(f"unknown entry kind {kind!r}")
        with ONE_WRITER:
            es = self.entries
            if self.signed:
                raise CaseError("this case is signed; open a new one that continues it")
            if not es and kind != "opened":
                raise CaseError("a case starts by being opened")
            data = json.loads(json.dumps(dict(data), default=str))       # exactly what will be read back
            prev, n = (es[-1].digest if es else ""), len(es)
            e = Entry(n, kind, by, at, data, prev, _digest(n, kind, by, at, data, prev))
            if self.path.stat().st_size > (good := _READ[self.path][1]):
                os.truncate(self.path, good)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({s: getattr(e, s) for s in Entry.__slots__}, ensure_ascii=False) + "\n")
            return e

    def broken_at(self) -> int | None:
        """The first entry that was edited, moved or taken out; ``None`` when nothing shows. A cut end or a
        rewritten file shows only in a case that was signed, and a decision counts only with its seal."""
        with ONE_WRITER:                                    # never between a decision and its seal
            _READ.pop(self.path, None)                 # what is on the disk now, not what was read before
            es, seal = self.entries, self._seals(self.path.parent).get(self.id)
        if (n := self._changed_at()) is not None:
            return n
        if seal is None:
            return len(es) - 1 if es and es[-1].kind == "decision" else None
        if len(es) < seal["entries"]:
            return len(es)
        return None if es[-1].digest == seal["digest"] else 0

    def _changed_at(self) -> int | None:
        prev = ""
        for i, e in enumerate(self.entries):
            if e.n != i or e.prev != prev or e.digest != _digest(e.n, e.kind, e.by, e.at, e.data, e.prev):
                return i
            prev = e.digest
        return None

    def fault(self) -> str:
        """Why this case cannot be relied on, or nothing. A decision that only lacks its seal was changed by nobody."""
        if (n := self.broken_at()) is None:
            return ""
        if self.signed and self._changed_at() is None and self.id not in self._seals(self.path.parent):
            return (f"The decision in case {self.id} has no seal, so it does not count. The app may have stopped while it was "
                    "being signed")
        return f"Entry {n} of case {self.id} was changed or taken out after it was written, so nothing in that case can be relied on"

    # --------------------------------------------------------------- basic views
    def of(self, kind: str) -> list[Entry]:
        return [e for e in self.entries if e.kind == kind]

    @property
    def id(self) -> str:
        return self.path.stem

    @property
    def opened(self) -> dict[str, Any]:
        return self.entries[0].data if self.entries else {}

    @property
    def subject(self) -> str:
        return self.opened.get("subject", "")

    @property
    def analysis(self) -> str:
        return self.opened.get("analysis", "")

    @property
    def any_order(self) -> bool:
        """An evaluation run without "predictions before tests": what was expected may be said afterwards."""
        return "predictions" in self.opened.get("without", ())

    @property
    def signed(self) -> bool:
        return bool(self.entries) and self.entries[-1].kind == "decision"

    @property
    def decision(self) -> dict[str, Any] | None:
        return self.entries[-1].data if self.signed else None

    @property
    def revealed(self) -> bool:
        return self.signed or bool(self.of("revealed"))

    @property
    def step(self) -> str:
        s = self.of("step")
        return s[-1].data["name"] if s else "opened"

    # ------------------------------------------------------------ investigation
    def explain(self, name: str, technical: bool, explains: str, evidence: list[str], by: str, at: str,
                rival: str = "", unmarked_from: str = "") -> Entry:
        """``evidence`` is resolved by the caller's book before it gets here."""
        if not evidence:
            raise CaseError("an explanation needs at least one evidence ID it would explain")
        key = _norm(name)
        if not key:
            raise CaseError("an explanation needs a name")
        for e in self.of("explanation"):
            if _norm(e.data["name"]) == key:
                raise CaseError(f"already proposed as {e.data['id']}: {e.data['name']}")
        eid = f"e{len(self.of('explanation')) + 1}"
        return self.append("explanation", by, dict(id=eid, name=name.strip(), technical=technical, explains=explains,
                                                   evidence=evidence, rival=rival, source=unmarked_from), at)

    def predict(self, explanation: str, test: str, params: Mapping[str, Any], expects: str, by: str, at: str) -> Entry:
        if explanation not in self.explanation_ids and explanation not in {o.data["id"] for o in self.objections()}:
            raise CaseError(f"no explanation {explanation!r}; there are: {', '.join(self.explanation_ids) or 'none'}")
        if expects not in EXPECTS:
            raise CaseError("a prediction is what the test would find if this explanation were true: "
                            "supports or argues_against")
        key = test_key(test, params)
        if not self.any_order and any(e.data["key"] == key for e in self.of("test")):
            raise CaseError(f"{key} has already run, so nothing can be predicted about it")
        if any(e.data["key"] == key and e.data["explanation"] == explanation for e in self.of("prediction")):
            raise CaseError(f"{explanation} already has a prediction for {key}")
        return self.append("prediction", by, dict(explanation=explanation, key=key, test=test, expects=expects), at)

    def record_test(self, test: str, params: Mapping[str, Any], result: Mapping[str, Any], evidence_id: str,
                    by: str, at: str, calls: Mapping[str, Any] | None = None) -> Entry:
        """``calls``: what was said of the clusters when it ran, so that it can be repeated after a call changes."""
        key = test_key(test, params)
        marks, separates = self._marks(key, result["outcome"])
        if not marks and not self.any_order:
            raise CaseError(f"state what each explanation predicts for {key} before it runs")
        return self.append("test", by, dict(key=key, test=test, params=dict(params), result=dict(result), id=evidence_id,
                                            marks=marks, separates=separates, calls=dict(calls or {})), at)

    def _marks(self, key: str, outcome: str) -> tuple[dict[str, str], bool]:
        """How each prediction of a test came out, and whether they differed."""
        made, named = [e.data for e in self.of("prediction") if e.data["key"] == key], set(self.explanation_ids)
        separates = len({p["expects"] for p in made if p["explanation"] in named}) > 1
        # Whether a gene could be read at all says nothing for or against a cell type: an absence that was never measured is no evidence.
        made_of_type = {e.data["id"] for e in self.of("explanation") if not e.data["technical"]}
        silent = made_of_type if key.startswith("panel_capability(") else set()
        # An objection is the doubt itself, so its test answers it without a rival to compare with.
        return {p["explanation"]: "did not separate" if p["explanation"] in silent else
                _mark(p["expects"], outcome, separates or p["explanation"] not in named) for p in made}, separates and not named <= silent

    def marks(self, t: Entry) -> dict[str, str]:
        """How the predictions of a test that ran came out: settled before it ran, unless this case is ``any_order``."""
        return self._marks(t.data["key"], t.data["result"]["outcome"])[0] if self.any_order else t.data["marks"]

    @property
    def explanation_ids(self) -> list[str]:
        return [e.data["id"] for e in self.of("explanation")]

    def standing(self) -> list[dict[str, Any]]:
        """Each explanation, where the tests left it, and why none could settle it. Assembled from outcomes, never from text."""
        out = []
        reasons = {}
        for q in self.of("open_question"):
            for x in q.data.get("explanations", []):
                reasons.setdefault(x, q.data["why_open"])
        for e in self.of("explanation"):
            d = e.data
            marks = [(t.data["id"], m[d["id"]]) for t in self.of("test") if d["id"] in (m := self.marks(t))]
            got = {m for _, m in marks}
            if "against prediction" in got:
                status = "mixed" if "as predicted" in got else "argued against"
            elif "as predicted" in got:
                status = "survived testing"
            elif d["id"] in reasons:
                status = "could not be tested"
            elif got:
                status = "still open"
            else:
                status = "untested"
            out.append({**d, "status": status, "tests": marks,
                        "reason": reasons[d["id"]] if status == "could not be tested" else ""})
        return out

    def unfinished(self) -> list[str]:
        """Why an investigation may not stop yet. Empty means it may."""
        xs = self.standing()
        out = []
        if len(xs) < 2:
            out.append("at least two explanations are needed")
        if not any(x["technical"] for x in xs):
            out.append("at least one explanation must be technical, such as bleed or a mixture")
        out += [f"{x['id']} ({x['name']}) has no test and no stated reason" for x in xs if x["status"] == "untested"]
        out += [f"{p.data['key']} was predicted but never run" for p in self._pending()]
        return out

    def _pending(self) -> list[Entry]:
        ran = {t.data["key"] for t in self.of("test")}
        excused = {k for q in self.of("open_question") for k in q.data.get("tests_not_run", [])}
        seen: dict[str, Entry] = {}
        for p in self.of("prediction"):
            if p.data["key"] not in ran | excused:
                seen.setdefault(p.data["key"], p)
        return list(seen.values())

    def open_points(self) -> list[str]:
        pts = [q.data["question"] for q in self.of("open_question")]
        pts += [f"{x['name']}: {OPEN_POINT[x['status']]}" for x in self.standing() if x["status"] in OPEN_POINT]
        pts += [f"{OBJECTION[o.data['state']]}: {o.data['text']}" for o in self.objections() if o.data["state"] in OBJECTION]
        return list(dict.fromkeys(pts))

    def objections(self) -> list[Entry]:
        """Latest state of each objection."""
        last: dict[str, Entry] = {}
        for o in self.of("objection"):
            last[o.data["id"]] = o
        return list(last.values())

    def untested(self) -> list[Entry]:
        """The objections that asked for a test which has not been tried yet."""
        return [o for o in self.objections() if o.data["state"] == "open" and o.data["tests"]]

    # ---------------------------------------------------------------- the person
    def reveal(self, at: str, how: str) -> None:
        if not self.revealed:
            self.append("revealed", "biologist", {"how": how}, at)

    def sign(self, *, person: str, action: str, label: str, basis: str, at: str, facts: Mapping[str, str],
             verdict: Mapping[str, Any], disagreement: Iterable[str] = (), codes: Iterable[str] = (),
             calls: Mapping[str, str] | None = None, papers: Mapping[str, str] | None = None, exclude: bool = False) -> Entry:
        """The biologist's decision, and the freeze. Called by the app only, never by a tool. ``calls``: what the
        clusters were called then (``view.calls_now``), for an analysis that rests on it. ``papers``: those the call
        goes against, and the version of the corpus they came from. ``exclude``: keep the cluster out of the analysis."""
        if not person.strip():
            raise CaseError("a decision needs a named person")
        if action not in ("accept", "override", "defer"):
            raise CaseError("a decision is accept, override or defer")
        if action == "override" and not (label.strip() and basis.strip()):
            raise CaseError("an override needs the call and what it rests on")
        if bad := self.fault():
            raise CaseError(bad)
        with ONE_WRITER:
            e = self.append("decision", "biologist", dict(
                person=person, action=action, label=label, basis=basis, facts=dict(facts), verdict=dict(verdict),
                disagreement=list(disagreement), codes=list(codes), standing=self.standing(), open=self.open_points(),
                evidence=self.opened["evidence"], **({"calls": dict(calls)} if calls else {}),
                **({"papers": dict(papers)} if papers else {}), **({"exclude": True} if exclude else {})), at)
            try:
                files.add_row(self.path.with_name("signed.jsonl"), {"case": self.id, "entries": e.n + 1, "digest": e.digest, "at": at})
            except OSError:                              # no room for the seal: the decision goes too, and can be made again
                os.truncate(self.path, len(self.path.read_bytes().rstrip(b"\n").rpartition(b"\n")[0]) + 1)
                raise
        return e


def _norm(name: str) -> str:
    return " ".join(re.findall(r"[a-z0-9+]+", name.lower()))


def _mark(expects: str, outcome: str, separates: bool) -> str:
    if outcome == "cannot_tell":
        return "could not tell"
    if expects != outcome:
        return "against prediction"
    # Agreeing with a test every explanation predicted the same way is not support for one of them.
    return "as predicted" if separates else "did not separate"
