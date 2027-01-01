"""What may never be sent to a model: single cells and where they lie, files on this machine, keys,
and the names of samples and people.

No tool prints any of these. The guard is for what a person pastes, what a lab's own note or paper
holds, and what a later change lets slip. It names the kind of thing found, never the thing.

ponytail: patterns, not understanding. A name nobody recorded, or a position written in words, gets
through. ``tests/agents/test_guard.py`` holds the shapes it must stop and the sentences it must not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable

from panoscope.analyses.spec import DONOR_CODE

_N = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"                   # any number
_D = r"(?:-?\d{2,}\.\d+|-?\d(?:\.\d+)?e[+-]?\d+)"        # one that could be a position
_WHOLE = re.compile(rf"(?<![\w.-]){_N}(?![\w-]|\.\d)", re.I)     # not the 4e12 in an ID such as 7b-4e12-a9

_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY|\bAIza[\w-]{30,}"
                  r"|\b(?:gh[pousr]|github_pat)_\w{20,}|\bxox[a-z]-[\w-]{10,}"
                  r"|(?i:(?:api|access|secret)[_-]?(?:key|token))[\"']?\s*[=:]\s*[\"']?[\w-]{16,}")
_ROOTS = ("Users|home|Volumes|private|var|tmp|mnt|media|opt|data|srv|root|net|nfs|gpfs|lustre|stornext|scratch|vast|"
          "work|projects?|groups?|archive")
#: An agent's own saved results and the skills have made-up paths, which lead nowhere on this machine.
_PATH = re.compile(rf"\b(?i:file|s3a?|gs|az|abfss?)://|(?<![\w/.])/(?:{_ROOTS})/[\w.@+~-]"
                   r"|(?<![\w:/.])/(?!large_tool_results/|skills/)(?:[\w.@+-]+/){2,}[\w.@+-]"
                   r"|\b[A-Za-z]:\\\w|\\\\\w[\w.-]*\\|(?<![\w/])~/\w")
#: A data file by its place in some folder, which may be a patient's: raw/ngozi/cells.csv
_FILE = re.compile(r"(?<![\w/.:@%+~-])(?:[\w.@+~-]+/)+[\w.@+~-]+\.(?:csv|tsv|txt|xlsx?|parquet|feather|h5|h5ad|hdf5|loom|zarr|mtx|rds|"
                   r"rda|rdata|json|geojson|np[yz]|pkl|tiff?|svs|czi|png|jpe?g|fastq|bam|vcf|gz|zip|tar)\b", re.I)
_PERSON = re.compile(r"\b(?:MRN|URN?|hospital (?:number|no\.?))\W{0,3}\d{5,}|\b(?:DOB|date of birth)\W{1,4}\d", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")

#: 10x with or without its suffix; Xenium; CosMx; Visium HD; MERSCOPE; and a cell ID given as one.
_CELL = re.compile(r"(?<![A-Za-z])[ACGT]{14,16}-\d|(?<![A-Za-z])[ACGT]{16}(?![A-Za-z])|(?<![A-Za-z])[a-p]{8}-\d\b"
                   r"|\bc_\d+_\d+_\d+\b|\bs_\d{3}um_\d{5}_\d{5}|(?<![A-Za-z\d.])\d{16,}(?![A-Za-z\d.])"
                   r"|\b(?:cell|transcript|barcode)[ _]?ids?[\"']?\s*[=:#,|]?\s*[\"']?(?:\d|[a-p]{8}\b)")
_AXIS = (r"(?:(?:cent(?:er|re|roid)|location|global|local|pixel)_?[xy]"
         r"|[xy]_?(?:centroid|location|global|local|pixel|px|um|coord\w*|pos\w*))(?:_\w+)?")
_AT = r"\b(?:at|near|points?|positions?|coordinates?|coords?|locat(?:ed|ion))"
_PLACE = re.compile(
    rf"\b[xy][\"']?\s*[=:]\s*[\"']?-?\d{{2,}}\.\d+(?![\d.]|\s*\*?\s*[xy]\b)"                            # x=847.26
    rf"|\bx[\"']?\s*[=:]\s*[\"']?{_N}[\"']?[,;\s]{{1,4}}(?:and )?[\"']?y[\"']?\s*[=:]\s*[\"']?{_N}"      # x=847, y=326
    r"|\bx\s+-?\d+\.\d+(?:\s?[uµμ]m)?[,;\s]{1,4}(?:and )?y\s+-?\d+\.\d"                              # x 847.26 um, y 326.19
    rf"|\b{_AXIS}[\"']?\s*[=:,|]?\s*[\"']?-?\d"                                                         # center_x: 5021
    rf"|(?:{_AT}|\bcells?)\W{{0,3}}[(\[]\s*{_N}\s*[,;\s]\s*{_N}\s*[)\]]"                                # at (847, 326)
    rf"|[(\[]\s*-?\d{{3,}}\.\d+\s*[,;\s]\s*-?\d{{2,}}\.\d+\s*[)\]]"                                     # (847.26, 326.19)
    rf"|{_AT}\s+{_D}\s*[,;\s]\s*{_D}(?![\d.]|\s*(?:,|and\b|or\b|to\b|%|[a-zµ°]+/|[munp]m\b|°?C\b))",    # at 847.26 326.19
    re.I)

#: One row of a cell table: a number, its cluster, then counts or a position
_ROW = re.compile(rf"(?<![\w.-])\d+[\"']?[\s,;|]+[\"']?(c\d+)[\"']?(?:(?:[\s,;|]+{_N}){{3}}|(?:[\s,;|]+{_D}){{2}})(?![\w-])")

#: A sample called by one of these names nobody, and leaving the word out would leave no sentence whole.
_EVERYDAY = frozenset("""
    a adjacent adult after age aged baseline batch before benign biopsy bladder blood bone brain breast bottom cancer carcinoma
    case cell cells centre center colon control controls core cortex cosmx day disease diseased donor early edge embryo female
    ffpe fixed foetal fetal fresh frozen gut healthy heart high human in infected inflamed intestine kidney knockout ko late left
    lesion liver low lung lymph male marrow medulla merfish merscope metastasis metastatic middle month mouse mutant naive node
    non normal of old ovary pancreas patient pilot placebo positive negative post pre primary prostate rat recurrence region
    relapse rep replicate responder right run sample section skin slide spleen stomach test the thymus thyroid time tissue tonsil
    top treated treatment tumor tumour type untreated uninfected uterus vehicle visium week wild wildtype wt xenium year young
    """.split())


def _tokens(name: str) -> list[str]:
    return re.findall(r"[^\W_]+", name)


def _hidden_names(names: Iterable[str], units: Iterable[str] = ()) -> set[str]:
    """Those that can be kept back. A number of four digits or fewer, one letter, a cluster's ID and an
    everyday word stop ordinary sentences, so tables that reach a model carry codes in their place. The
    code that stands for a donor is no name."""
    taken = {str(u).casefold() for u in units}
    return {n for n in (str(x).strip() for x in names)
            if len(n) > 1 and not (n.isdigit() and len(n) < 5) and not DONOR_CODE.fullmatch(n) and n.casefold() not in taken
            and not all(t.casefold() in _EVERYDAY for t in _tokens(n))}


def _cell_line(line: str) -> tuple[str, list[str]] | None:
    """(its label, its values) for a line that could be one cell: a number, then at most a short label and values."""
    f = [x for x in re.split(r"[\s,;|\"'\[\]{}]+", line) if x]
    if not f or not f[0].isdigit():
        return None
    values = [x for x in f[1:] if re.fullmatch(_N, x, re.I)]
    words = [x for x in f[1:] if not re.fullmatch(_N, x, re.I)]
    return (" ".join(words), values) if values and len(words) <= 4 else None


def _far(line: str) -> bool:
    """Two numbers on one line that could both be positions."""
    return sum(bool(re.search(r"[.e]", x, re.I)) and abs(float(x)) >= 100 for x in _WHOLE.findall(line)) >= 2


def _cell_table(lines: list[str]) -> bool:
    """Do these lines, taken together, read like a table with one row for each cell?

    A result table has a row for a gene or a cluster, so its labels differ. A cell table repeats them,
    or holds two columns of positions, or counts that are mostly zero, or simply goes on and on."""
    if len(lines) < 3:
        return False
    if sum(map(_far, lines)) >= 3:
        return True
    rows = [r for r in map(_cell_line, lines) if r]
    if len(rows) < 3:
        return False
    labels, values = [r[0] for r in rows if r[0]], [x for r in rows for x in r[1]]
    return (len(labels) >= 3 and len(set(labels)) < len(labels) or len(rows) >= 15 and not labels
            or len(values) >= 2 * len(rows) and 3 * sum(float(x) == 0 for x in values) >= len(values))


def _cell_rows(text: str) -> bool:
    """One row of a cell table, or two of one cluster. A table of results has one row for each cluster."""
    of = _ROW.findall(text)
    return len(of) == 1 or len(set(of)) < len(of)


def _lines(text: str) -> list[str]:
    return [x for x in re.split(r"\n|(?<=[\]}]),", text) if x.strip()]


@dataclass(frozen=True)
class Guard:
    """What this study must keep to itself, beyond what every study must."""

    names: frozenset[str] = frozenset()        # samples, donors, patients, and the study's own
    cell_ids: frozenset[str] = frozenset()     # only IDs that are not plain numbers
    in_folder: bool = False                    # for the Data Converter, which works on one folder's files, their names coded

    @classmethod
    def for_study(cls, study: Any, tables: Iterable[Any] | None = None) -> "Guard":
        """``tables`` are the study's own, with the columns ``cell_id``, ``sample`` and ``donor`` where they have them."""
        if tables is None:
            import pandas as pd
            from panoscope.agent.data import by_name, cell_names
            cells, people = (study.viz / "cells.parquet", study.viz / "cells.csv"), study.inputs / "samples.csv"
            tables = [cell_names(*cells)] if any(p.is_file() for p in cells) else []
            tables += [by_name(pd.read_csv(people, dtype=str))] if people.is_file() else []
        names, people, ids = {str(study.id), *map(str, study.manifest.get("samples") or ())}, set(), set()
        for t in tables:
            names |= set(t["sample"].dropna().astype(str).unique()) if "sample" in t else set()
            people |= set(t["donor"].dropna().astype(str).unique()) if "donor" in t else set()
            if "cell_id" in t:
                ids |= {x for x in t["cell_id"].dropna().astype(str) if not x.isdigit()}
        # "Okafor Ngozi" is a person, and either half gives them away. "Tumour_07" has no such halves.
        names |= {w for n in people if re.fullmatch(r"[^\W\d_]+(?:[ ,.'-]+[^\W\d_]+)+", n) for w in _tokens(n) if len(w) > 3}
        return cls(frozenset(_hidden_names(names | people, study.units)), frozenset(ids))

    @cached_property
    def _named(self) -> tuple[re.Pattern[str], re.Pattern[str]]:
        """Whole words, however they are joined. Names of up to three letters keep their capitals: NO is not "no"."""
        def pattern(names: list[str], flags: int = 0) -> re.Pattern[str]:
            each = "|".join(r"[\W_]?".join(map(re.escape, _tokens(n))) for n in sorted(names, key=len, reverse=True) if _tokens(n))
            return re.compile(rf"(?<![^\W_])(?:{each})(?![^\W_])" if each else r"(?!)", flags)
        short = [n for n in self.names if len("".join(_tokens(n))) < 4]
        return pattern(short), pattern([n for n in self.names if n not in short], re.I)

    def finds(self, text: str, names: bool = True) -> str | None:
        """The kind of thing found, or ``None``. Never the thing itself."""
        if _KEY.search(text):
            return "a key"
        if _PATH.search(text) or not self.in_folder and _FILE.search(text):
            return "a file path"
        if names and any(p.search(text) for p in self._named):
            return "a study, sample or patient name"
        if _PERSON.search(text):
            return "a patient's number or date of birth"
        if _EMAIL.search(text):
            return "an email address"
        if _CELL.search(text) or (self.cell_ids and not self.cell_ids.isdisjoint(re.findall(r"[\w.:-]+", text))):
            return "a cell ID"
        if _PLACE.search(text):
            return "a position"
        return "a table of cells" if _cell_table(_lines(text)) or _cell_rows(text) else None

    def without(self, text: str) -> str:
        """``text``, with a note in place of each sentence that holds something. One line in a paper or a
        note must not cost the reader all the rest."""
        if not self.finds(text):
            return text

        def one(s: str) -> str:
            return f"[left out: {kind}]" if (kind := self.finds(s)) else s
        out = "\n".join(" ".join(map(one, re.split(r"(?<=[.!?])\s+", line))) for line in text.split("\n"))
        if _cell_table(_lines(out)):
            keep = [x for x in out.split("\n") if not _cell_line(x) and not _far(x)]
            out = "\n".join([*keep, "[left out: a table of cells]"])
        if self.finds(out):                            # a heading on one line, what it names on the next
            keep = []
            for line in out.split("\n"):
                kind = self.finds(f"{keep[-1]}\n{line}") if keep else None
                keep.append(f"[left out: {kind}]" if kind else line)
            out = "\n".join(keep)
        return re.sub(r"(\[left out: [^\]]+\])(?:\s*\1)+", r"\1", out)
