"""The source registry, the licence gate, and the sources: PanglaoDB, CellMarker 2.0,
the Cell Ontology, and a lab-curated list.

**The licence gate is behaviour, not documentation.** :func:`cache_dir` refuses to
resolve a cache directory inside the repository for a source with
``redistributable=False``, even with ``PANOSCOPE_REFERENCE_DIR`` pointed at the
checkout, so restrictively-licensed data cannot be bundled.

**Registration is data.** ``SOURCES`` is a plain dict, **empty at import**: PanglaoDB
is instantiated per organ, so the study build registers what its tissue needs.

**PanglaoDB is organ-scoped** (ARCHITECTURE §8.1: the join key is the
``(gene, cell type, tissue)`` triple), read from the file's ``organ`` column.

**Offline is a first-class outcome.** Only each source's ``fetch`` touches the
network. ``nodes()``/``edges()`` read the cache or raise :class:`SourceUnavailable`,
and :func:`build` records the source as unavailable rather than returning an empty
graph (see ``graph.Presence``).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import urllib.parse
import urllib.request
import zipfile
from xml.etree import ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Iterator

from panoscope.reference.graph import Edge, Graph, Node, NotClaimable
from panoscope.types.conditions import UNKNOWN, Condition, Conditions, Provenance
from panoscope.types.contracts import ReferenceSource
from panoscope.types.measured import Frame
from panoscope.types.subject import Entity, EntityKind
from panoscope.types.trace import Trace, Traced


class SourceUnavailable(RuntimeError):
    """Raised when a source's data could not be read -- never fetched, or offline.

    Distinct from a plain error because it is an expected outcome, not a bug: the
    caller's correct response is to record the source as unconsulted, which is what
    :func:`build` does. Swallowing it into an empty result would turn a failed
    download into the finding "reference data knows nothing about any of this".
    """


class UnrecognisedSource(ValueError):
    """Raised when a cached file does not have the columns this reader needs.

    The same refusal as ``MethodModule.detect_unit``: never guess a schema. A reader
    that positionally guesses its way through a changed release silently emits edges
    between the wrong columns, and every answer under them is confidently wrong.
    """


class NotRedistributable(RuntimeError):
    """Raised when a non-redistributable source is pointed at the repository tree.

    This is the licence gate. It fires at *path resolution*, before any byte is
    written, so there is no window in which the data exists inside the checkout.
    """


class DuplicateSource(ValueError):
    """Raised when two different sources claim one registry name.

    Overwriting silently would swap the graph's provenance underneath a running
    study, and every edge would still carry the *old* source string.
    """


# --------------------------------------------------------------------------- #
# Where reference data lives. ARCHITECTURE §20's proposed default.
# --------------------------------------------------------------------------- #
def cache_root() -> Path:
    """``$PANOSCOPE_REFERENCE_DIR``, else ``~/.panoscope/reference``.

    Outside the repo by default, which is the point: the gate below then only ever
    fires for someone who deliberately overrode it to a checkout.
    """
    env = os.getenv("PANOSCOPE_REFERENCE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home().joinpath(".panoscope", "reference").resolve()


def _repo_root() -> Path:
    """The working tree this package is checked out in. Resolved lazily, because
    importing a module must not touch the filesystem (``test_import_surface``)."""
    return Path(__file__).resolve().parents[2]


def cache_dir(name: str, release: str, *, redistributable: bool) -> Path:
    """Where one source's release is cached -- and the licence gate.

    A source that may not be redistributed may not resolve a directory inside the
    repository.
    """
    root = cache_root()
    if not redistributable:
        repo = _repo_root()
        if root == repo or repo in root.parents:
            raise NotRedistributable(
                f"{name} is not redistributable ({release}), and the reference cache "
                f"resolves to {root}, inside the repository at {repo}. Fetch it, "
                "never bundle it: point PANOSCOPE_REFERENCE_DIR outside the checkout."
            )
    return root / name / release


# --------------------------------------------------------------------------- #
# The registry. DATA, not types. Empty at import -- see the module docstring.
# --------------------------------------------------------------------------- #
SOURCES: dict[str, ReferenceSource] = {}


def register(src: ReferenceSource) -> None:
    """Add a source to the registry. Refuses a name collision rather than clobbering."""
    if not isinstance(src, ReferenceSource):
        raise TypeError(
            f"{src!r} does not satisfy the ReferenceSource contract: it must declare "
            "name, release, licence, redistributable, conditions(), nodes(), edges()"
        )
    existing = SOURCES.get(src.name)
    # Equality, not identity: re-registering an equal source is idempotent (frozen
    # dataclasses compare by value), while a *different* source under one name is the
    # collision worth refusing.
    if existing is not None and existing != src:
        raise DuplicateSource(
            f"{src.name!r} is already registered to {existing!r}; two sources under "
            "one name would silently swap the provenance on every edge"
        )
    SOURCES[src.name] = src


def get(name: str) -> ReferenceSource | None:
    return SOURCES.get(name)


def build(names: tuple[str, ...] = (), *, srcs: tuple = ()) -> Traced[Graph]:
    """Read the named sources (all registered ones by default) into one graph; ``srcs``
    reads those instances, in order, instead of the registry (a per-study view).

    Never merges: two sources holding a node for one gene contribute two nodes. An
    unreadable source lands in ``Graph.unavailable`` with its reason.
    """
    t = Trace()
    reg = {s.name: s for s in srcs} or SOURCES
    chosen = names or (tuple(reg) if srcs else tuple(sorted(SOURCES)))
    nodes: list[Node] = []
    edges: list[Edge] = []
    consulted: list[str] = []
    unavailable: list[str] = []

    for name in chosen:
        src = reg.get(name)
        if src is None:
            unavailable.append(name)
            t.note("reference:source_unavailable", name,
                   because=("not registered",), refs=(f"source:{name}",))
            continue
        try:
            ns = tuple(src.nodes())
            es = tuple(src.edges())
        except SourceUnavailable as exc:
            unavailable.append(name)
            t.note("reference:source_unavailable", name,
                   because=(str(exc),), refs=(f"source:{name}",))
            continue
        nodes.extend(ns)
        edges.extend(es)
        consulted.append(name)
        t.note("reference:source_read", name,
               because=(f"release {src.release}; licence {src.licence}",
                        f"{len(ns)} nodes, {len(es)} edges"),
               refs=(f"source:{name}",))

    return t.done(Graph(
        nodes=tuple(nodes), edges=tuple(edges),
        consulted=tuple(consulted), unavailable=tuple(unavailable),
    ))


# --------------------------------------------------------------------------- #
# PanglaoDB
# --------------------------------------------------------------------------- #
_PANGLAO_COLUMNS = (
    "species", "official gene symbol", "cell type", "nicknames",
    "ubiquitousness index", "product description", "gene type",
    "canonical marker", "germ layer", "organ",
    "sensitivity_human", "sensitivity_mouse",
    "specificity_human", "specificity_mouse",
)
"""The 2020 release's 14 columns. Read by NAME, never by position; a release that
renames a required one fails loudly (:class:`UnrecognisedSource`).

Five of them are numbers, and none has anywhere to go: ``Edge`` has no numeric field
and its qualifiers reject numeric values.
"""

_REQUIRED_COLUMNS = frozenset(
    {"species", "official gene symbol", "cell type", "organ"}
)


#: PanglaoDB files a cell type under an organ or under a system of the body. T cells are under "Immune system" and under no
#: tissue, so a tissue read by its organ alone has no immune cells, vessels or fibroblasts.
_EVERYWHERE = frozenset({"Immune system", "Vasculature", "Connective tissue", "Epithelium", "Smooth muscle", "Blood"})
_ONE_ORGAN = re.compile(r"airway|pulmonary|aorta|brain|red pulp|chondrocyte|mesothelial", re.I)     # filed there, and found in one place


@dataclass(frozen=True, slots=True)
class PanglaoDB:
    """PanglaoDB's curated cell-type marker table, scoped to one organ.

    Franzén O, Gan L-M, Björkegren JLM. *PanglaoDB: a web server for exploration of
    mouse and human single-cell RNA sequencing data.* Database 2019: baz046.
    ``doi:10.1093/database/baz046`` -- resolved live against Crossref, not recalled.

    **Licence: the site states none** (the CC-BY-4.0 Crossref reports is the
    article's). So ``redistributable`` is ``False``, fail-closed.
    """

    organ: str
    species: str = "Hs"                    # the file's own token; "Mm" for mouse
    everywhere: bool = False               # also the types it files under the whole body, such as its immune system

    release: ClassVar[str] = "27_Mar_2020"
    licence: ClassVar[str] = (
        "unstated by the source (panglaodb.se states only that the data are public "
        "and asks for citation); treated as not redistributable"
    )
    redistributable: ClassVar[bool] = False
    citation: ClassVar[str] = "doi:10.1093/database/baz046"
    filename: ClassVar[str] = "PanglaoDB_markers_27_Mar_2020.tsv.gz"
    url: ClassVar[str] = (
        "https://panglaodb.se/markers/PanglaoDB_markers_27_Mar_2020.tsv.gz"
    )
    @property
    def name(self) -> str:
        """Organ-scoped, because the reference view is per tissue (§7.1, §8.1)."""
        return f"panglaodb:{self.organ.lower()}"

    @property
    def provenance(self) -> str:
        """What every node and edge from this source is stamped with."""
        return f"panglaodb@{self.release}"

    @property
    def path(self) -> Path:
        """The cached file. One download serves every organ, so the cache directory
        is keyed on the source, not on :attr:`name`."""
        return cache_dir(
            "panglaodb", self.release, redistributable=self.redistributable
        ) / self.filename

    # -- reading ----------------------------------------------------------- #
    def _rows(self) -> Iterator[dict[str, str]]:
        """Rows for this organ and species, keys lowercased and stripped.

        Raises :class:`SourceUnavailable` when the file is not cached, which is the
        honest offline answer, and :class:`UnrecognisedSource` when it is cached but
        does not have the columns this reader needs.
        """
        path = self.path
        if not path.is_file():
            raise SourceUnavailable(
                f"{self.name}: {path} is not present. PanglaoDB is not "
                "redistributable, so it is fetched, never bundled -- run "
                "PanglaoDB(...).fetch() or point PANOSCOPE_REFERENCE_DIR at a cache "
                "that has it. Until then the graph records this source as unread."
            )
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            header = {(c or "").strip().lower() for c in (reader.fieldnames or ())}
            missing = sorted(_REQUIRED_COLUMNS - header)
            if missing:
                raise UnrecognisedSource(
                    f"{self.name}: {path} is missing column(s) {missing}. Expected "
                    f"the {len(_PANGLAO_COLUMNS)}-column {self.release} release; "
                    f"found {sorted(header)}. Refusing rather than guessing."
                )
            want = self.organ.strip().lower()
            for raw in reader:
                row = {(k or "").strip().lower(): (v or "").strip()
                       for k, v in raw.items() if k is not None}
                if row.get("organ", "").lower() != want and not (
                        self.everywhere and row["organ"] in _EVERYWHERE and not _ONE_ORGAN.search(row["cell type"])):
                    continue
                if self.species not in row.get("species", "").split():
                    continue
                if not row.get("official gene symbol") or not row.get("cell type"):
                    continue
                yield row

    def nodes(self) -> Iterator[Node]:
        """One node per gene and one per cell type, in file order, deduplicated.

        Gene nicknames become :attr:`Node.aliases` -- §7.2's "is this symbol an
        alias". An alias is navigation; it asserts nothing and carries no citation.
        """
        seen: set[Entity] = set()
        for row in self._rows():
            gene = Entity(EntityKind.GENE, row["official gene symbol"])
            if gene not in seen:
                seen.add(gene)
                aliases = frozenset(
                    a.strip() for a in row.get("nicknames", "").split("|") if a.strip()
                )
                yield Node(entity=gene, source=self.provenance, aliases=aliases)
            ct = Entity(EntityKind.CELL_TYPE, row["cell type"])
            if ct not in seen:
                seen.add(ct)
                yield Node(entity=ct, source=self.provenance)

    def edges(self) -> Iterator[Edge]:
        """One ``gene --marks--> cell type`` edge per row.

        Qualifiers carry organ, species and the curation flag only. ``canonical
        marker`` is re-spelled ``1``/``0`` -> ``yes``/``no``: a curation flag
        (canonical lists are what reference data is *for*, §7.2), which also keeps
        it past ``Edge``'s numeric guard.
        """
        for row in self._rows():
            quals = [
                ("organ", row["organ"]),
                ("species", self.species),
                ("canonical", "yes" if row.get("canonical marker") == "1" else "no"),
            ]
            germ = row.get("germ layer", "")
            if germ and germ.upper() not in ("NA", "N/A"):
                quals.append(("germ_layer", germ))
            yield Edge(
                subject=Entity(EntityKind.GENE, row["official gene symbol"]),
                predicate="marks",
                object=Entity(EntityKind.CELL_TYPE, row["cell type"]),
                source=self.provenance,
                citation=self.citation,
                licence=self.licence,
                qualifiers=tuple(quals),
            )

    def conditions(self) -> Conditions:
        """The conditions THIS SOURCE's edges were established under (§7.5's stamp).

        Analysis method, fixation and segmentation are ``UNKNOWN`` (PanglaoDB
        aggregates over many studies). The required ``FrameRef`` describes the set of
        symbols the source holds an opinion about; it carries no members, so it
        cannot enter a ``MeasuredWorld`` or decide whether anything was measured.
        """
        return _stamp(self, f"panglaodb:organ:{self.organ}",
                      Condition("scRNA-seq", Provenance.STATED))

    # -- fetching (explicit, never implicit) -------------------------------- #
    def fetch(self, *, timeout: float = 120.0) -> Path:
        """Download the markers file into the cache. Never called from a read path."""
        return _download(self.name, self.url, self.path, _is_gzip, timeout)


# --------------------------------------------------------------------------- #
# Shared by every source: the download, and the provenance stamp
# --------------------------------------------------------------------------- #
def _is_gzip(data: bytes) -> bool:
    try:
        with gzip.open(io.BytesIO(data), "rb") as fh:
            fh.read(1)
    except OSError:
        return False
    return True


def _download(name: str, url: str, dest: Path, valid, timeout: float) -> Path:
    """Fetch ``url`` to ``dest`` atomically. ``valid(bytes)`` refuses a 403 page or a
    truncated body, which would otherwise parse as "this release has no rows"."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "Panoscope/0.1 (reference cache)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            data = resp.read()
    except OSError as exc:                 # URLError and friends are OSErrors
        raise SourceUnavailable(
            f"{name}: could not fetch {url}: {exc}. The graph will record this "
            f"source as unread rather than as empty; or place the file at {dest}."
        ) from exc
    if not valid(data):
        raise SourceUnavailable(
            f"{name}: {url} did not return the expected file. Some sites reject "
            f"automated requests; fetch it in a browser and place it at {dest}."
        )
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _stamp(src, tissue: str, assay: Condition) -> Conditions:
    """§7.5's provenance stamp for a marker source. The ``FrameRef`` names the symbols
    the source holds an opinion about and carries no members, so it decides nothing."""
    symbols = frozenset(
        n.entity.id for n in src.nodes() if n.entity.kind is EntityKind.GENE
    )
    frame = Frame(kind=EntityKind.GENE, name=f"{src.name}:curated_symbols",
                  members=symbols)
    return Conditions(
        assay=assay,
        modality=Condition("transcriptomics", Provenance.STATED),
        tissue=Condition(tissue, Provenance.READ),
        method=UNKNOWN, segmentation=UNKNOWN, fixation=UNKNOWN,
        frames=(frame.ref(),),
    )


def _marker_nodes(pairs: Iterator[tuple[str, str]], provenance: str) -> Iterator[Node]:
    """One node per gene and per cell type from ``(gene, cell type)`` pairs, deduplicated."""
    seen: set[Entity] = set()
    for g, ct in pairs:
        for e in (Entity(EntityKind.GENE, g), Entity(EntityKind.CELL_TYPE, ct)):
            if e not in seen:
                seen.add(e)
                yield Node(entity=e, source=provenance)


def _require(name: str, path: Path, header, required: frozenset[str]) -> None:
    missing = sorted(required - set(header))
    if missing:
        raise UnrecognisedSource(
            f"{name}: {path} is missing column(s) {missing}; found {sorted(header)}. "
            "Refusing rather than guessing."
        )


# --------------------------------------------------------------------------- #
# Cell Ontology: structure only (is_a, synonym), never a marker
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CellOntology:
    """The Cell Ontology's ``is_a`` hierarchy and exact synonyms, from a pinned release.

    Diehl AD et al. *The Cell Ontology 2016.* J Biomed Semantics 7:44.
    ``doi:10.1186/s13326-016-0088-7`` (PMID 27377652) -- looked up live, not recalled.
    Licence CC BY 4.0, read from the release header (``terms:license``).
    """

    release: ClassVar[str] = "2026-06-08"
    licence: ClassVar[str] = "CC BY 4.0"
    redistributable: ClassVar[bool] = True
    citation: ClassVar[str] = "doi:10.1186/s13326-016-0088-7"
    name: ClassVar[str] = "cl"
    url: ClassVar[str] = (
        "http://purl.obolibrary.org/obo/cl/releases/2026-06-08/cl-basic.obo"
    )

    @property
    def provenance(self) -> str:
        return f"cl@{self.release}"

    @property
    def path(self) -> Path:
        return cache_dir("cl", self.release,
                         redistributable=self.redistributable) / "cl-basic.obo"

    def _terms(self) -> list[dict]:
        """Live ``CL:`` terms as ``{id, name, synonyms, parents}``; obsolete ones dropped."""
        if not self.path.is_file():
            raise SourceUnavailable(
                f"cl: {self.path} is not present -- run `panoscope reference fetch`."
            )
        terms, cur = [], None
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("["):
                    cur = {"syn": [], "is_a": []} if line == "[Term]" else None
                    if cur is not None:
                        terms.append(cur)
                elif cur is None or ": " not in line:
                    continue
                else:
                    tag, val = line.split(": ", 1)
                    if tag in ("id", "name"):
                        cur[tag] = val
                    elif tag == "is_obsolete" and val == "true":
                        cur["obsolete"] = True
                    elif tag == "is_a":
                        cur["is_a"].append(val.split(" ", 1)[0])
                    elif tag == "synonym" and '" EXACT' in val:
                        cur["syn"].append(val[1:val.index('" EXACT')])
        return [t for t in terms if str(t.get("id", "")).startswith("CL:")
                and t.get("name") and not t.get("obsolete")]

    def nodes(self) -> Iterator[Node]:
        """One cell-type node per term, keyed on its name; the CL id is its alias."""
        for t in self._terms():
            yield Node(entity=Entity(EntityKind.CELL_TYPE, t["name"]),
                       source=self.provenance, aliases=frozenset({t["id"]}))

    def edges(self) -> Iterator[Edge]:
        """``child is_a parent`` between CL terms, and ``synonym --synonym--> name``."""
        terms = self._terms()
        names = {t["id"]: t["name"] for t in terms}
        for t in terms:
            me = Entity(EntityKind.CELL_TYPE, t["name"])
            links = [("is_a", Entity(EntityKind.CELL_TYPE, names[p]), me)
                     for p in t["is_a"] if p in names]
            links += [("synonym", me, Entity(EntityKind.CELL_TYPE, s))
                      for s in t["syn"] if s != t["name"]]
            for pred, obj, subj in links:
                yield Edge(subject=subj, predicate=pred, object=obj,
                           source=self.provenance, citation=self.citation,
                           licence=self.licence)

    def conditions(self) -> Conditions:
        """An ontology was established under no assay; its edges mint no claim to stamp."""
        raise NotClaimable("the Cell Ontology is structure only; it has no conditions")

    def fetch(self, *, timeout: float = 120.0) -> Path:
        return _download(self.name, self.url, self.path,
                         lambda b: b.startswith(b"format-version:"), timeout)


# --------------------------------------------------------------------------- #
# CellMarker 2.0
# --------------------------------------------------------------------------- #
_CM_REQUIRED = frozenset({"species", "tissue_class", "cell_name", "Symbol"})
_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _xlsx_rows(path: Path) -> Iterator[list[str]]:
    """The first sheet of an .xlsx, row by row, as strings. Stdlib only: a
    shared-strings table plus one sheet is all CellMarker's file needs."""
    def col(ref: str) -> int:
        n = 0
        for ch in ref:
            if not ch.isalpha():
                break
            n = n * 26 + ord(ch.upper()) - 64
        return n - 1

    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for _, el in ElementTree.iterparse(z.open("xl/sharedStrings.xml")):
                if el.tag == _XL + "si":
                    shared.append("".join(t.text or "" for t in el.iter(_XL + "t")))
                    el.clear()
        for _, row in ElementTree.iterparse(z.open("xl/worksheets/sheet1.xml")):
            if row.tag != _XL + "row":
                continue
            cells = {}
            for c in row.iter(_XL + "c"):
                kind = c.get("t")
                if kind == "s":
                    v = shared[int(c.findtext(_XL + "v") or 0)]
                elif kind == "inlineStr":
                    v = "".join(t.text or "" for t in c.iter(_XL + "t"))
                else:
                    v = c.findtext(_XL + "v") or ""
                cells[col(c.get("r", ""))] = v.strip()
            row.clear()
            yield [cells.get(i, "") for i in range(max(cells, default=-1) + 1)]


@dataclass(frozen=True, slots=True)
class CellMarker:
    """CellMarker 2.0's curated marker table, scoped to one ``tissue_class``, human only.

    Hu C et al. *CellMarker 2.0.* Nucleic Acids Res 51:D870 (2023).
    ``doi:10.1093/nar/gkac947`` (PMID 36300619) -- looked up live, not recalled.
    Each row's own ``PMID`` is its citation; it is a citation only, never a value.
    """

    tissue: str
    normal: bool | None = None     # True: "Normal" rows only; False: disease rows; None: all
    species: str = "Human"

    release: ClassVar[str] = "2.0"
    licence: ClassVar[str] = (
        "no redistribution licence found (the download site could not be read "
        "when this was written); treated as not redistributable"
    )
    redistributable: ClassVar[bool] = False
    citation: ClassVar[str] = "doi:10.1093/nar/gkac947"
    url: ClassVar[str] = ("http://bio-bigdata.hrbmu.edu.cn/CellMarker/"
                          "CellMarker_download_files/file/Cell_marker_All.xlsx")

    @property
    def name(self) -> str:
        return f"cellmarker:{self.tissue.lower()}"

    @property
    def provenance(self) -> str:
        return f"cellmarker@{self.release}"

    @property
    def path(self) -> Path:
        return cache_dir("cellmarker", self.release,
                         redistributable=self.redistributable) / "Cell_marker_All.xlsx"

    def _rows(self) -> Iterator[dict[str, str]]:
        if not self.path.is_file():
            raise SourceUnavailable(f"{self.name}: {self.path} is not present. {_CM_BROWSER}"
                                    .format(url=self.url, path=self.path))
        rows = _xlsx_rows(self.path)
        header = next(rows, [])
        _require(self.name, self.path, header, _CM_REQUIRED)
        want = self.tissue.strip().lower()
        for vals in rows:
            row = dict(zip(header, vals))
            if (row.get("species") == self.species
                    and row.get("tissue_class", "").lower() == want
                    and row.get("Symbol") and row.get("cell_name")
                    and (self.normal is None
                         or (row.get("cancer_type", "").lower() == "normal") == self.normal)):
                yield row

    def nodes(self) -> Iterator[Node]:
        return _marker_nodes(((r["Symbol"], r["cell_name"]) for r in self._rows()),
                             self.provenance)

    def edges(self) -> Iterator[Edge]:
        """One ``gene --marks--> cell type`` per row; no panel field, resolved at read."""
        for r in self._rows():
            pmid = r.get("PMID", "")
            quals = [("tissue", self.tissue), ("species", self.species)]
            if r.get("cancer_type"):
                quals.append(("cancer_type", r["cancer_type"]))
            # ponytail: column name from the 2.0 paper's file layout; unverified against
            # the real file until one is read. Absent, names join through CL synonyms.
            cl = r.get("cellontology_id", "").replace("_", ":")
            if cl.startswith("CL:"):
                quals.append(("cl_id", cl))
            yield Edge(
                subject=Entity(EntityKind.GENE, r["Symbol"]), predicate="marks",
                object=Entity(EntityKind.CELL_TYPE, r["cell_name"]),
                source=self.provenance,
                citation=f"pmid:{pmid}" if pmid.isdigit() else self.citation,
                licence=self.licence, qualifiers=tuple(quals),
            )

    def conditions(self) -> Conditions:
        return _stamp(self, f"cellmarker:tissue_class:{self.tissue}",
                      Condition("mixed (curated from experiments and sequencing)",
                                Provenance.STATED))

    def fetch(self, *, timeout: float = 300.0) -> Path:
        try:
            return _download("cellmarker", self.url, self.path,
                             lambda b: zipfile.is_zipfile(io.BytesIO(b)), timeout)
        except SourceUnavailable as exc:
            raise SourceUnavailable(f"{exc} "
                                    + _CM_BROWSER.format(url=self.url, path=self.path)) from exc


_CM_BROWSER = ("The CellMarker site often refuses automated downloads: open {url} in a "
               "browser, save Cell_marker_All.xlsx as {path}, and Panoscope reads it from there.")


# --------------------------------------------------------------------------- #
# Lab-curated list: the lab's own file, never fetched
# --------------------------------------------------------------------------- #
_LAB_REQUIRED = frozenset({"cell_type", "gene", "tissue"})


@dataclass(frozen=True, slots=True)
class LabCurated:
    """A lab-provided CSV (``cell_type, gene, tissue`` + optional ``note``, ``citation``,
    ``canonical`` yes/no), scoped to one tissue. Without a citation an edge cites the
    file by its digest."""

    file: Path
    tissue: str

    licence: ClassVar[str] = "lab"
    redistributable: ClassVar[bool] = False     # the lab's to share, not ours

    @property
    def name(self) -> str:
        return f"lab:{self.tissue.lower()}"

    @property
    def release(self) -> str:
        """The file's content digest, so an edited list is a new release."""
        p = Path(self.file)
        return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "unread"

    def _rows(self) -> Iterator[dict[str, str]]:
        p = Path(self.file)
        if not p.is_file():
            raise SourceUnavailable(f"{self.name}: {p} is not present")
        with p.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = [(c or "").strip().lower() for c in reader.fieldnames or ()]
            _require(self.name, p, header, _LAB_REQUIRED)
            want = self.tissue.strip().lower()
            for raw in reader:
                row = {(k or "").strip().lower(): (v or "").strip()
                       for k, v in raw.items() if k is not None}
                if row["tissue"].lower() == want and row["gene"] and row["cell_type"]:
                    yield row

    def nodes(self) -> Iterator[Node]:
        return _marker_nodes(((r["gene"], r["cell_type"]) for r in self._rows()),
                             f"lab@{self.release}")

    def edges(self) -> Iterator[Edge]:
        rows = list(self._rows())        # SourceUnavailable before the file is hashed
        digest = hashlib.sha256(Path(self.file).read_bytes()).hexdigest()
        for r in rows:
            quals = [("tissue", self.tissue)]
            if r.get("note"):
                quals.append(("note", r["note"]))
            if r.get("canonical", "").lower() == "no":   # a supporting marker, as PanglaoDB flags
                quals.append(("canonical", "no"))
            yield Edge(
                subject=Entity(EntityKind.GENE, r["gene"]), predicate="marks",
                object=Entity(EntityKind.CELL_TYPE, r["cell_type"]),
                source=f"lab@{digest[:12]}",
                citation=r.get("citation") or f"file:sha256:{digest}",
                licence=self.licence, qualifiers=tuple(quals),
            )

    def conditions(self) -> Conditions:
        return _stamp(self, f"lab:tissue:{self.tissue}",
                      Condition("lab-curated list", Provenance.STATED))


@dataclass(frozen=True, slots=True)
class LabSynonyms:
    """A lab-provided ``synonym, cell_type`` CSV: structure only, like the Cell Ontology's
    synonyms. Never a marker; cites the file by its digest."""

    file: Path

    licence: ClassVar[str] = "lab"
    redistributable: ClassVar[bool] = False
    name: ClassVar[str] = "lab-synonyms"

    @property
    def release(self) -> str:
        p = Path(self.file)
        return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "unread"

    def _rows(self) -> list[dict[str, str]]:
        p = Path(self.file)
        if not p.is_file():
            raise SourceUnavailable(f"{self.name}: {p} is not present")
        with p.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            _require(self.name, p, [(c or "").strip().lower() for c in reader.fieldnames or ()],
                     frozenset({"synonym", "cell_type"}))
            rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                    for r in reader]
        return [r for r in rows if r["synonym"] and r["cell_type"]]

    def nodes(self) -> Iterator[Node]:
        return iter(())

    def edges(self) -> Iterator[Edge]:
        rows = self._rows()
        digest = hashlib.sha256(Path(self.file).read_bytes()).hexdigest()
        for r in rows:
            yield Edge(subject=Entity(EntityKind.CELL_TYPE, r["synonym"]), predicate="synonym",
                       object=Entity(EntityKind.CELL_TYPE, r["cell_type"]),
                       source=f"lab@{digest[:12]}", citation=f"file:sha256:{digest}",
                       licence=self.licence)

    def conditions(self) -> Conditions:
        raise NotClaimable("a synonym list is structure only; it has no conditions")


# --------------------------------------------------------------------------- #
# Tissue words -> UBERON candidates, looked up live in EBI OLS4 at intake
# --------------------------------------------------------------------------- #
OLS_SEARCH = "https://www.ebi.ac.uk/ols4/api/search"
UBERON_ID = re.compile(r"UBERON:\d{7}")


def uberon_candidates(text: str, *, timeout: float = 20.0) -> list[tuple[str, str]]:
    """``(UBERON id, label)`` terms matching the biologist's tissue words or typed id,
    from EBI OLS4. Offline is :class:`SourceUnavailable`, never an empty answer."""
    text = text.strip()
    q = {"q": text, "ontology": "uberon", "type": "class", "rows": "10"}
    if UBERON_ID.fullmatch(text):
        q |= {"queryFields": "obo_id", "exact": "true"}
    req = urllib.request.Request(f"{OLS_SEARCH}?{urllib.parse.urlencode(q)}",
                                 headers={"User-Agent": "Panoscope/0.1 (tissue lookup)",
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            docs = json.load(resp)["response"]["docs"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SourceUnavailable(f"tissue lookup (EBI OLS4) failed: {exc}. The study keeps "
                                "its tissue words; organ-keyed sources stay unread.") from exc
    return list(dict.fromkeys((str(d["obo_id"]), str(d["label"])) for d in docs
                              if UBERON_ID.fullmatch(str(d.get("obo_id", "")))
                              and d.get("label")))


# --------------------------------------------------------------------------- #
# Tissue (ontology id) -> each source's own organ key. Explicit; no fallback.
# --------------------------------------------------------------------------- #
# Organ names as in PanglaoDB's file; ids and their names looked up in EBI OLS4 on 2027-01-02.
# A tissue with no organ of its own there is read for the cell types found in every tissue.
# ponytail: no CellMarker keys, because its file could not be downloaded to check them (404 on 2027-01-02).
_ORGANS: tuple[tuple[str, str, str], ...] = (            # UBERON id, PanglaoDB organ, the words a person uses
    ("UBERON:0000310", "Mammary gland", "breast|mammary"),
    ("UBERON:0002113", "Kidney", "kidney|renal"),
    ("UBERON:0002048", "Lungs", "lung|lungs|pulmonary"),
    ("UBERON:0002107", "Liver", "liver|hepatic|hepatocellular"),
    ("UBERON:0000955", "Brain", "brain|glioma|glioblastoma"),
    ("UBERON:0000956", "Brain", "cortex"),
    ("UBERON:0002421", "Brain", "hippocampus|hippocampal"),
    ("UBERON:0000948", "Heart", "heart|cardiac"),
    ("UBERON:0001264", "Pancreas", "pancreas|pancreatic"),
    ("UBERON:0002097", "Skin", "skin|melanoma"),
    ("UBERON:0001155", "GI tract", "colon|colonic|colorectal"),
    ("UBERON:0000059", "GI tract", "large intestine"),
    ("UBERON:0002108", "GI tract", "small intestine|ileum|jejunum|duodenum"),
    ("UBERON:0000160", "GI tract", "intestine|intestinal|gut"),
    ("UBERON:0001052", "GI tract", "rectum|rectal"),
    ("UBERON:0000945", "GI tract", "stomach|gastric"),
    ("UBERON:0002046", "Thyroid", "thyroid"),
    ("UBERON:0001474", "Bone", "bone"),
    ("UBERON:0002371", "Bone", "bone marrow"),
    ("UBERON:0001255", "Urinary bladder", "bladder|urothelial"),
    ("UBERON:0000992", "Reproductive", "ovary|ovarian"),
    ("UBERON:0000473", "Reproductive", "testis|testicular"),
    ("UBERON:0001987", "Placenta", "placenta|placental"),
    ("UBERON:0002370", "Thymus", "thymus|thymic"),
    ("UBERON:0001134", "Skeletal muscle", "skeletal muscle"),
    ("UBERON:0002369", "Adrenal glands", "adrenal"),
    ("UBERON:0000970", "Eye", "eye|retina|retinal"),
    ("UBERON:0000167", "Oral cavity", "oral cavity"),
    ("UBERON:0000029", "", "lymph node|lymph nodes"),
    ("UBERON:0002372", "", "tonsil|tonsils"),
    ("UBERON:0002106", "", "spleen|splenic"),
    ("UBERON:0002367", "", "prostate|prostatic"),
)
TISSUE_KEYS: dict[str, dict[str, str]] = {i: {"panglaodb": organ} for i, organ, _ in _ORGANS}


def organ_key(tissue: str, source: str) -> str | None:
    """The source's key for a tissue, given as a UBERON id or in a person's words, or ``None`` -- which reads "not in reference
    data". Never another tissue's key: words that name two organs ("breast cancer in the liver") name none."""
    if tissue in TISSUE_KEYS or source != "panglaodb":
        return TISSUE_KEYS.get(tissue, {}).get(source)
    named = {organ for _, organ, words in _ORGANS if re.search(rf"\b(?:{words})\b", tissue, re.I)}
    return named.pop() if len(named) == 1 else None


def tissue_id(words: str) -> str:
    """The UBERON id of the one tissue that a person's words name, or nothing."""
    named = {i for i, _, rx in _ORGANS if re.search(rf"\b(?:{rx})\b", words, re.I)}
    return named.pop() if len(named) == 1 else ""


def fetchable() -> tuple:
    """One instance per downloadable file. Scope is irrelevant to ``fetch``/``path``."""
    return (CellOntology(), CellMarker(""), PanglaoDB(""))
