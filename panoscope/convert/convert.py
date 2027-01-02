"""Try a mapping, and convert with it once every check passes and a person has confirmed it.

The originals are only read, and their fingerprints are compared before and after. What is
written is the tidy study input Panoscope reads today, plus a SpatialData store when
``spatialdata`` is installed::

    inputs/panel.parquet     gene, ensembl_id, annotation     measured genes, no controls
    inputs/counts.parquet    cell_id + one column per gene    raw counts, when the files hold counts
    inputs/samples.csv       sample, donor                    a donor by a code, D1 up, never by name
    inputs/conversion.json   the mapping, the checks, who confirmed what, and file fingerprints
    viz/cells.parquet, .csv  cell_id, cluster, x, y, sample   micrometres; cluster is blank when none is known
    viz/expr.parquet         cell_id + one column per gene    ln(1 + count / cell total * 10,000)
    spatial.zarr             optional

Both cell tables hold the same rows: the csv is for people and for readers that want one, the
parquet keeps an id like 007 and a cluster called 1 as text, so they still join and match.

It writes no manifest: tissue, platform and clustering are declared at intake (:mod:`.load`),
not guessed here.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from panoscope.convert import inspect as look
from panoscope.convert.inspect import CannotInspect
from panoscope.convert.mapping import (
    UNMATCHED, XY, Controls, FormatMapping, GeneInfo, Genes, Joined, Part, Samples,
)
from panoscope.data import layout
from panoscope.platforms.base import digest
from panoscope.platforms.xenium import is_control_probe

#: Median distance to the nearest cell, in micrometres. Above 25 is where pixels (0.1 to 0.2 um)
#: read as micrometres land: 8 um at Xenium's 0.2125 um a pixel is 38.
SPACING_UM = (3.0, 25.0)
#: Longer than any slide area these instruments image.
MAX_EXTENT_UM = 60_000.0
_SAMPLE_LIKE = re.compile(r"sample|donor|patient|subject|individual|animal|mouse|slide|slice|section", re.I)
_DONOR_LIKE = re.compile(r"donor|patient|subject|individual|animal|mouse", re.I)


class ConversionRefused(ValueError):
    """The mapping cannot be converted. The message names the file, column or check."""


@dataclass(frozen=True, slots=True)
class ConversionCheck:
    name: str
    status: Literal["passed", "failed", "not checked"]     # "not checked": the files cannot say
    detail: str


@dataclass(frozen=True, slots=True)
class Confirmed:
    """What a person states. It is compared with the files, not just recorded."""

    genes: int | None = None                    # how many genes were measured
    controls: int | tuple[str, ...] | None = None    # how many rows are controls, or all their names if some were missed
    units: str | None = None                    # "micrometre" or "pixel"
    donors: Mapping[str, str] | None = None     # sample -> donor; one entry names an unnamed sample
    um_per_pixel: float | None = None           # only when the units are pixels
    xy: tuple[str, str] | None = None           # the x and the y column, only when nothing shows which is which


@dataclass(frozen=True, slots=True)
class Converted:
    out: Path
    checks: tuple[ConversionCheck, ...]
    notes: tuple[str, ...]


@dataclass(eq=False)
class _Loaded:
    ids: np.ndarray
    names: np.ndarray            # every feature, controls included
    control: np.ndarray          # mask over ``names``
    x: Any                       # cells by features, sparse
    xy: np.ndarray               # micrometres
    samples: np.ndarray | None
    donor_of: dict[str, str]     # what the files say; {} when they say nothing
    clusters: np.ndarray | None
    strays: str                  # clustered cells that are not among the counted ones
    outlines: pd.DataFrame | None
    source: tuple[int, int, float]                       # cells, features, total, read separately
    left_out: tuple[int, float] = (0, 0.0)               # cells, counts
    unmatched: list[str] = field(default_factory=list)
    repeated: list[str] = field(default_factory=list)    # files listing a cell twice


# ---- reading ------------------------------------------------------------------- #
class _Source:
    """The original files, read only. One open .h5ad, or table of a SpatialData store, is shared by every part."""

    def __init__(self, folder: Path | str) -> None:
        self.folder, self._h5, self._headers = Path(folder), {}, {}

    def path(self, name: str) -> Path:
        return look.resolve(self.folder, name)

    def h5(self, name: str) -> Any:
        if name not in self._h5:
            self._h5[name] = look.open_h5ad(self.path(name), backed=False)
        return self._h5[name]

    def is_h5(self, name: str) -> bool:
        return look._kind(self.path(name)) == "h5ad"

    def header(self, name: str) -> tuple[str, ...]:
        if name not in self._headers:
            if self.is_h5(name):
                a = look.open_h5ad(self.path(name))         # the counts stay on disk
                a.file.close()
                self._headers[name] = (*(f"obs/{c}" for c in a.obs.columns), *(f"var/{c}" for c in a.var.columns))
            else:
                self._headers[name] = look.header(self.path(name)) if look._kind(self.path(name)) == "table" else ()
        return self._headers[name]

    def columns(self, name: str, wanted: list[str], text: tuple[str, ...] = ()) -> pd.DataFrame:
        wanted = list(dict.fromkeys(wanted))
        if self.is_h5(name):
            return pd.DataFrame({c: self._h5_column(name, c) for c in wanted})
        if missing := [c for c in wanted if c not in self.header(name)]:
            raise ConversionRefused(f"{name} has no column {', '.join(missing)}")
        return look.read_table(self.path(name), text=text, columns=tuple(wanted))

    def _h5_column(self, name: str, column: str) -> np.ndarray:
        a, (where, _, key) = self.h5(name), column.partition("/")
        try:
            if where in ("obs", "var"):
                df = getattr(a, where)
                return np.asarray(df.index if key == "_index" else df[key])
            if where == "obsm":
                key, _, i = key.rpartition("/")
                return np.asarray(a.obsm[key])[:, int(i)]
        except (KeyError, IndexError, ValueError):
            pass
        raise ConversionRefused(f"{name} has no {column}")

    def with_ids(self, name: str, id_spec: str, others: list[str], text: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
        parts = [id_spec] if self.is_h5(name) and "+" not in id_spec or id_spec in self.header(name) \
            else id_spec.split("+")
        df = self.columns(name, [*parts, *others], text=(*parts, *(others if text else ())))
        if df[parts].isna().any(axis=None):
            raise ConversionRefused(f"{name} has rows with no {id_spec}")
        ids = look.as_text(df[parts[0]])
        for p in parts[1:]:
            ids = ids + "_" + look.as_text(df[p])
        return ids.to_numpy(dtype=object), df


def _not_genes(m: FormatMapping) -> set[str]:
    """In a table with one column per gene, the columns that are something else."""
    return {*m.cells.column.split("+"), m.cells.column, *m.genes.not_genes}


def _numbers(df: pd.DataFrame, part: XY) -> np.ndarray:
    try:
        return df[[part.x, part.y]].to_numpy(dtype=float)
    except ValueError:
        raise ConversionRefused(f"{part.x} and {part.y} of {part.file} are not numbers") from None


def _matrix(src: _Source, m: FormatMapping) -> tuple[np.ndarray, np.ndarray, Any, tuple[int, int, float], float]:
    """ids, features, cells-by-features, (cells, features, total) tallied separately, counts with no cell."""
    from scipy import sparse

    if m.layout == "mtx":
        from scipy.io import mmread
        ids, _ = src.with_ids(m.cells.file, m.cells.column, [])
        names = src.columns(m.genes.file, [m.genes.column])[m.genes.column].to_numpy(dtype=object)
        path = src.path(m.counts.file)
        n_f, n_c, _ = look.mtx_size(path)
        if (n_f, n_c) != (len(names), len(ids)):
            raise ConversionRefused(f"{m.counts.file} is {n_f} by {n_c}, but {m.genes.file} lists {len(names)} "
                                    f"features and {m.cells.file} lists {len(ids)} cells")
        try:
            x = sparse.csr_matrix(mmread(path)).T.tocsr()
            flat = pd.read_csv(path, sep=r"\s+", comment="%", header=None, usecols=[2])[2]
        except Exception as exc:  # noqa: BLE001 - a broken matrix, named
            raise ConversionRefused(f"{m.counts.file} cannot be read as a matrix ({type(exc).__name__})") from exc
        return ids, names, x, (n_c, n_f, float(flat.iloc[1:].sum())), 0.0       # first line is the size

    if m.layout == "h5ad":
        a, col = src.h5(m.counts.file), m.counts.column or "X"
        where, _, key = col.partition("/")
        if col != "X" and not (where == "layers" and key in a.layers):
            raise ConversionRefused(f"{m.counts.file} has no {col}")
        raw = a.X if col == "X" else a.layers[key]
        if raw is None:
            raise ConversionRefused(f"{m.counts.file} has no {col}")
        ids, _ = src.with_ids(m.cells.file, m.cells.column, [])
        names = src.columns(m.genes.file, [m.genes.column])[m.genes.column].astype(str).to_numpy(dtype=object)
        if raw.shape != (len(ids), len(names)):
            raise ConversionRefused(f"{col} is {raw.shape[0]} by {raw.shape[1]}, not {len(ids)} by {len(names)}")
        return ids, names, sparse.csr_matrix(raw), (*raw.shape, float(raw.sum())), 0.0

    if m.layout == "wide":
        # ponytail: the whole table in memory; read in chunks if a wide file ever outgrows it.
        ids, _ = src.with_ids(m.cells.file, m.cells.column, [])
        names = [c for c in src.header(m.counts.file) if c not in _not_genes(m)]
        df = src.columns(m.counts.file, names)
        if bad := [c for c in names if not pd.api.types.is_numeric_dtype(df[c])]:
            raise ConversionRefused(f"{m.counts.file}: {', '.join(bad[:5])} hold text, so they are not genes")
        if len(df) != len(ids):
            raise ConversionRefused(f"{m.counts.file} has {len(df)} rows and {m.cells.file} has {len(ids)} cells")
        x = sparse.csr_matrix(df.to_numpy(dtype=float))
        return ids, np.array(names, dtype=object), x, (len(df), len(names), float(sum(df[c].sum() for c in names))), 0.0

    # long: one row per cell and gene, or one per molecule
    if not m.genes.column:
        raise ConversionRefused("a long table needs the column holding the gene name")
    value = [m.counts.column] if m.counts.column else []
    row_ids, df = src.with_ids(m.counts.file, m.cells.column if m.cells.file == m.counts.file
                               else m.positions.cell_id, [m.genes.column, *value])
    n = pd.to_numeric(df[value[0]], errors="coerce").to_numpy() if value else np.ones(len(df))
    ids = pd.unique(row_ids) if m.cells.file == m.counts.file else src.with_ids(m.cells.file, m.cells.column, [])[0]
    cell, names = pd.Index(pd.unique(ids)).get_indexer(row_ids), pd.Index(df[m.genes.column].astype(str))
    genes = names.unique()
    keep = cell >= 0
    x = sparse.coo_matrix((n[keep], (cell[keep], genes.get_indexer(names)[keep])),
                          shape=(len(pd.unique(ids)), len(genes))).tocsr()
    lost = float(n[~keep].sum())
    return ids, genes.to_numpy(dtype=object), x, (len(pd.unique(ids)), len(genes), float(n.sum())), lost


def _control_mask(src: _Source, m: FormatMapping, names: np.ndarray) -> np.ndarray:
    c = m.controls
    if c is None:
        return np.zeros(len(names), dtype=bool)
    marked = set(c.names)
    if c.starts_with:
        begins = {n for n in names if str(n).startswith(c.starts_with)}
        if not begins:
            raise ConversionRefused(f"nothing in {c.file} has a name that starts with {' or '.join(c.starts_with)}")
        marked |= begins
    if c.values:
        if c.file != m.genes.file or not m.genes.column:
            raise ConversionRefused("controls marked by a column must be in the file that lists the genes; "
                                    "otherwise give their names")
        df = src.columns(c.file, [m.genes.column, c.column]).astype(str)
        is_c = df[c.column].isin(c.values)
        if absent := set(c.values) - set(df[c.column]):
            raise ConversionRefused(f"no row of {c.file} has {c.column} = {', '.join(sorted(absent))}")
        typed = set(df[m.genes.column][is_c])
        if both := typed & set(df[m.genes.column][~is_c]):
            raise ConversionRefused(f"marked both as a control and as a gene: {', '.join(sorted(both)[:5])}")
        marked |= typed
    if absent := marked - set(names):
        raise ConversionRefused(f"{len(absent)} control(s) are not in the data: {', '.join(sorted(absent)[:5])}")
    return np.isin(names.astype(str), list(marked))


def _alike(ids: pd.Index, other: pd.Index) -> str:
    return f"(ids look like {look.shape_of(ids[0])!r} and {look.shape_of(other[0])!r})" if len(other) else "(it is empty)"


def in_clusters(ids: pd.Index, given: pd.Series) -> tuple[np.ndarray, str]:
    """The cluster of each of ``ids``, blank ones left out, and how many of the ``given`` cells are not among them."""
    given = look.as_text(given).loc[lambda c: c != ""]
    outside = given.index.difference(ids)
    return given.reindex(ids).to_numpy(dtype=object), "" if not len(outside) else (
        f"{len(outside):,} of {len(given):,} clustered cells are not among the counted cells {_alike(ids, outside)}")


def _load(src: _Source, m: FormatMapping, given: pd.Series | None = None) -> _Loaded:
    """``given`` holds a cluster for each cell id, from outside the folder. It replaces the mapping's."""
    ids, names, x, source, lost = _matrix(src, m)
    control = _control_mask(src, m, names)
    p, repeated = m.positions, []

    def per_cell(part, id_spec, columns, text=False):
        pid, df = src.with_ids(part.file, id_spec, columns, text)
        if pd.Index(pid).has_duplicates:
            repeated.append(part.file)
        return df[columns].set_axis(pd.Index(pid)).loc[lambda d: ~d.index.duplicated()]

    if pd.Index(ids).has_duplicates:
        repeated.append(m.cells.file)
        if m.layout != "long":
            first = ~pd.Index(ids).duplicated()
            x, ids = x[np.flatnonzero(first)], ids[first]
        ids = pd.unique(ids)
    tables = {"positions": per_cell(p, p.cell_id, [p.x, p.y])}
    if m.samples:
        cols = [m.samples.column] + ([m.samples.donor_column] if m.samples.donor_column else [])
        tables["samples"] = per_cell(m.samples, m.samples.cell_id, cols, text=True)
    index, common, unmatched = pd.Index(ids), pd.Index(ids), []
    if not len(index):
        raise ConversionRefused(f"{m.cells.file} lists no cell")

    for what, t in tables.items():
        a, b = len(index.difference(t.index)), len(t.index.difference(index))
        if a or b:
            f = p.file if what == "positions" else m.samples.file
            unmatched.append(f"{a} counted cells are not in the {what} of {f} and {b} in the {what} are not counted "
                             + _alike(index, t.index))
        common = common[common.isin(t.index)]
    if not len(common):
        raise ConversionRefused("no cell is in every file: " + "; ".join(unmatched))
    if lost:
        unmatched.append(f"{lost:,.0f} counts belong to no listed cell")
    rows = index.get_indexer(common)
    lost += float(x.sum() - x[rows].sum())
    xy = _numbers(tables["positions"].loc[common], p)
    scale = (m.um_per_pixel or 1.0) if m.units == "pixel" else 1.0      # no size known: left in pixels, see _checks
    samples, donor_of = None, {}
    if m.samples:
        s = tables["samples"].loc[common].apply(lambda c: look.as_text(c).reindex(c.index).fillna(""))
        samples = s[m.samples.column].to_numpy(dtype=object)
        if (samples == "").any():
            raise ConversionRefused(f"{m.samples.file} has cells with no {m.samples.column}")
        if m.samples.donor_column:
            pairs = s.drop_duplicates()
            if pairs[m.samples.column].duplicated().any() or (pairs[m.samples.donor_column] == "").any():
                raise ConversionRefused("a sample has no donor, or more than one, in "
                                        f"{m.samples.file}: {m.samples.donor_column}")
            donor_of = dict(zip(pairs[m.samples.column], pairs[m.samples.donor_column]))
    clusters, strays = None, ""
    if given is None and m.clusters:
        given = per_cell(m.clusters, m.clusters.cell_id, [m.clusters.column], text=True)[m.clusters.column]
    elif given is not None and given.index.has_duplicates:
        repeated.append("the clusters given")
        given = given[~given.index.duplicated()]
    if given is not None:
        clusters, strays = in_clusters(index, given)
        clusters = clusters[rows]
    outlines = None
    if m.outlines:
        oid, df = src.with_ids(m.outlines.file, m.outlines.cell_id, [m.outlines.x, m.outlines.y])
        outlines = pd.DataFrame(_numbers(df, m.outlines) * scale, columns=["x", "y"]).assign(id=oid)
    return _Loaded(common.to_numpy(dtype=object), names, control, x[rows], xy * scale, samples, donor_of, clusters,
                   strays, outlines, source, (len(index) - len(common), lost), unmatched, repeated)


# ---- checks -------------------------------------------------------------------- #
def _axis(column: str) -> str:
    """"x" or "y" when a column name says so: x_centroid, center_y, CenterX_global_px."""
    leaf = re.sub(r"([a-z])([A-Z])", r"\1 \2", column).lower()
    found = set(re.findall(r"(?<![a-z])([xy])(?![a-z])", leaf))
    return found.pop() if len(found) == 1 else ""


def asks_xy(m: FormatMapping, checks: tuple[ConversionCheck, ...]) -> bool:
    """True when neither the column names nor an outline or image show which way round x and y are."""
    shown = any(c.name == "x and y" and c.status == "passed" for c in checks)
    return not shown and (_axis(m.positions.x), _axis(m.positions.y)) != ("x", "y")


def _spacing(xy: np.ndarray, samples: np.ndarray | None) -> float:
    from scipy.spatial import cKDTree

    rng, near = np.random.default_rng(0), []
    groups = [slice(None)] if samples is None else [samples == s for s in pd.unique(samples)]
    for g in groups:
        pts = xy[g]
        if len(pts) > 1:
            ask = pts[rng.choice(len(pts), min(len(pts), 20_000), replace=False)]
            near.append(cKDTree(pts).query(ask, k=2)[0][:, 1])
    return float(np.median(np.concatenate(near))) if near else float("nan")


def _swap(src: _Source, m: FormatMapping, d: _Loaded) -> ConversionCheck:
    name, p = "x and y", m.positions
    if _axis(p.x) == "y" and _axis(p.y) == "x":
        return ConversionCheck(name, "failed", f"in {p.file}, x is read from {p.x!r} and y from {p.y!r}: they look swapped")
    seen = []
    if d.outlines is not None:
        box = d.outlines.groupby("id")[["x", "y"]].agg(["min", "max"]).reindex(d.ids)
        has = box.notna().all(axis=1).to_numpy()
        if not has.any():
            return ConversionCheck(name, "failed", "no outline belongs to a counted cell")
        lo, hi = (box.xs(k, axis=1, level=1).to_numpy()[has] for k in ("min", "max"))
        pts = d.xy[has]
        inside, turned = (float(((q >= lo) & (q <= hi)).all(axis=1).mean()) for q in (pts, pts[:, ::-1]))
        if inside < 0.9:
            return ConversionCheck(name, "failed", f"only {inside:.0%} of cells sit inside their own outline"
                                   + (f", but {turned:.0%} do with x and y swapped" if turned > inside else ""))
        seen.append(f"{inside:.0%} of cells sit inside their own outline")
    if m.image:
        size = np.array(look.image_size(src.path(m.image.file)), dtype=float) * (m.um_per_pixel or 1.0)
        lo, hi = d.xy.min(axis=0), d.xy.max(axis=0)

        def fits(s):
            return bool((lo >= -0.01 * s).all() and (hi <= 1.01 * s).all())
        if not fits(size):
            return ConversionCheck(name, "failed", "positions fall outside the image"
                                   + (", but fit with x and y swapped" if fits(size[::-1]) else ""))
        if not fits(size[::-1]):
            seen.append("positions fit the image only this way round")
    if seen:
        return ConversionCheck(name, "passed", "; ".join(seen))
    return ConversionCheck(name, "not checked", f"no outline or image shows which way round {p.x} and {p.y} of {p.file} are")


def donor_codes(donors: Mapping[str, str]) -> dict[str, str]:
    """A code for each donor of ``{sample: donor}``. D01 sorts before D10, and the results number donors in sorted order."""
    width = len(str(len(donors)))
    as_counted = lambda who: [int(t) if t.isdecimal() else t for t in re.split(r"(\d+)", who)]      # noqa: E731 - D2 before D10
    return {who: f"D{i:0{width}}" for i, who in enumerate(sorted(set(donors.values()), key=as_counted), 1)}


def _sharing(donors: Mapping[str, str]) -> set[frozenset[str]]:
    """Which samples share a donor, whatever the donors are called."""
    groups: dict[str, set[str]] = {}
    for sample, who in donors.items():
        groups.setdefault(who, set()).add(sample)
    return set(map(frozenset, groups.values()))


def _donors(src: _Source, m: FormatMapping, d: _Loaded, stated: Mapping[str, str] | None,
            code: Mapping[str, str]) -> ConversionCheck:
    """``code`` holds what stands in for each sample's name when an agent is the reader."""
    name = "samples and donors"

    def result(ok, text):
        return ConversionCheck(name, "passed" if ok else "failed", text)

    def listed(samples):
        return ", ".join(sorted(code.get(x, x) for x in samples))

    used = {m.samples.column, m.samples.donor_column} if m.samples else set()
    found = set(d.samples) if m.samples else set()
    for f in m.files():
        for col in src.header(f):
            if col in used or col.startswith("var/") or not _SAMPLE_LIKE.search(col) or is_control_probe(col) \
                    or (m.layout == "wide" and f == m.counts.file and col not in m.genes.not_genes):
                continue
            # Beside a mapped sample and donor, a donor's age is no news. More values than there are samples is.
            known = len(found) if m.samples and (m.samples.donor_column or not _DONOR_LIKE.search(col)) else 1
            if known < src.columns(f, [col])[col].nunique() <= look.MAX_PEOPLE:
                return result(False, f"{f} has a column {col!r} with several values that the mapping does not mention")
    if d.samples is None:
        return result(stated is None or len(stated) == 1, "the files name no samples; read as one sample"
                      + ("" if stated is None or len(stated) == 1 else f", but {len(stated)} were stated"))
    where = f"{m.samples.file}: {m.samples.column}"
    if stated is not None and d.donor_of and _sharing(stated) != _sharing(d.donor_of):
        return result(False, "the donors stated put the samples together in another way than the files do "
                      f"({m.samples.file}: {m.samples.donor_column})")
    donors = dict(stated) if stated is not None else d.donor_of
    if not donors:
        return result(True, "one sample") if len(found) == 1 else ConversionCheck(
            name, "not checked", f"{len(found)} samples in {where}, and nothing says which share a donor; a person has to say")
    without = found - {k for k, v in donors.items() if str(v or "").strip()}
    if without or set(donors) - found:
        return result(False, f"a donor is needed for each of the samples in {where}, and for no other"
                      + (f"; none given for {listed(without)}" if without else "")
                      + (f"; not in the files: {listed(set(donors) - found)}" if set(donors) - found else ""))
    shared = _sharing(donors)
    same = ["+".join(sorted(code.get(s, s) for s in g)) for g in shared if len(g) > 1]
    return result(True, f"{len(found)} sample(s) from {len(shared)} donor(s)"
                  + (f"; from one donor: {', '.join(sorted(same))}" if same else ""))


def _checks(src: _Source, m: FormatMapping, d: _Loaded, stated: Mapping[str, str] | None,
            code: Mapping[str, str]) -> list[ConversionCheck]:
    out: list[ConversionCheck] = []
    counts, p = ": ".join(filter(None, (m.counts.file, m.counts.column))), m.positions

    def add(name, ok, text):
        out.append(ConversionCheck(name, "passed" if ok else "failed", text))

    add("each cell once", not d.repeated, f"cell ids repeat in {', '.join(sorted(set(d.repeated)))}" if d.repeated
        else f"{len(d.ids):,} cells, no id twice")
    reason = m.omitted.get(UNMATCHED)
    add("cell ids match", not d.unmatched or bool(reason), "; ".join(d.unmatched)
        + (f"; left out because: {reason}" if d.unmatched and reason else "") or "the same cells in every file")

    genes = d.names[~d.control]
    twice = pd.Index(d.names)[pd.Index(d.names).duplicated()].unique()
    add("each gene once", len(genes) > 0 and not len(twice),
        f"{len(twice)} gene name(s) repeat in {m.genes.file}: {', '.join(map(str, twice[:5]))}" if len(twice)
        else f"{len(genes):,} genes")
    hidden = [g for g in genes if is_control_probe(g)]
    add("no control among the genes", not hidden,
        f"{len(hidden)} in {m.genes.file} look like controls: {', '.join(hidden[:5])}" if hidden
        else f"{int(d.control.sum())} controls set apart")

    data = d.x.data
    finite = bool(np.isfinite(data).all() and (data >= 0).all())
    whole = finite and bool((data % 1 == 0).all())
    add("the values are what the mapping says", whole or (finite and m.values == "normalised"),
        "whole numbers, none negative" if whole else f"missing, infinite or negative values in {counts}" if not finite
        else f"not whole numbers in {counts}" + ("; stated as normalised" if m.values == "normalised"
                                    else ", so these are not counts; look for another column or layer"))
    cells, features, total = d.source
    got = float(d.x.sum()) + d.left_out[1]
    add("nothing lost", (cells, features) == (len(d.ids) + d.left_out[0], len(d.names))
        and bool(np.isclose(got, total, rtol=1e-6 if m.values == "normalised" else 1e-12, atol=0)),
        f"{cells:,} cells, {features:,} rows and a total of {total:,.0f} in the files; {len(d.ids):,} cells, "
        f"{len(genes):,} genes and {int(d.control.sum())} controls kept"
        + (f"; {d.left_out[0]:,} cells and {d.left_out[1]:,.0f} counts left out" if any(d.left_out) else ""))

    if d.clusters is not None:
        has = int(pd.notna(d.clusters).sum())
        add("clusters belong to the cells", has > 0 and (not d.strays or bool(reason)),
            "; ".join(filter(None, (d.strays, f"{has:,} of {len(d.ids):,} cells have a cluster"))))

    if not np.isfinite(d.xy).all():
        add("positions", False, f"{int((~np.isfinite(d.xy)).any(axis=1).sum())} cells have no {p.x} or {p.y} in {p.file}")
    elif m.units == "pixel" and m.um_per_pixel is None:
        out.append(ConversionCheck("positions fit the units", "not checked", f"no file says how large a pixel is, so {p.x} "
                                   f"and {p.y} of {p.file} cannot be turned into micrometres; a person has to say"))
        out.append(_swap(src, m, d))
    else:
        near = _spacing(d.xy, d.samples)
        groups = [d.xy] if d.samples is None else [d.xy[d.samples == s] for s in pd.unique(d.samples)]
        extent = max(float(np.ptp(g, axis=0).max()) for g in groups)
        ok = SPACING_UM[0] <= near <= SPACING_UM[1] and extent <= MAX_EXTENT_UM
        add("positions fit the units", ok, f"cells are typically {near:.1f} um from the next, over {extent / 1000:.1f} mm"
            + ("" if ok else f"; {SPACING_UM[0]:g} to {SPACING_UM[1]:g} um is plausible. Are {p.x} and {p.y} of {p.file} really in "
               f"{'pixels of ' + format(m.um_per_pixel, 'g') + ' um' if m.units == 'pixel' else 'micrometres'}?"))
        out.append(_swap(src, m, d))
    out.append(_donors(src, m, d, stated, code))
    return out


def examine(folder: Path | str, m: FormatMapping, stated: Mapping[str, str] | None = None, *,
            clusters: pd.Series | None = None, code: Mapping[str, str] | None = None,
            ) -> tuple[tuple[ConversionCheck, ...], _Loaded | None]:
    """Convert in memory: every check, and what was read when it could be read. For a person: real
    names are shown. ``stated`` is sample -> donor, as a person gave it."""
    src, missing = _Source(folder), []
    for f in m.files():
        try:
            src.path(f)
        except CannotInspect as exc:
            missing.append(str(exc))
    if missing:
        return (ConversionCheck("files", "failed", "; ".join(missing)),), None
    try:
        d = _load(src, m, clusters)
        return tuple(_checks(src, m, d, stated, code or {})), d
    except (ConversionRefused, CannotInspect) as exc:
        return (ConversionCheck("reading", "failed", str(exc)),), None
    except Exception as exc:  # noqa: BLE001 - a malformed file, reported as a check. Its own words may quote a cell.
        return (ConversionCheck("reading", "failed", f"the files could not be read with this mapping ({type(exc).__name__}): "
                                f"{', '.join(m.files())}"),), None


def try_conversion(folder: Path | str, mapping: FormatMapping, *,
                   donors: Mapping[str, str] | None = None) -> tuple[ConversionCheck, ...]:
    """Convert in memory and report every check, for an agent: files go by the names it was shown,
    and no name of a sample or a person comes back. Writes nothing."""
    names = look.stand_ins(folder)
    real = mapping.reworded({shown: n for n, shown in names.files.items()}, str)
    return tuple(ConversionCheck(c.name, c.status, names.hide(c.detail))
                 for c in examine(folder, real, donors, code=names.people)[0])


# ---- converting ---------------------------------------------------------------- #
def _unconfirmed(c: Confirmed, m: FormatMapping, d: _Loaded, checks: tuple[ConversionCheck, ...]) -> list[str]:
    p, out = m.positions, []
    at = f"{p.file}: {p.x}, {p.y}"
    controls = c.controls if c.controls is None or isinstance(c.controls, int) else len(set(c.controls))
    asked: list[tuple[str, Any, Any, str]] = [
        ("the number of measured genes", c.genes, int((~d.control).sum()), m.genes.file),
        ("the number of controls", controls, int(d.control.sum()), (m.controls or m.genes).file),
        ("the units", c.units, m.units, at)]
    if m.units == "pixel":
        asked.append(("the size of a pixel in micrometres", c.um_per_pixel, m.um_per_pixel, at))
    if asks_xy(m, checks):
        asked.append(("which column is x and which is y", c.xy and tuple(c.xy), (p.x, p.y), at))
    for what, said, found, where in asked:
        if said is None:
            out.append(f"{what} is not confirmed ({where}; "
                       + (f"the files give {found})" if found is not None else "no file gives it)"))
        elif said != found:
            out.append(f"{what} was confirmed as {said}, but the files give {found} ({where})")
    where = f" ({m.samples.file}: {m.samples.column})" if m.samples else ""
    if not c.donors:
        out.append(f"which sample belongs to which donor is not confirmed{where}")
    elif not all(str(k).strip() and str(v or "").strip() for k, v in c.donors.items()):
        out.append(f"a sample or donor has no name{where}")
    return out


def _state(folder: Path, used: tuple[str, ...]) -> dict[str, Any]:
    """Fingerprints of the files read, and size and time of every other file."""
    return {n: _fingerprint(p) if n in used else look._state(p) for n, p in look._files(folder).items()}


def _fingerprint(p: Path) -> str:
    """Of a file, or of every file in a table that is kept as a folder."""
    if not p.is_dir():
        return digest(p)
    parts = [(q.relative_to(p).as_posix(), digest(q)) for q in sorted(p.rglob("*")) if q.is_file()]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def convert(folder: Path | str, mapping: FormatMapping, out: Path | str, *, confirmed: Confirmed,
            confirmed_by: str, at: str, clusters: pd.Series | None = None,
            record: Mapping[str, Any] | None = None) -> Converted:
    """Write the study's inputs into ``out``. All or nothing; ``out`` must not hold anything yet.

    ``clusters`` gives a cluster for each cell id when the folder holds none. ``record`` is kept
    in ``conversion.json`` beside the mapping: where the mapping came from, for one."""
    folder, out = Path(folder).resolve(), Path(out).resolve()
    if not str(confirmed_by or "").strip():
        raise ConversionRefused("a person has to confirm the mapping; no name was given")
    try:
        datetime.fromisoformat(at)
    except (TypeError, ValueError):
        raise ConversionRefused(f"the confirmation date {at!r} is not a date") from None
    if out == folder or folder in out.parents or out in folder.parents:
        raise ConversionRefused("the converted study must be outside the original data folder")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ConversionRefused(f"{out} already holds something; nothing is overwritten")
    if not folder.is_dir():
        raise ConversionRefused(f"{folder} is not a folder")

    before = _state(folder, mapping.files())
    checks, d = examine(folder, mapping, confirmed.donors, clusters=clusters)
    if failed := [f"{c.name}: {c.detail}" for c in checks if c.status == "failed"]:
        raise ConversionRefused("the mapping does not pass:\n  - " + "\n  - ".join(failed))
    if gaps := _unconfirmed(confirmed, mapping, d, checks):
        raise ConversionRefused("not confirmed by a person:\n  - " + "\n  - ".join(gaps))

    # Who shares a donor is kept, and no donor's name: not the one typed, and not the one in the files.
    code = donor_codes(confirmed.donors)
    donors = {sample: code[who] for sample, who in confirmed.donors.items()}
    named = {who: donors[sample] for sample, who in (d.donor_of or confirmed.donors).items()}
    mapping = mapping.reworded({}, look.StandIns({}, named, {}).hide)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".converting-", dir=out.parent))
    try:
        notes = _write(_Source(folder), mapping, d, donors, tmp)
        if _state(folder, mapping.files()) != before:
            raise ConversionRefused("an original file changed during the conversion; nothing was kept")
        (tmp / "inputs" / "conversion.json").write_text(json.dumps({
            **(record or {}), "mapping": mapping.model_dump(), "checks": [asdict(c) for c in checks], "notes": notes,
            "confirmed": {**asdict(confirmed), "donors": donors},
            "confirmed_by": confirmed_by.strip(), "at": at,
            "files": {n: before[n] for n in mapping.files()},
            "controls": sorted(map(str, d.names[d.control])),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.chmod(0o755)
        if out.exists():
            out.rmdir()
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return Converted(out, checks, tuple(notes))


def _panel(src: _Source, m: FormatMapping, genes: np.ndarray) -> pd.DataFrame:
    panel = pd.DataFrame({"gene": genes.astype(str), "ensembl_id": "", "annotation": ""})
    for info in m.gene_info:
        cols = [c for c in (info.ensembl_id, info.annotation) if c]
        t = src.columns(info.file, [info.gene, *cols], text=(info.gene, *cols)).drop_duplicates(info.gene)
        t = t.set_index(t[info.gene].astype(str))
        for mine, theirs in (("ensembl_id", info.ensembl_id), ("annotation", info.annotation)):
            if theirs:
                found = panel["gene"].map(t[theirs]).fillna("").astype(str)
                panel[mine] = panel[mine].where(panel[mine] != "", found)
    return panel


def _write_matrix(path: Path, ids: np.ndarray, genes: np.ndarray, x: Any, dtype: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    step, writer = max(1_000, 20_000_000 // max(len(genes), 1)), None
    try:
        for i in range(0, len(ids), step):
            block = pd.DataFrame(x[i:i + step].toarray().astype(dtype), columns=genes.astype(str))
            block.insert(0, "cell_id", ids[i:i + step].astype(str))
            table = pa.Table.from_pandas(block, preserve_index=False)
            writer = writer or pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
    finally:
        if writer:
            writer.close()


def write_cells(cells: pd.DataFrame, viz: Path) -> list[str]:
    """Both cell tables. Every reader of viz/ takes each cell in it to have a cluster, so a cell without one is
    not drawn, unless no cell has one. Returns what to tell a person."""
    has = cells["cluster"].notna()
    drawn = cells[has] if has.any() else cells
    drawn.to_csv(viz / "cells.csv", index=False)
    drawn.to_parquet(viz / "cells.parquet", index=False)
    return [] if len(drawn) == len(cells) else [
        f"{len(cells) - len(drawn):,} of {len(cells):,} cells have no cluster. They are kept in counts.parquet and "
        "spatial.zarr, and are not drawn."]


def _write(src: _Source, m: FormatMapping, d: _Loaded, donors: dict[str, str], out: Path) -> list[str]:
    from scipy import sparse

    inputs, viz = out / "inputs", out / "viz"
    inputs.mkdir()
    viz.mkdir()
    keep = np.flatnonzero(~d.control)
    genes, x = d.names[keep], d.x[:, keep]
    panel = _panel(src, m, genes)
    panel.to_parquet(inputs / "panel.parquet", index=False)
    samples = d.samples if d.samples is not None else np.full(len(d.ids), next(iter(donors)), dtype=object)
    cells = pd.DataFrame({"cell_id": d.ids, "cluster": d.clusters, "x": d.xy[:, 0], "y": d.xy[:, 1], "sample": samples})
    notes = write_cells(cells, viz)
    pd.DataFrame(sorted(donors.items()), columns=["sample", "donor"]).to_csv(inputs / "samples.csv", index=False)

    main = viz / "expr.parquet"
    if m.values == "counts":
        main = inputs / "counts.parquet"
        _write_matrix(main, d.ids, genes, x, "int64")
        total = np.asarray(x.sum(axis=1)).ravel().astype(float)
        log = sparse.csr_matrix(sparse.diags(1e4 / np.where(total > 0, total, 1)) @ x)
        log.data = np.log1p(log.data)
        _write_matrix(viz / "expr.parquet", d.ids, genes, log, "float32")
    else:
        _write_matrix(main, d.ids, genes, x, "float64")

    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf, back = pq.ParquetFile(main), 0.0
    for i in range(pf.num_row_groups):           # as it was written: a larger piece of 5,000 genes takes gigabytes
        back += sum(pc.sum(c).as_py() or 0 for c in pf.read_row_group(i).columns[1:])
    if (pf.metadata.num_rows, pf.metadata.num_columns - 1) != x.shape or not np.isclose(back, x.sum(), rtol=1e-9):
        raise ConversionRefused(f"{main.name} does not hold what was read; nothing was kept")
    try:
        import spatialdata  # noqa: F401
    except ImportError:
        return [*notes, "No SpatialData store was written: install it with pip install 'panoscope[spatial]'."]
    return [*notes, *_write_store(m, d, x, panel, cells, donors, out / "spatial.zarr")]


def _write_store(m, d, x, panel, cells, donors, path: Path) -> list[str]:
    import geopandas as gpd
    import shapely
    import spatialdata as sd
    from anndata import AnnData
    from spatialdata.models import ShapesModel, TableModel

    ids = d.ids.astype(str)
    obs = cells[["cell_id", "sample"]].astype(str).set_index(pd.Index(ids))
    obs["donor"], obs["region"] = obs["sample"].map(donors), pd.Categorical(["cells"] * len(ids))
    if d.clusters is not None:
        obs["cluster"] = pd.Series(d.clusters, index=obs.index).astype("string").fillna("").astype(str)
    a = AnnData(X=x, obs=obs, var=panel.set_index("gene", drop=False).rename_axis(None))
    a.uns["values"], a.obsm["spatial"] = m.values, d.xy          # where other tools look for the place of each cell
    if d.control.any():
        a.obsm["controls"] = d.x[:, np.flatnonzero(d.control)]
        a.uns["control_names"] = list(map(str, d.names[d.control]))
    notes = ["Cells are drawn as circles of half the typical spacing; the circle is not the cell's size."]
    shapes = {"cells": ShapesModel.parse(d.xy, geometry=0, radius=_spacing(d.xy, d.samples) / 2, index=pd.Index(ids))}
    if d.outlines is not None:
        o = d.outlines[d.outlines["id"].isin(set(ids))]
        n = o.groupby("id", sort=False)["x"].transform("size")
        if few := o["id"][n < 3].nunique():
            notes.append(f"{few} outline(s) have fewer than 3 corners and were not drawn.")
        o = o[n >= 3]
        code, order = pd.factorize(o["id"])
        rank = np.argsort(code, kind="stable")
        rings = shapely.linearrings(o[["x", "y"]].to_numpy()[rank], indices=code[rank])
        shapes["cell_outlines"] = ShapesModel.parse(
            gpd.GeoDataFrame(geometry=shapely.polygons(rings), index=pd.Index(order.astype(str))))
    table = TableModel.parse(a, region="cells", region_key="region", instance_key="cell_id")
    sd.SpatialData(shapes=shapes, tables={"table": table}).write(path)
    back = sd.read_zarr(path)["table"]
    if back.shape != x.shape or not np.isclose(back.X.sum(), x.sum(), rtol=1e-9):
        raise ConversionRefused("the SpatialData store does not hold what was read; nothing was kept")
    return notes


# ---- saved and standard mappings ------------------------------------------------ #
def signature(folder: Path | str, mapping: FormatMapping | None = None) -> str:
    """Identifies a format: every file's name as an agent sees it, so without a slide's or a
    patient's, and for tables their columns. With a ``mapping`` that has one column per gene, only
    the other columns count, because the next panel holds other genes."""
    src, shown, parts = _Source(folder), look.stand_ins(folder).files, []
    for real in look.file_names(folder):
        try:
            cols = list(src.header(real))
        except Exception:  # noqa: BLE001 - an unreadable file still has a name
            cols = []
        if mapping and mapping.layout == "wide" and real == mapping.counts.file:
            cols = [c for c in cols if c in _not_genes(mapping)]
        parts.append([shown[real], cols])
    return hashlib.sha256(json.dumps(sorted(parts)).encode()).hexdigest()


def _mappings_dir() -> Path:
    return layout.user_data_root() / "mappings"


def save_mapping(name: str, folder: Path | str, mapping: FormatMapping) -> Path:
    """Keep a mapping a person confirmed, for the next study in this format. Files are kept under the
    names an agent sees, no sample or person is named, and doubts about this one study are dropped.
    Nothing saved is ever replaced: a second mapping under one name gets a number."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ConversionRefused(f"{name!r} is not a usable name: letters, digits, - and _ only")
    names = look.stand_ins(folder)
    kept = mapping.model_copy(update={"doubts": ()}).reworded(names.files, names.hide)
    body = json.dumps({"signature": signature(folder, mapping), "mapping": kept.model_dump()}, indent=2) + "\n"
    for i in count(1):
        path = _mappings_dir() / (f"{name}.json" if i == 1 else f"{name}-{i}.json")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
            return path
        if path.read_text(encoding="utf-8") == body:
            return path


def saved_mappings(folder: Path | str) -> list[FormatMapping]:
    """Every mapping saved for exactly this format, the newest first. Still to be checked before use."""
    saved = sorted(_mappings_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if _mappings_dir().is_dir() else []
    out = []
    for p in saved:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            real = {shown: n for n, shown in look.stand_ins(folder).files.items()}
            m = FormatMapping.model_validate(raw["mapping"]).reworded(real, str)
            if raw["signature"] == signature(folder, m):
                out.append(m)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


_XENIUM_CONTROLS = ("Negative Control Probe", "Negative Control Codeword", "Blank Codeword", "Unassigned Codeword",
                    "Deprecated Codeword", "Genomic Control")


#: What a column of cells is usually called, the surest name first. A person sees what was read, and confirms it.
_CALLED = {"sample": ("sample", "sample_id", "library_id"), "donor": ("donor", "donor_id", "patient", "patient_id"),
           "cluster": ("cluster", "clusters", "leiden", "louvain", "seurat_clusters")}


def _anndata_mapping(src: _Source, table: str, said: str) -> FormatMapping | None:
    """One table of AnnData, alone in an .h5ad or in a SpatialData store, with the place of each cell in ``obsm/spatial``,
    where scanpy, squidpy and SpatialData put it. Counts kept beside normalised values are the ones read."""
    a, has = src.h5(table), set(src.header(table))
    if "spatial" not in a.obsm or np.ndim(a.obsm["spatial"]) != 2:
        return None
    key = (a.uns.get("spatialdata_attrs") or {}).get("instance_key")       # the column that names each cell, as the store says
    each = f"obs/{key}" if f"obs/{key}" in has and a.obs[key].is_unique else "obs/_index"
    sample, donor, cluster = (next((f"obs/{n}" for n in names if f"obs/{n}" in has), "") for names in _CALLED.values())
    counts = next((f"layers/{n}" for n in ("counts", "raw_counts") if n in a.layers), "X")
    controls = tuple(g for g in map(str, a.var_names) if is_control_probe(g))
    omitted = {"outlines": f"the outlines in a {said.split()[0]} store are not read" if "store" in said else "an .h5ad holds no outlines"}
    if not controls:
        omitted["controls"] = "the table marks no controls"
    if not sample:
        omitted["samples"] = f"the table has no column called {' or '.join(_CALLED['sample'])}"
    extra = {k: f"var/{k}" for k in ("ensembl_id", "annotation") if f"var/{k}" in has}
    return FormatMapping(
        layout="h5ad", units="micrometre", omitted=omitted,
        cells=Part(file=table, column=each, why=said), genes=Genes(file=table, column="var/_index", why=said),
        counts=Part(file=table, column=counts, why=said),
        positions=XY(file=table, cell_id=each, x="obsm/spatial/0", y="obsm/spatial/1", why=said),
        samples=Samples(file=table, cell_id=each, column=sample, why=said, donor_column=donor) if sample else None,
        clusters=Joined(file=table, cell_id=each, column=cluster, why=said) if cluster else None,
        controls=Controls(file=table, names=controls, why=said) if controls else None,
        gene_info=(GeneInfo(file=table, gene="var/_index", **extra),) if extra else (),
        doubts=(f"{'A SpatialData store' if 'store' in said else 'An .h5ad'} does not say whether its positions are in micrometres.",))


def standard_mapping(folder: Path | str) -> FormatMapping | None:
    """A layout we know without AI: a SpatialData store that holds one table, one .h5ad, or a 10x Xenium output folder.
    ``None`` when it is none of them."""
    src = _Source(folder)
    stored = [n for n, p in look._files(folder).items() if not p.is_symlink() and p.is_dir()]
    if len(stored) == 1:
        return _anndata_mapping(src, *stored, "SpatialData store")
    names = {n for n, p in look._walk(folder) if p.is_file() and not p.is_symlink()}
    if len(h5ads := [n for n in names if n.lower().endswith(".h5ad")]) == 1 and not any(n.startswith("cell_feature_matrix/") for n in names):
        return _anndata_mapping(src, *h5ads, ".h5ad layout")

    def pick(*options, needs=()):
        return next((o for o in options if o in names and set(needs) <= set(src.header(o))), None)

    m = "cell_feature_matrix/"
    features, barcodes, matrix = (pick(m + f, m + f.removesuffix(".gz"))
                                  for f in ("features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"))
    cells = pick("cells.parquet", "cells.csv.gz", "cells.csv", needs=("cell_id", "x_centroid", "y_centroid"))
    if not (features and barcodes and matrix and cells):
        return None
    if "feature_type" not in src.header(features):
        return None
    rows = src.columns(features, ["feature_name", "feature_type"])
    types = set(rows["feature_type"])
    controls = tuple(t for t in _XENIUM_CONTROLS if t in types)
    if "Gene Expression" not in types or types - {"Gene Expression"} - set(controls):
        return None                       # a kind of row we do not know: not ours to guess
    # Some releases type antisense probes as genes; the platform declares them controls by name.
    odd = tuple(n for n, t in zip(rows["feature_name"], rows["feature_type"])
                if t == "Gene Expression" and is_control_probe(n))
    edges = pick("cell_boundaries.parquet", "cell_boundaries.csv.gz", needs=("cell_id", "vertex_x", "vertex_y"))
    info = [GeneInfo(file=n, gene="Name", ensembl_id="Ensembl ID", annotation="Annotation")
            for n in sorted(names) if n.endswith("panel.tsv") and {"Name", "Ensembl ID", "Annotation"} <= set(src.header(n))]
    omitted = {"samples": "a Xenium output folder holds one section"}
    if not edges:
        omitted["outlines"] = "the folder has no cell_boundaries file"
    if not (controls or odd):
        omitted["controls"] = "the feature list has no control rows"
    said = "10x Xenium output layout"
    return FormatMapping(
        layout="mtx", units="micrometre", omitted=omitted,
        cells=Part(file=barcodes, column="barcode", why=said),
        genes=Genes(file=features, column="feature_name", why=said),
        counts=Part(file=matrix, why=said),
        positions=XY(file=cells, cell_id="cell_id", x="x_centroid", y="y_centroid", why=said + ", in micrometres"),
        outlines=XY(file=edges, cell_id="cell_id", x="vertex_x", y="vertex_y", why=said) if edges else None,
        controls=Controls(file=features, column="feature_type", values=controls, names=odd, why=said)
        if controls or odd else None,
        doubts=(f"{len(odd)} rows typed as genes have control names and are read as controls: "
                f"{', '.join(odd[:10])}",) if odd else (),
        gene_info=(*info, GeneInfo(file=features, gene="feature_name", ensembl_id="feature_id")))
