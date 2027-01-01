"""What a data folder holds, described without showing a single cell or naming anyone.

This is what an agent sees. It gets columns, types, rounded ranges, the SHAPE of an id
("xxxxxxxx-#") and the values of small categories in columns that describe a cell or a gene.
Any other text column is shown by shape only, because its values may be names. Sample, patient
and donor names are replaced by S1, S2, ... wherever they appear (:class:`StandIns`). A word in
a file name that does not say what the file holds is replaced too: a slide or a patient is often
named there.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd

from panoscope.platforms.base import as_text
from panoscope.platforms.xenium import is_control_probe

HEAD = 200_000            # rows described; the row count is exact
MAX_VALUES = 30           # a category with more values than this is shown by shape only
MIN_REPEATS = 5           # a value held by fewer rows is counted, not shown
MAX_COLUMNS = 80
MAX_PEOPLE = 2_000        # a sample-like column with more values than this holds a measurement, not names
_KINDS = {".csv": "table", ".tsv": "table", ".txt": "table", ".parquet": "table", ".h5ad": "h5ad",
          ".tif": "image", ".tiff": "image", ".mtx": "matrix"}
_HEADERLESS = {"features": ("feature_id", "feature_name", "feature_type"),
               "genes": ("feature_id", "feature_name"), "barcodes": ("barcode",)}
_PERSON = re.compile(r"sample|patient|donor|subject|individual|participant|person|case|mouse|animal|"
                     r"specimen|slide|slice|section|batch|library|replicate|birth|biopsy|embryo|orig\.?ident|"
                     r"(^|_)(run|rep|mrn|dob|core|block)($|_)|^(id|name)$|"
                     # Who did something, by how the name ends: annotated_by and annotator_2, not cell_annotation.
                     r"((^|[\W_]|ed)by|annotator|labell?er|reviewer|curator|operator|pathologist|technician|initials)s?"
                     r"([\W_]*(id|name|\d+))?$", re.I)
_GENE = re.compile(r"gene|ensembl|probe|feature|codeword", re.I)
#: Columns whose values describe a cell or a gene, so a model may read them. All others: shape only.
_PUBLIC = re.compile(r"gene|probe|feature|target|type|class|kind|categor|cluster|leiden|louvain|annot|label|comp", re.I)
#: Any sign of a person in the name of such a column, and its values are not shown either.
_WHO = re.compile(r"(by(?![a-z])|annotator|label+er|rater|scorer|checker|author|analyst|user|owner|expert|scientist|contact|initial)"
                  r"(?!.*(type|label|class|cluster|annotation)s?\W*$)", re.I)          # annotator_celltype is what a cell is called
_CELL_ID = re.compile(r"(^|_)cells?(_?id)?$|barcode|transcript_id|molecule|(^|_)index$", re.I)
#: Words that say what a file holds. Any other word in a file name may be a slide's or a person's name.
#: A sample that is called by one of these ("control") is still coded in its own column, but the word is
#: left alone elsewhere: it names nobody, and vendors use it for columns such as negative_control_count.
#: The same goes for a tool that annotated the cells, because its result is often a column of that name.
_FILE_WORDS = frozenset("""
    analysis annotation annotations barcode barcodes blank boundaries boundary by cell cells celltype centroid
    centroids cluster clusters clustering codeword components control controls coordinate coordinates cosmx count
    counts csv dapi data detected diffexp donor donors experiment expr expression exprmat feature features file files
    focus fov fovs gene genes graphclust gz h5 h5ad html image images info json kmeans label labels location locations
    manifest mask masks matrix merfish merscope meta metadata metrics micron mip molecules morphology mosaic mtx
    negative normalised normalized nuclei nucleus obs ome outline outlines panel parquet partitioned patient patients
    pca pdf pixel png polygon polygons position positions probe probes processed projection raw rds readme sample
    samples segmentation spatial summary table tables tif tiff to transcript transcripts transform tsne tsv tx txt
    type types umap var visium xenium xlsx yaml yml zarr zip
    automatic celltypist leiden louvain manual model seurat singler""".split())
_WORD = rf"(?!(?i:{'|'.join(sorted(_FILE_WORDS))})(?![^\W_]))[^\W_]+"
_NAME_LIKE = re.compile(rf"(?<![^\W_]){_WORD}(?:(?:[^\w/]|_)+{_WORD})*")       # neighbours count as one name


class CannotInspect(ValueError):
    """The file is outside the folder, a link, missing, or of a kind this cannot read safely."""


def is_table(p: Path) -> bool:
    """True for a table that is kept as a folder, as SpatialData keeps its own: an AnnData group of a zarr store. It counts as
    one file, and is read like an ``.h5ad``."""
    for name, where in ((".zattrs", lambda d: d), ("zarr.json", lambda d: d["attributes"])):
        try:
            return where(json.loads((p / name).read_text(encoding="utf-8")))["encoding-type"] == "anndata"
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return False


def resolve(folder: Path | str, name: str) -> Path:
    """``name`` inside ``folder``. Refuses absolute paths, ``..`` and links anywhere on the way. A table kept as a folder is
    refused when it holds a link, or names the one codec that runs code of the file's own as it is read."""
    root, rel = Path(folder).resolve(), Path(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise CannotInspect(f"{name!r} is not a file inside the study folder")
    p = root
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise CannotInspect(f"{name!r} is a link; only real files are read")
    if not (p.is_file() or is_table(p)):
        raise CannotInspect(f"there is no file {name!r} in the study folder")
    for q in p.rglob("*") if p.is_dir() else ():
        if q.is_symlink():
            raise CannotInspect(f"{name!r} holds a link; only real files are read")
        if q.name in (".zarray", ".zmetadata", "zarr.json") and b"pickle" in q.read_bytes():
            raise CannotInspect(f"{name!r} would run code of its own when it is opened, so it is not read")
    return p


def _walk(folder: Path | str) -> list[tuple[str, Path]]:
    """Every file and folder in name order, without the hidden ones. Of a zarr store only its tables: the rest is images,
    outlines and transcripts, in thousands of small files."""
    root = Path(folder).resolve()
    if not root.is_dir():
        raise CannotInspect(f"{folder} is not a folder")

    def below(d: Path) -> Iterator[Path]:
        store = any((d / n).is_file() for n in (".zgroup", "zarr.json"))
        try:
            inside = sorted(d.iterdir())
        except OSError:                                   # a folder this person may not open
            return
        for p in inside:
            deeper = p.is_dir() and not p.is_symlink()
            table = deeper and is_table(p)
            if p.name.startswith(".") or (store and not (table or deeper and p.name in ("tables", "table"))):
                continue
            yield p
            if deeper and not table:
                yield from below(p)
    return [(p.relative_to(root).as_posix(), p) for p in below(root)]


def _kind(path: Path) -> str:
    return "h5ad" if path.is_dir() else _KINDS.get(Path(path.name.removesuffix(".gz")).suffix.lower(), "other")


def _files(folder: Path | str) -> dict[str, Path]:
    """Every file by its real name. A link counts as one, and so does a table that is kept as a folder."""
    return {n: p for n, p in _walk(folder) if p.is_symlink() or p.is_file() or is_table(p)}


def file_names(folder: Path | str) -> tuple[str, ...]:
    """The real name of every file, links included."""
    return tuple(_files(folder))


def _state(p: Path) -> tuple[int, int]:
    """Size and time of the last change, of a file or of everything in a table that is kept as a folder."""
    found = [q.lstat() for q in (p, *(p.rglob("*") if p.is_dir() and not p.is_symlink() else ()))]
    return sum(s.st_size for s in found), max(s.st_mtime_ns for s in found)


def list_files(folder: Path | str) -> tuple[dict[str, Any], ...]:
    """Name, size and kind of each file, as an agent may see them. A link is named and not followed."""
    shown = stand_ins(folder).files
    return tuple({"name": shown[n], "bytes": 0 if p.is_symlink() else _state(p)[0],
                  "kind": "link (not read)" if p.is_symlink() else _kind(p)} for n, p in _files(folder).items())


# ---- names --------------------------------------------------------------------- #
def _replacer(table: dict[str, str]) -> Callable[[str], str]:
    """Replaces whole words, the longest first: "Ann" is found in "Ann_L" and not in "Annotation"."""
    if not table:
        return lambda text: text
    find = re.compile(r"(?<![^\W_])(?:" + "|".join(map(re.escape, sorted(table, key=len, reverse=True))) + r")(?![^\W_])")
    return lambda text: find.sub(lambda m: table[m.group()], text)


def _words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[^\W\d_]{2,}", text)} - _FILE_WORDS


@dataclass(frozen=True)
class StandIns:
    """What an agent sees in place of each name in one folder."""

    files: dict[str, str]            # real file name -> the name shown; the same when every word is known
    people: dict[str, str]           # each value of a sample-like column -> S1, S2, ...
    unread: dict[str, str]           # a file whose names could not be collected -> why; nothing of it is shown

    @cached_property
    def _hide(self) -> Callable[[str], str]:
        # A bare "1" is a name only in its own column, where it is coded. In a sentence it is a number.
        table = {n: s for n, s in self.people.items()
                 if (any(map(str.isalpha, n)) or (n.isdigit() and len(n) > 4)) and n.lower() not in _FILE_WORDS}
        for real, shown in self.files.items():
            if real != shown:
                table |= {real: shown, Path(real).name: Path(shown).name}
        return _replacer(table)

    def hide(self, x: Any) -> Any:
        """``x`` with every name replaced: a text, or a list or dict that holds some."""
        if isinstance(x, str):
            return self._hide(x)
        if isinstance(x, dict):
            return {self.hide(k): self.hide(v) for k, v in x.items()}
        return [self.hide(v) for v in x] if isinstance(x, (list, tuple)) else x

    def reveal(self, text: str) -> str:
        """An agent's own words with the real names put back, for the person who reads them."""
        return _replacer({s: n for n, s in (self.people | self.files).items() if n != s})(text)

    @cached_property
    def name_words(self) -> frozenset[str]:
        """Every word of a person's or sample's name, so "Lee tumour" is caught when the name is "Lee, Ann"."""
        return frozenset(w for n in self.people for w in _words(n))


def stand_ins(folder: Path | str) -> StandIns:
    """The names in a folder, collected from every table to its last row."""
    root = Path(folder).resolve()
    return _stand_ins(root, tuple((n, *_state(p)) for n, p in _files(root).items()))


@lru_cache(maxsize=4)
def _stand_ins(root: Path, _state: tuple) -> StandIns:
    names, people, unread = file_names(root), set(), {}
    for n in names:
        if not (root / n).is_symlink() and _kind(root / n) in ("table", "h5ad"):
            try:
                people |= _people_in(resolve(root, n))
            except Exception as exc:  # noqa: BLE001 - whatever is wrong with the file, inspect_file then refuses it
                unread[n] = str(exc) if isinstance(exc, CannotInspect) else f"{n} cannot be read ({type(exc).__name__})"
    # A code that is also a real name (a sample called S1) would be read as the wrong one.
    used = people | {w for n in names for w in re.findall(r"[^\W_]+", n)}
    free, runs = (c for i in count(1) if (c := f"name{i}") not in used), {}
    # In an order that does not depend on the names, so the next slide's files are shown the same way.
    ordered = sorted(names, key=lambda n: (_NAME_LIKE.sub("?", n), n))
    files = {n: _NAME_LIKE.sub(lambda m: runs.get(m.group()) or runs.setdefault(m.group(), next(free)), n) for n in ordered}
    codes = (c for i in count(1) if (c := f"S{i}") not in used)
    return StandIns(files, dict(zip(sorted(people), codes)), unread)


def person_columns(columns: Iterable[Any]) -> list[Any]:
    """Columns that may name a sample or a person. In a table of genes, "name" is a gene's."""
    columns = list(columns)
    genes = any(_GENE.search(str(c)) for c in columns)
    return [c for c in columns if _PERSON.search(str(c)) and not _CELL_ID.search(str(c))
            and not (genes and str(c).lower() in ("id", "name"))]


def _people_in(path: Path) -> set[str]:
    if _kind(path) == "h5ad":
        a = open_h5ad(path)
        try:
            df = a.obs[person_columns(a.obs.columns)]
        finally:
            a.file.close()
    else:
        wanted = person_columns(header(path))
        df = read_table(path, columns=tuple(wanted), text=tuple(wanted)) if wanted else pd.DataFrame()
    found = [as_text(df[c]).unique() for c in df.columns]
    return {v for values in found if len(values) <= MAX_PEOPLE for v in values if v}


# ---- reading ------------------------------------------------------------------- #
def read_table(path: Path, *, text: tuple[str, ...] = (), columns: tuple[str, ...] | None = None,
               nrows: int | None = None) -> pd.DataFrame:
    """A csv, tsv or parquet table. ``text`` columns keep their spelling (ids like 007)."""
    try:
        return _read_table(path, text, columns, nrows)
    except (CannotInspect, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - a broken file, named; the reader's own words may quote a row
        raise CannotInspect(f"{path.name} cannot be read as a table ({type(exc).__name__})") from exc


def _read_table(path: Path, text: tuple[str, ...], columns: tuple[str, ...] | None, nrows: int | None) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        cols = list(columns) if columns is not None else None
        if nrows is None:
            df = pf.read(columns=cols).to_pandas()
        else:
            batch = next(pf.iter_batches(batch_size=nrows, columns=cols), None)
            df = batch.to_pandas() if batch is not None else pf.schema_arrow.empty_table().to_pandas()
        for c in df.columns:
            if len(df) and isinstance(df[c].iloc[0], bytes):       # older Xenium ids
                df[c] = df[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        return df
    if _kind(path) != "table":
        raise CannotInspect(f"{path.name} is not a table this can read")
    headerless = _HEADERLESS.get(name.split(".")[0]) if ".tsv" in name else None
    kw: dict[str, Any] = {"nrows": nrows, "dtype": dict.fromkeys(text, str)}
    if headerless:
        width = pd.read_csv(path, sep="\t", header=None, nrows=1).shape[1]
        kw |= {"header": None, "names": list(headerless[:width]), "usecols": range(min(width, len(headerless))),
               "dtype": str, "keep_default_na": False}
    elif columns is not None:
        kw["usecols"] = list(columns)
    sep = "\t" if ".tsv" in name or ".txt" in name else ","
    df = pd.read_csv(path, sep=sep, low_memory=False, **kw)
    return df[list(columns)] if columns is not None else df


def header(path: Path) -> tuple[str, ...]:
    return tuple(map(str, read_table(path, nrows=1).columns))


def _n_rows(path: Path, described: int) -> int:
    if path.name.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows
    if described < HEAD:
        return described
    # ponytail: counts lines, so a quoted line break inside a value counts twice.
    lines = 0
    with (gzip.open if path.name.endswith(".gz") else open)(path, "rb") as fh:
        while block := fh.read(1 << 22):
            lines += block.count(b"\n")
    return lines - (path.name.split(".")[0] not in _HEADERLESS)


# ---- describing ---------------------------------------------------------------- #
def shape_of(value: object) -> str:
    """``"TTAGGC-1"`` -> ``"xxxxxx-#"``. Not 9 for a digit: a row of nines is a cell ID to the agents' guard."""
    return re.sub(r"[^\W\d_]", "x", re.sub(r"\d", "#", str(value)))[:60]


def _shapes(s: pd.Series) -> list[str]:
    return list(s.map(shape_of).value_counts().index[:3])


def _range(values: Any) -> str:
    """Two rounded ends in words, so that no exact position is ever written as a pair of numbers."""
    return " to ".join(f"{float(f'{float(v):.2g}'):.10g}" for v in (values.min(), values.max()))


def describe(df: pd.DataFrame, names: StandIns) -> list[dict[str, Any]]:
    """One summary per column. Names inside it still have to be hidden: see :func:`inspect_file`."""
    person = set(person_columns(df.columns))
    return [_column(str(c), df[c], c in person, names) for c in list(df.columns)[:MAX_COLUMNS]]


def _column(name: str, s: pd.Series, person: bool, names: StandIns) -> dict[str, Any]:
    known, flag = s.dropna(), pd.api.types.is_bool_dtype(s)
    out: dict[str, Any] = {"name": name, "type": str(s.dtype), "missing": int(s.isna().sum()),
                           "distinct": int(known.nunique())}
    if not len(known):
        return out
    if pd.api.types.is_numeric_dtype(s) and not flag and not person:
        return out | {"range": _range(known), "whole_numbers": bool((known % 1 == 0).all())}
    text = as_text(known)
    counts = text.value_counts()
    if person:
        if len(counts) <= MAX_VALUES and set(counts.index) <= names.people.keys():
            return out | {"values": {names.people[k]: int(n) for k, n in counts.sort_index().items()}}
        return out | {"shape": _shapes(text)}
    if len(controls := text[text.map(is_control_probe)]):
        out |= {"looks_like_controls": len(controls), "such_as": sorted(controls.unique())[:3]}
    if not (flag or _PUBLIC.search(name)) or _WHO.search(name) or _CELL_ID.search(name) or out["distinct"] == len(s) \
            or len(counts) > MAX_VALUES or text.str.len().max() > 60:
        return out | {"shape": _shapes(text)}
    shown = {k: int(n) for k, n in counts.items() if n >= MIN_REPEATS and not names.name_words & _words(k)}
    return out | {"values": shown} | ({"values_not_shown": len(counts) - len(shown)} if len(shown) < len(counts) else {})


def open_h5ad(path: Path, backed: bool = True) -> Any:
    try:
        import anndata
    except ImportError:
        raise CannotInspect("reading .h5ad needs anndata: pip install 'panoscope[spatial]'") from None
    try:
        if path.is_dir():              # ponytail: read whole each time it is looked at; read obs and var alone if stores outgrow it
            return anndata.read_zarr(path)
        return anndata.read_h5ad(path, backed="r" if backed else None)
    except Exception as exc:  # noqa: BLE001 - any unreadable file, named; the reader's own text may hold a path
        raise CannotInspect(f"{path.name} cannot be read as .h5ad ({type(exc).__name__})") from exc


def _index_as_column(df: pd.DataFrame) -> pd.DataFrame:
    return df.reset_index(drop=True).assign(_index=list(map(str, df.index)))


def _h5ad(path: Path, names: StandIns) -> dict[str, Any]:
    a = open_h5ad(path)
    try:
        obsm = [{"name": f"obsm/{k}/{i}", "type": str(v.dtype), "range": _range(v[:, i])}
                for k in a.obsm for v in [a.obsm[k]] if getattr(v, "ndim", 0) == 2 and hasattr(v, "dtype")
                for i in range(min(v.shape[1], 3)) if len(v)]
        matrices = []
        for name, m in (("X", a.X), *((f"layers/{k}", a.layers[k]) for k in a.layers if k)):
            if m is None:
                continue
            block = m[:1000]
            data = getattr(block, "data", block) if hasattr(block, "tocsr") else block
            matrices.append({"name": name, "type": str(m.dtype), "whole_numbers": bool((data % 1 == 0).all()),
                             "range_in_first_1000_cells": _range(data) if data.size else "empty"})
        return {"kind": "h5ad", "rows": int(a.n_obs), "genes": int(a.n_vars),
                "columns": [{**c, "name": f"{where}/{c['name']}"} for where, df in (("obs", a.obs), ("var", a.var))
                            for c in describe(_index_as_column(df), names)] + obsm,
                "matrices": matrices}
    finally:
        a.file.close()


def inspect_file(folder: Path | str, name: str) -> dict[str, Any]:
    """How one file is organised, for an agent. ``name`` is as :func:`list_files` gives it. Never a
    row, and never a name of a sample or a person: also not in the reason for a refusal."""
    names = stand_ins(folder)
    real = {shown: n for n, shown in names.files.items()}.get(name, name)
    try:
        path = resolve(folder, real)
        if real in names.unread:
            raise CannotInspect(f"{names.unread[real]}. Names in it could not be found and hidden, so it is not shown")
        return {"name": name, **names.hide(_inspect(path, names))}
    except CannotInspect as exc:
        raise CannotInspect(names.hide(str(exc))) from None


def _inspect(path: Path, names: StandIns) -> dict[str, Any]:
    kind = _kind(path)
    if kind == "h5ad":
        return _h5ad(path, names)
    if kind == "matrix":
        rows, cols, entries = mtx_size(path)
        return {"kind": "matrix", "features": rows, "cells": cols, "entries": entries}
    if kind == "image":
        w, h = image_size(path)
        return {"kind": "image", "width_pixels": w, "height_pixels": h}
    if kind != "table":
        raise CannotInspect(f"{path.name} is not a table, matrix, .h5ad or TIFF, so it is not read")
    df = read_table(path, nrows=HEAD)
    n = _n_rows(path, len(df))
    out = {"kind": "table", "rows": n, "n_columns": df.shape[1], "columns": describe(df, names)}
    if n > len(df):
        out["note"] = f"ranges and values are from the first {len(df):,} rows"
    if df.shape[1] > MAX_COLUMNS:
        rest = [str(c) for c in df.columns[MAX_COLUMNS:]]
        controls = [c for c in rest if is_control_probe(c)]
        out["more_columns"] = {"count": len(rest), "looks_like_controls": len(controls), "such_as": controls[:3]}
    return out


def mtx_size(path: Path) -> tuple[int, int, int]:
    try:
        with (gzip.open if path.name.endswith(".gz") else open)(path, "rt") as fh:
            r, c, n = map(int, next(line for line in fh if not line.startswith("%")).split())
            return r, c, n
    except Exception as exc:  # noqa: BLE001 - cut off, not text, or not three numbers: named
        raise CannotInspect(f"{path.name} has no matrix size line that can be read ({type(exc).__name__})") from exc


def image_size(path: Path) -> tuple[int, int]:
    """Width and height in pixels, from the header only."""
    try:
        import tifffile
    except ImportError:
        raise CannotInspect("reading an image size needs tifffile: pip install 'panoscope[spatial]'") from None
    try:
        with tifffile.TiffFile(path) as t:
            return int(t.pages[0].imagewidth), int(t.pages[0].imagelength)
    except Exception as exc:  # noqa: BLE001 - a broken image, named
        raise CannotInspect(f"{path.name} cannot be read as a TIFF ({type(exc).__name__})") from exc
