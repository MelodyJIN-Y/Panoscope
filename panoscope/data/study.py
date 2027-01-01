"""The ``Study`` object: what replaces the module-level dataset singleton.

Frozen and hashable, so it is the cache key: readers cached per study cannot serve
one study's data for another. Construction never touches the filesystem and never
raises; everything derived is computed on first access and cached per study.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from itertools import count
from pathlib import Path
from typing import Any, Optional

from panoscope.data import layout


#: The label of a unit the biologist has not called yet. A state, never a cell type.
NOT_YET_CALLED = "not yet called"


class StudyNotFound(FileNotFoundError):
    """Raised by callers that require a study to exist. Never raised on construction."""


@dataclass(frozen=True, slots=True)
class Study:
    """One study on disk. Hashable by (id, data_root), so it is a safe cache key."""

    id: str
    data_root: Path

    # ---- construction ----------------------------------------------------- #
    @classmethod
    def open(cls, study_id: Optional[str] = None, data_root: Optional[Path] = None) -> "Study":
        """Resolve a study. Env is read at CALL time, never at import time."""
        sid = study_id or layout.default_study_id()
        if not sid:
            available = layout.available_studies(data_root)
            if len(available) == 1:
                sid = available[0]
            else:
                raise StudyNotFound(
                    "No study specified and none could be inferred. "
                    f"Set {layout.ENV_STUDY}, or pass study_id. "
                    f"Available: {', '.join(available) if available else '(none found)'}"
                )
        return cls(id=sid, data_root=layout.resolve_data_root(data_root))

    # ---- paths ------------------------------------------------------------ #
    @property
    def dir(self) -> Path:
        return layout.study_dir(self.id, self.data_root)

    @property
    def inputs(self) -> Path:
        return layout.inputs_dir(self.id, self.data_root)

    @property
    def interp(self) -> Path:
        return layout.interp_dir(self.id, self.data_root)

    @property
    def viz(self) -> Path:
        return layout.viz_dir(self.id, self.data_root)

    @property
    def spatial(self) -> Path:
        """The SpatialData store. May not exist -- a study can be tidy-only."""
        return layout.spatial_zarr(self.id, self.data_root)

    @property
    def exists(self) -> bool:
        return layout.manifest_json(self.id, self.data_root).is_file()

    @property
    def stamp(self) -> tuple[int, ...]:
        """When this study was last built, and when it was given each result from outside. What Finder leaves in the folder is none."""
        given = sorted((self.inputs / "packages").glob("[!.]*/signoff.json"))
        return tuple(p.stat().st_mtime_ns for p in (layout.manifest_json(self.id, self.data_root), *given) if p.exists())

    def require(self) -> "Study":
        """Assert the study is on disk, with a message naming what is missing."""
        if not self.exists:
            raise StudyNotFound(
                f"Study {self.id!r} has no manifest at {layout.manifest_json(self.id, self.data_root)}. "
                f"Available: {', '.join(layout.available_studies(self.data_root)) or '(none)'}"
            )
        return self

    # ---- derived, cached per study ---------------------------------------- #
    @property
    def manifest(self) -> dict[str, Any]:
        return _manifest(self)

    @property
    def units(self) -> tuple[str, ...]:
        """Unit ids in natural order. Derived, never a constant."""
        return _units(self)

    @property
    def unit_labels(self) -> dict[str, dict[str, str]]:
        """unit id -> metadata. Resolution order is the one validate.py documents:
        the annotation written by the pipeline first, the legacy cluster key second,
        empty third. This is what kills the three-way cluster_key fallback."""
        return _unit_labels(self)

    @property
    def cluster_names(self) -> dict[str, str]:
        """What the files call each cluster -> its ID here, for a study that was loaded from a folder."""
        v = self.manifest.get("cluster_names")
        return dict(v) if isinstance(v, dict) else {}

    @property
    def worded(self) -> dict[str, str]:
        """ID -> what the files call it, for each cluster that they call by more than a number. A file that says c1 of such a
        cluster means the ID given here, or a c1 of its own: nobody can tell which."""
        return {i: n for n, i in self.cluster_names.items() if not numbered(n)}

    def cluster(self, name: str) -> str:
        """The ID of the cluster that a file calls ``name``, or the name as it is when this study has no such cluster.
        A result about "1" is about c1, unless c1 is what the files call Tumor."""
        names, c = self.cluster_names, numbered(name)
        if name in names or not c or c not in {*self.units, *names.values()}:
            return names.get(name, name)
        own = next((n for n, i in names.items() if i == c), c)
        return c if numbered(own) == c else name

    @property
    def tissue(self) -> Optional[str]:
        return self.manifest.get("tissue") or None

    @property
    def platform(self) -> Optional[str]:
        return self.manifest.get("platform") or None

    @property
    def n_cells(self) -> Optional[int]:
        v = self.manifest.get("n_cells")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def views_available(self) -> dict[str, bool]:
        v = self.manifest.get("views_available")
        return dict(v) if isinstance(v, dict) else {}

    @property
    def left_out(self) -> frozenset[str]:
        """Genes that the instrument read and this analysis does not cover, in upper case. To say that they were never
        measured, or are not on the panel, would be false."""
        p = self.inputs / "left_out.csv"
        if not p.is_file():
            return frozenset()
        with p.open(newline="", encoding="utf-8") as f:
            return frozenset(r["gene"].strip().upper() for r in csv.DictReader(f))

    def label_for(self, unit: str) -> str:
        return str(self.unit_labels.get(unit, {}).get("cell_type", NOT_YET_CALLED))


# --------------------------------------------------------------------------- #
# Cached derivations. Keyed on the Study and its build, so caching is per study and per build by construction.
# --------------------------------------------------------------------------- #
#: The newest build of each study that any page of this process has found.
_SEEN: dict[Study, tuple[int, ...]] = {}
#: The study of the page that is being drawn here, and the build it goes by from its first line to its last. Another window can
#: find a newer one in between.
_PAGE: ContextVar[tuple[Study, tuple[int, ...]] | None] = ContextVar("panoscope_page", default=None)


def seen(study: Study) -> tuple[int, ...] | None:
    """The build of this study to go by: the one that this page found when it began (:func:`changed`). Where no page is drawn, the
    newest one that a page has found."""
    page = _PAGE.get()
    return page[1] if page and page[0] == study else _SEEN.get(study)


def per_build(maxsize: int) -> Callable[[Callable[[Study], Any]], Callable[[Study], Any]]:
    """Keep what was read of a study, filed under the build to go by (:func:`seen`). What was still being read when a build ended
    then never answers for the new one."""
    def keep(read: Callable[[Study], Any]) -> Callable[[Study], Any]:
        cached = lru_cache(maxsize)(lambda study, _build: read(study))
        out = wraps(read)(lambda study: cached(study, seen(study)))
        out.cache_clear = cached.cache_clear
        return out
    return keep


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


@per_build(32)
def _manifest(study: Study) -> dict[str, Any]:
    raw = _read_json(layout.manifest_json(study.id, study.data_root))
    return raw if isinstance(raw, dict) else {}


@per_build(32)
def _unit_labels(study: Study) -> dict[str, dict[str, str]]:
    ann = _read_json(study.interp / "annotation.json")
    if isinstance(ann, dict):
        clusters = ann.get("clusters", ann)
        if isinstance(clusters, dict) and clusters:
            return {str(k): dict(v) for k, v in clusters.items() if isinstance(v, dict)}

    key = _read_json(study.inputs / "cluster_key.json")
    if isinstance(key, dict) and key:
        return {str(k): dict(v) for k, v in key.items() if isinstance(v, dict)}

    return {}


def numbered(name: str) -> str:
    """The ID of a cluster that is called by nothing but a number: 3, C3, "Cluster 3", or 3.0 as pandas writes it. "" for any other name."""
    m = re.fullmatch(r"(?:c|cl|cluster|leiden|louvain|seurat)?[\s_.:#-]*0*(\d+)(?:\.0)?", name, re.I)
    return f"c{m[1]}" if m else ""


def cluster_ids(names: Iterable[str], held: Mapping[str, str]) -> dict[str, str]:
    """Each name that a file gives a cluster -> its ID here, always c and a number, as every sentence, link and check expects:
    "120 8 cells" can be read by nobody. 1 in one file and c1 in another are one cluster. A name that is more than a number gets
    the next free ID. ``held``: the names so far."""
    new, words = sorted(set(names) - held.keys() - set(held.values())), {i for n, i in held.items() if not numbered(n)}
    out = dict(held) | {n: c for n in new if (c := numbered(n)) and c not in words}
    free = (c for i in count(1) if (c := f"c{i}") not in out.values())
    return out | {n: c for n, c in zip([n for n in new if n not in out], free)}


def natural_key(unit: str) -> tuple[int, str]:
    digits = "".join(ch for ch in unit if ch.isdigit())
    return (int(digits) if digits else 1 << 30, unit)


@per_build(32)
def _units(study: Study) -> tuple[str, ...]:
    """Prefer the manifest's declared list; fall back to the annotation's keys.

    Deliberately does NOT assert a count. A fixed unit count is exactly the kind of
    demo-shaped assumption that blocks a second study.
    """
    declared = study.manifest.get("clusters")
    if isinstance(declared, (list, tuple)) and declared:
        return tuple(str(c) for c in declared)
    labels = _unit_labels(study)
    return tuple(sorted(labels, key=natural_key))


def clear_cache() -> None:
    """Forget everything this process has read, whichever module kept it. It is read again when it is next needed."""
    for name, module in list(sys.modules.items()):
        if name.startswith("panoscope."):
            for x in list(vars(module).values()):
                if callable(clear := getattr(x, "cache_clear", None)):
                    clear()


def changed(study: Study) -> bool:
    """For a page that begins: until its last line it goes by the build that stands now. Was the study built or given a result since
    this process last asked, in a terminal or in another window? What was read before that is then forgotten."""
    now = study.stamp
    if new := _SEEN.get(study) not in (None, now):
        clear_cache()
    _SEEN[study] = now
    _PAGE.set((study, now))
    return new
