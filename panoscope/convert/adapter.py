"""The platform adapter of a study that :mod:`panoscope.convert.load` made.

Converted files have one layout whatever instrument they came from, and it is the layout the Xenium
adapter reads. So one reader serves them all. What differs between platforms is which rows are
controls and what the positions are measured in. A person confirmed both before anything was written:
``panel.parquet`` holds genes only, positions are in micrometres, and ``conversion.json`` names the
controls.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from panoscope.data.study import Study, natural_key
from panoscope.platforms.xenium import XeniumAdapter

#: What a study made from raw data lacks as long as nothing names a cluster, and what adds it.
UNFINISHED = ("{0} was loaded from raw data. It has no clusters yet, and no method result that names one, so there is nothing to "
              "interpret. Add a signed result, a table of clusters, or both: panoscope results import <package> --clusters <table> "
              "--study {0}, or the upload page, under “Or go on with a study loaded before”.")


@lru_cache(maxsize=32)
def _confirmed(record: Path, changed: int) -> frozenset[str]:
    """The controls that ``conversion.json`` names. Asked for every gene, so the file is not opened each time."""
    return frozenset(c.strip().upper() for c in json.loads(record.read_text(encoding="utf-8"))["controls"])


class ConvertedAdapter(XeniumAdapter):
    """Reads a converted study for the platform its manifest names."""

    def __init__(self, platform: str, sample: str | None = None) -> None:
        super().__init__(sample)
        self.name = platform.strip().lower()

    def for_sample(self, sample: str) -> ConvertedAdapter:
        return ConvertedAdapter(self.name, sample)

    def _annotated_controls(self, store: Study) -> frozenset[str]:
        """The rows a person confirmed as controls: a vendor's names need not look like Xenium's."""
        record = store.inputs / "conversion.json"
        return super()._annotated_controls(store) | _confirmed(record, record.stat().st_mtime_ns)

    def validate(self, store: Study) -> list[str]:
        """The Xenium adapter's list, without what does not hold here: that this is not a Xenium study; that there
        is no method result, because clusters are enough to look at; and that a sample has no marker table of its
        own. A signed package holds one result for all samples, and the record of each cluster says that the
        samples were not compared. Unless each sample was clustered by itself: then one name can stand for two
        clusters, and one result cannot be read for both. With no cluster at all, the list says what is missing
        and what adds it."""
        problems = [UNFINISHED.format(store.id) if p == "the store declares no units" else p for p in super().validate(store)
                    if not p.startswith(("manifest platform is", "no method result")) and "has no per-sample marker table" not in p]
        if store.manifest.get("clustering_mode") == "independent" and (twice := self._in_two_samples(store)):
            problems.append(f"each sample was clustered by itself, so cluster {', '.join(twice)} of one sample is not the same cluster in "
                            "another, and one result cannot be read for both. Load each sample as a study of its own, or give the "
                            "clusters of each sample names of their own")
        return problems

    @staticmethod
    def _in_two_samples(store: Study) -> list[str]:
        """The cluster names that hold cells of more than one sample."""
        path = store.viz / "cells.parquet"
        if not path.is_file():
            return []
        samples = pd.read_parquet(path, columns=["sample", "cluster"]).dropna().groupby("cluster")["sample"].nunique()
        return sorted(samples.index[samples > 1].astype(str), key=natural_key)
