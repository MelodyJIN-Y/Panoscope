"""Stage 0 -- validate a dataset before any compute (fail closed).

1. **The store's §6.3 blockers**, from the declared platform's adapter: measured
   set, detectability frame, declared units, tissue/platform, per-sample tables,
   clustering mode. A missing label set is the starting state, not a blocker.
2. **The input checks**, through ``agent.data``: every cluster is called c and a number, the panel
   is non-empty, every cell has an ID of its own and, when a marker table is present, the cluster
   key covers every cluster, ``top_cluster`` labels are known, and every cluster has an assigned marker.

The adapter *returns* its problems (§6.4); this stage *raises*, naming all of them.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from panoscope.agent import config as cfg
from panoscope.agent import data
from panoscope.data.study import Study
from panoscope import platforms
from panoscope.platforms.xenium import is_no_signal


def validate(dataset_id: str | None = None) -> None:
    """Assert the dataset is interpretable. Raises on any gap, naming all of them."""
    dataset_id = dataset_id or cfg.DATASET_ID

    # Scope everything below to the study that was ASKED about. The v1 checks read
    # through ``agent.data``, which resolves the active study and has never looked at
    # ``dataset_id`` -- so ``panoscope build --study kidney``, which does not scope
    # anything (``cli.py``), validated the demo and reported the kidney study clean.
    # An already-active study with the right id is used as-is, because that is a
    # caller who has scoped a tree we could not resolve ourselves.
    store = cfg.current_study()
    if store.id != dataset_id:
        store = Study.open(dataset_id)
    with cfg.use_study(store):
        _check(store)


def _check(store: Study) -> None:
    """The two check groups, with the study already scoped."""
    try:
        problems = platforms.for_study(store).validate(store)
    except platforms.UnregisteredPlatform as exc:
        problems = [str(exc)]
    if problems:
        raise ValueError(
            f"[pipeline] study {store.id!r} is blocked; "
            f"{len(problems)} problem(s) must be fixed before it can be built:\n  - "
            + "\n  - ".join(problems)
        )

    if odd := [c for c in cfg.CLUSTER_ORDER if not re.fullmatch(r"c\d+", c)]:
        raise ValueError(f"[pipeline] this study calls its clusters {', '.join(odd[:5])}. Panoscope finds a cluster in a sentence by its "
                         "name, so each has to be called c and a number, as in c1. The upload page does this for a folder that it loads")
    if data.load_panel().empty:
        raise ValueError("[pipeline] panel is empty; the absence primitive needs it")
    files = {"cells": (data._cells_parquet(), data._cells_csv()), "expression": (data._expr_parquet(), data._expr_csv())}
    named = {what: data.cell_names(*at) for what, at in files.items() if any(f.exists() for f in at)}
    for what, rows in named.items():
        if "cell_id" not in rows:
            if "expression" in named:
                raise ValueError(f"[pipeline] the table of {what} has no column cell_id, so nothing says which genes belong to which cell. "
                                 "Where pandas keeps it as the label of each row, save the table with reset_index()")
            continue
        ids = rows["cell_id"]
        if nameless := int((ids.isna() | (ids == "")).sum()):
            raise ValueError(f"[pipeline] the table of {what} has rows without a cell_id ({nameless:,} in all). Give every cell an ID of "
                             "its own, or take those rows out")
        if len(twice := ids[ids.duplicated()]):
            raise ValueError(f"[pipeline] the table of {what} has the same cell_id more than once, such as {twice.iloc[0]} "
                             f"({twice.nunique():,} in all). A cell is found by its ID alone, so it would get the genes, the region or the "
                             "cluster of another. Give every cell an ID of its own: with several samples, put the name of its sample in front")
    if len(named) == 2 and not named["expression"]["cell_id"].isin(named["cells"]["cell_id"]).any():
        genes, cells = (", ".join(named[what]["cell_id"][:1]) or "none" for what in ("expression", "cells"))
        raise ValueError(f"[pipeline] no cell of the table of expression is in the table of cells: one has IDs such as {genes}, and the "
                         f"other such as {cells}. Every gene would look silent, so give each cell the same ID in both")
    if not data._markers_top().is_file():
        return  # no marker result: the marker workflow is not built, its checks have no table
    data.load_markers()                                  # raises when the table cannot be read

    # cluster_key.json is optional. If one IS provided it must cover every cluster.
    # The annotation is not held to that: a proposal may leave a cluster not yet
    # called, and that cluster is the biologist's to call.
    try:
        key = json.loads((store.inputs / "cluster_key.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        key = None
    if isinstance(key, dict) and key:
        missing_key = [c for c in cfg.CLUSTER_ORDER if c not in key]
        if missing_key:
            raise ValueError(f"[pipeline] cluster_key is missing clusters: {missing_key}")

    # Read the file, not ``data.load_markers()``: that reader drops the control
    # rows, and a control row carrying a bogus unit label is exactly the incoherence
    # this check exists to refuse. Filtering first made the guard quieter the moment
    # the reader got stricter.
    raw = pd.read_csv(data._markers_top())
    allowed = set(cfg.KNOWN_CLUSTERS)
    seen = {str(x).strip() for x in raw["top_cluster"] if not is_no_signal(x)}
    unknown = sorted(seen - allowed)
    if unknown:
        raise ValueError(
            f"[pipeline] markers_top has unknown top_cluster labels: {unknown} "
            f"(allowed: c1..cN + the no-signal sentinel in any case)"
        )

    empty = [c for c in cfg.CLUSTER_ORDER if data.get_cluster_markers(c).empty]
    if empty:
        raise ValueError(f"[pipeline] clusters with no assigned markers: {empty}")
