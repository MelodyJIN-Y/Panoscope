"""Session-state schema + typed accessors for the Panoscope UI.

All mutable UI state lives in ``st.session_state`` behind these accessors. Every
selection here is a viewing control: it mutates one key and never recomputes a
value. Streamlit is imported lazily so the module imports without a server.
"""


from __future__ import annotations

import re

from panoscope.agent import config as cfg
from typing import Any, Optional

# --------------------------------------------------------------------------- #
# Key names (one place; accessors reference these, never bare strings)
# --------------------------------------------------------------------------- #
K_SELECTED_CLUSTER = "selected_cluster"
K_SELECTED_MARKERS = "selected_markers"
K_SELECTED_PATHWAYS = "selected_pathways"
K_BIN_UM = "bin_um"
K_INITIALIZED = "_ui_initialized"
K_STUDY = "_study"  # (data root, study id) this session opened; None = the default
K_LOOKED_AT = "looked_at"  # the results that the person at this window has looked at, by the code of the evidence

#: The keys that belong to the app and not to the open study: which page, the start pages, and the
#: ones that name their study themselves (``summary._skey`` ends in its hash).
_NOT_THE_STUDYS = re.compile(r"active_page$|_sel_restored$|ob_|raw_|_conv_seen_|.*__[0-9a-f]{8}$")

# --------------------------------------------------------------------------- #
# Closed vocabularies for the viewing/interaction controls
# --------------------------------------------------------------------------- #
BIN_SIZES_UM: tuple[int, ...] = (25, 50, 100)  # µm presets from the wireframe
DEFAULT_BIN_UM = 50  # interface-design §1.3: 25 µm is ~1 px/hex in a 310 px panel

def default_unit() -> str:
    """First unit of the current study, or ``""`` when it has none (no data is
    rendered as unavailable, never a traceback)."""
    try:
        order = cfg.CLUSTER_ORDER
    except Exception:  # noqa: BLE001 - no readable method output is "no units"
        return ""
    return order[0] if order else ""

# How many selected genes get a small-multiple panel; the selection itself is uncapped.
DEFAULT_MARKER_CAP = 4

# --------------------------------------------------------------------------- #
# Default seed values; callables give each session a fresh object.
# --------------------------------------------------------------------------- #
_DEFAULTS: dict[str, Any] = {
    K_SELECTED_CLUSTER: None,  # resolved lazily via default_unit()
    K_SELECTED_MARKERS: dict,   # {cluster: [gene, ...]} — per-cluster multi-select
    K_SELECTED_PATHWAYS: dict,  # {cluster: [gene_set, ...]} — per-cluster multi-select
    K_BIN_UM: DEFAULT_BIN_UM,
}


def _ss() -> Any:
    """Return ``st.session_state`` (import Streamlit lazily; import-safe module)."""
    import streamlit as st

    return st.session_state


def apply_session_study() -> None:
    """Point this rerun's context at the session's study, or back at the default.

    Unconditional: Streamlit may reuse a script thread across reruns, so a context
    left by another run must not survive. A fresh session restores the study from
    ``?study=&root=`` (the demo when absent or invalid), and the URL follows the session.
    """
    from pathlib import Path

    import streamlit as st

    from panoscope.data import layout, study as study_mod
    from panoscope.data.study import Study

    ss, qp = _ss(), st.query_params
    if K_STUDY not in ss:  # a fresh session: a refresh keeps the study the URL names
        sid, root = qp.get("study"), qp.get("root")
        ok = bool(sid and root) and Path(sid).name == sid and Study(id=sid, data_root=Path(root)).exists
        ss[K_STUDY] = (root, sid) if ok else None
    root, sid = ss[K_STUDY] or (None, None)
    for key, value in (("study", sid), ("root", root)):
        if value and qp.get(key) != value:
            qp[key] = value
        elif not value and key in qp:
            del qp[key]
    layout.set_session_root(Path(root) if root else None)
    if not sid:                                      # the default study, wherever it was loaded to
        sid = layout.default_study_id() or cfg.BUNDLED_DEMO_ID
        root = layout.root_of(sid)
        layout.set_session_root(root)
    cfg.set_study(Study(id=sid, data_root=Path(root)) if root else sid)
    if study_mod.changed(cfg.current_study()):
        st.cache_data.clear()
        st.cache_resource.clear()                    # a session holds the cells and genes that its tests read: gigabytes for a large slide


def open_study(store: Any) -> None:
    """Make ``store`` (``None``: the default) this session's study. Every switch, choice and unsaved
    word about the last one is forgotten: its c1 is another cluster, and "show it" was said about that."""
    ss = _ss()
    for key in [k for k in ss if not _NOT_THE_STUDYS.match(str(k))]:
        ss.pop(key, None)
    ss[K_STUDY] = (str(store.data_root), store.id) if store is not None else None
    apply_session_study()


def init_state() -> None:
    """Seed every session-state key to its default once per session (idempotent)."""
    ss = _ss()
    if ss.get(K_INITIALIZED):
        return
    for key, default in _DEFAULTS.items():
        if key not in ss:
            ss[key] = default() if callable(default) else default
    ss[K_INITIALIZED] = True


# --------------------------------------------------------------------------- #
# Selected cluster
# --------------------------------------------------------------------------- #
def get_selected_cluster() -> str:
    """Return the active cluster id (defaults to c1 before init)."""
    return _ss().get(K_SELECTED_CLUSTER) or default_unit()


def set_selected_cluster(cluster: str) -> None:
    """Select a cluster. Ignores an unknown id (fail-closed on bad input)."""
    apply_session_study()                                 # a button's callback runs before app.py does
    if cluster not in cfg.CLUSTER_ORDER:
        return
    _ss()[K_SELECTED_CLUSTER] = cluster


# --------------------------------------------------------------------------- #
# Selected pathways: per-cluster ordered multi-select of gene sets (viewing control).
# --------------------------------------------------------------------------- #
def get_selected_pathways(cluster: str) -> list[str]:
    """Return a copy of the gene sets selected FOR ``cluster``, in selection order."""
    return list(_ss().get(K_SELECTED_PATHWAYS, {}).get(cluster, []))


def toggle_pathway(cluster: str, gene_set: str) -> None:
    """Add ``gene_set`` to ``cluster``'s selection if absent, else remove it (order kept)."""
    sel = dict(_ss().get(K_SELECTED_PATHWAYS, {}))
    cur = list(sel.get(cluster, []))
    if gene_set in cur:
        cur.remove(gene_set)
    else:
        cur.append(gene_set)
    sel[cluster] = cur
    _ss()[K_SELECTED_PATHWAYS] = sel


def is_pathway_selected(cluster: str, gene_set: str) -> bool:
    """True if ``gene_set`` is selected for ``cluster``."""
    return gene_set in _ss().get(K_SELECTED_PATHWAYS, {}).get(cluster, [])


def set_selected_pathways(cluster: str, gene_sets: list[str]) -> None:
    """Replace ``cluster``'s selected gene sets (URL restore); de-duplicated."""
    sel = dict(_ss().get(K_SELECTED_PATHWAYS, {}))
    sel[cluster] = list(dict.fromkeys(gene_sets))
    _ss()[K_SELECTED_PATHWAYS] = sel


def active_pathways(cluster: str, cap: int = DEFAULT_MARKER_CAP) -> list[str]:
    """The selected pathways for ``cluster``, capped for small-multiples legibility."""
    return get_selected_pathways(cluster)[:cap]


# --------------------------------------------------------------------------- #
# Selected markers: per-cluster ordered multi-select (viewing control, no recompute).
# --------------------------------------------------------------------------- #
def get_selected_markers(cluster: str) -> list[str]:
    """Return a copy of the markers selected FOR ``cluster``, in selection order."""
    return list(_ss().get(K_SELECTED_MARKERS, {}).get(cluster, []))


def set_selected_markers(cluster: str, genes: list[str]) -> None:
    """Replace ``cluster``'s selected markers (URL restore).

    De-duplicated, first occurrence wins: two identical charts raise
    ``StreamlitDuplicateElementId`` and abort the script.
    """
    sel = dict(_ss().get(K_SELECTED_MARKERS, {}))
    sel[cluster] = list(dict.fromkeys(genes))
    _ss()[K_SELECTED_MARKERS] = sel


def toggle_marker(cluster: str, gene: str) -> None:
    """Add ``gene`` to ``cluster``'s selection if absent, else remove it (order kept)."""
    ss = _ss()
    by = dict(ss.get(K_SELECTED_MARKERS, {}))
    current = list(by.get(cluster, []))
    if gene in current:
        by[cluster] = [g for g in current if g != gene]
    else:
        by[cluster] = current + [gene]
    ss[K_SELECTED_MARKERS] = by


def is_marker_selected(cluster: str, gene: str) -> bool:
    """True if ``gene`` is currently selected for ``cluster``."""
    return gene in _ss().get(K_SELECTED_MARKERS, {}).get(cluster, [])


def active_markers(cluster: str, cap: int = DEFAULT_MARKER_CAP) -> list[str]:
    """Markers selected for ``cluster``, capped for small-multiples; ``cap <= 0`` is
    uncapped."""
    selected = get_selected_markers(cluster)
    if cap is not None and cap > 0:
        return selected[:cap]
    return selected


def set_pinned_marker(cluster: str, gene: Optional[str]) -> None:
    """Pin ``gene`` for ``cluster`` (append, keeping existing picks), or clear on None."""
    ss = _ss()
    by = dict(ss.get(K_SELECTED_MARKERS, {}))
    if gene is None:
        by[cluster] = []
    elif gene not in by.get(cluster, []):
        by[cluster] = list(by.get(cluster, [])) + [gene]
    ss[K_SELECTED_MARKERS] = by


# --------------------------------------------------------------------------- #
# Bin size — a pure viewing control (change the picture only, never a value)
# --------------------------------------------------------------------------- #
def get_bin_um() -> int:
    """Return the hex-bin size in µm (25 / 50 / 100)."""
    return int(_ss().get(K_BIN_UM, DEFAULT_BIN_UM))


def set_bin_um(bin_um: int) -> None:
    """Set the hex-bin size; values outside the presets are ignored. Never a value change."""
    if int(bin_um) in BIN_SIZES_UM:
        _ss()[K_BIN_UM] = int(bin_um)
