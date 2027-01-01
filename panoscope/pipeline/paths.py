"""On-disk layout for a per-dataset pipeline output tree.

    data/studies/<id>/
    ├── manifest.json          # dataset index + provenance + artifact hashes
    ├── inputs/                # raw provenance, copied + hashed
    ├── viz/                   # per-cell viz tables (later slices)
    └── interp/
        ├── verdicts.csv       # canonical 11-column annotation CSV
        └── clusters/c{n}.json # full per-cluster verdict (+ evidence + opening)

All helpers take an optional ``root`` so tests can point the tree at a tmp dir;
default is ``data/studies`` under the repo. Pure path math — no filesystem I/O.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from panoscope.agent import config as cfg

def datasets_root(root: Optional[Path] = None) -> Path:
    """``root`` if given, else the ACTIVE data root's ``studies/`` -- resolved now.

    Resolved per call, never at import: ``cfg.DATA_DIR_PATH`` follows
    ``PANOSCOPE_DATA_ROOT``. Every helper below routes through here.
    """
    return Path(root) if root is not None else cfg.DATA_DIR_PATH / "studies"


def dataset_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return datasets_root(root) / dataset_id


def inputs_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return dataset_dir(dataset_id, root) / "inputs"


def viz_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return dataset_dir(dataset_id, root) / "viz"


def interp_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return dataset_dir(dataset_id, root) / "interp"


def notes_json(dataset_id: str, name: str, root: Optional[Path] = None, *,
               write: bool = False) -> Path:
    """A notes file. For a study inside the checkout (the demo) a ``write`` and any later
    read use the user data root's copy, so a corpus build never rewrites committed files."""
    from panoscope.data import layout

    p = interp_dir(dataset_id, root) / name
    if layout._package_repo_root() not in p.resolve().parents:
        return p
    mine = layout.interp_dir(dataset_id, layout.user_data_root()) / name
    return mine if write or mine.is_file() else p


def clusters_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "clusters"


def cluster_json(dataset_id: str, cluster: str, root: Optional[Path] = None) -> Path:
    return clusters_dir(dataset_id, root) / f"{cluster.replace('/', '%2F')}.json"


def verdicts_csv(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "verdicts.csv"


def holistic_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "holistic.json"


def calibration_md(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "calibration.md"


# --------------------------------------------------------------------------- #
# Enrichment workflow (second interpretation slice) — its own interp/ artifacts,
# parallel to the marker verdicts, never mixed in.
# --------------------------------------------------------------------------- #
def enrichment_dir(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "enrichment"


def enrichment_cluster_json(dataset_id: str, cluster: str, root: Optional[Path] = None) -> Path:
    return enrichment_dir(dataset_id, root) / f"{cluster.replace('/', '%2F')}.json"


def enrichment_csv(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "enrichment.csv"


def pathway_themes_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "pathway_themes.json"


def pathway_notes_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "pathway_notes.json"


def manifest_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return dataset_dir(dataset_id, root) / "manifest.json"


# --------------------------------------------------------------------------- #
# Summary working-space edits (the biologist's hand-authored report prose). A
# runtime artifact the UI writes as the lab edits the Summary page — a sibling of
# the interp notes, not a build output. Gitignored (runtime user state).
# --------------------------------------------------------------------------- #
def summary_edits_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "summary_edits.json"


# --------------------------------------------------------------------------- #
# Sign-off / review state (the biologist's review checkmarks on the Summary
# board). Runtime user state, a sibling of ``summary_edits`` — records which
# calls the biologist has reviewed and accepted, never a computed value.
# --------------------------------------------------------------------------- #
def review_state_json(dataset_id: str, root: Optional[Path] = None) -> Path:
    return interp_dir(dataset_id, root) / "review_state.json"
