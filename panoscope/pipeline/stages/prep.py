"""Stage 0-prep: raw inputs -> tidy per-dataset inputs (the .Rds boundary).

Panoscope's Python pipeline consumes TIDY files under ``data/studies/<id>/inputs/``;
it never reads a Seurat/jazzPanda ``.Rds`` at runtime. This stage is the documented
seam that produces those tidy files from the raw objects, by shelling out to the R
prep (``scripts/prep_data.R``). It is **read-if-present**: when the required tidy
inputs already exist (the bundled demo, or a dataset a collaborator already prepped),
it is a no-op and R is never invoked.

The tidy input contract (what the pipeline needs; produced by the R prep):

  inputs/markers_top.csv   optional  jazzPanda top_result: one row per gene, columns
                                     gene, top_cluster (c1..cN | NoSig), glm_coef,
                                     pearson, max_gg_corr, max_gc_corr[, cell_type]
  inputs/panel.parquet     REQUIRED  the analyzed panel: column `gene` (the absence
                                     primitive); optional ensembl_id, annotation
  inputs/enrichment.csv    optional  jazzPanda gene-set enrichment result (Pathways)
  inputs/de_*.csv          optional  DE results (edgeR), one per file
  viz/cells.(parquet|csv)  optional  cell x/y + cluster (Cell map)
  viz/umap.(parquet|csv)   optional  UMAP coords + cluster (UMAP view)

At least one result a registered method reads must be present. A cluster is called c and a
number in every file; loading a folder (``panoscope.convert.load``) gives such names.

A dataset that ships these needs no R at all. A dataset with only ``.Rds`` objects
runs the R prep here (Rscript required on PATH); if R is unavailable the stage fails
with the contract above so the gap is explicit, never silent.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from panoscope.agent import config as cfg
from panoscope.pipeline import paths

_R_PREP_SCRIPT = cfg.PROJECT_ROOT / "scripts" / "prep_data.R"


def _inputs_dir(dataset_id: str) -> Path:
    # Inputs always live in the canonical dataset tree; ``root`` is for outputs only.
    return paths.inputs_dir(dataset_id, None)


def _tidy_inputs_present(dataset_id: str) -> bool:
    """The panel plus something to interpret: a result a registered method reads, or clusters."""
    from panoscope import methods
    from panoscope.data.study import Study

    idir = _inputs_dir(dataset_id)
    return (idir / "panel.parquet").exists() and (
        any(methods.recognise_inputs(idir).values()) or bool(Study.open(dataset_id).units))


def _contract_error(dataset_id: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"{dataset_id} cannot be built yet. It needs the genes that were measured, and one method result or a table of clusters:\n"
        "  inputs/panel.parquet    (column 'gene')\n"
        "  inputs/markers_top.csv  (gene, top_cluster, glm_coef, pearson, max_gg_corr, max_gc_corr)\n"
        "  inputs/enrichment.csv   (jazzPanda enrichment result)\n"
        "  inputs/de_*.csv         (edgeR DE result)\n"
        "  viz/cells.*, viz/umap.* (optional; spatial views)"
    )


def run_prep(dataset_id: str | None = None, root: Optional[Path] = None) -> None:
    """Ensure the dataset's tidy inputs exist. No-op if present; else run the R prep.

    Read-if-present: when ``inputs/panel.parquet`` and a recognised method result are
    already there, returns immediately (R is never invoked). Otherwise runs the R
    prep to convert the raw ``.Rds`` objects into the tidy contract; raises a clear,
    actionable error if R is unavailable or the prep did not produce the inputs.
    """
    dataset_id = dataset_id or cfg.DATASET_ID
    if _tidy_inputs_present(dataset_id):
        return

    idir = _inputs_dir(dataset_id)
    if (idir / "conversion.json").is_file():             # loaded from raw data: a person adds the rest, and no R script can
        from panoscope.convert.adapter import UNFINISHED

        raise FileNotFoundError(UNFINISHED.format(dataset_id))
    rscript = shutil.which("Rscript")
    if rscript is None or not _R_PREP_SCRIPT.exists():
        raise _contract_error(dataset_id)

    idir.mkdir(parents=True, exist_ok=True)
    print(f"[prep] {dataset_id}: tidy inputs absent -> running {_R_PREP_SCRIPT.name}", flush=True)
    subprocess.run(
        [rscript, str(_R_PREP_SCRIPT), "--dataset", dataset_id],
        check=True,
        cwd=str(cfg.PROJECT_ROOT),
    )
    if not _tidy_inputs_present(dataset_id):
        raise _contract_error(dataset_id)
