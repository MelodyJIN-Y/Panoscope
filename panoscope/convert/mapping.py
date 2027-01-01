"""``FormatMapping``: which file and column holds each thing. The only thing an agent writes.

Names a ``column`` may take:

- a column of a csv, tsv or parquet table; for a cell id also ``"fov+cell_ID"``, two or more
  columns that only together identify a cell (joined with ``_``)
- in a 10x matrix folder, ``feature_id`` / ``feature_name`` / ``feature_type`` of
  ``features.tsv.gz`` and ``barcode`` of ``barcodes.tsv.gz``
- in an ``.h5ad``, or a table of a SpatialData store, ``obs/<name>``, ``var/<name>``, ``obs/_index``,
  ``var/_index``, ``X`` or ``layers/<name>``; positions may be ``obsm/<key>/0`` and ``obsm/<key>/1``
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Parts that may be left out, but only with a reason in ``omitted``.
OPTIONAL = ("outlines", "samples", "controls")
#: A reason under this key allows cells found in one file but not in another to be left out.
UNMATCHED = "unmatched_cells"


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Part(_Strict):
    file: str = Field(min_length=1)
    column: str = ""             # empty only for a whole matrix or one row per molecule
    why: str = Field(min_length=1)


class Joined(Part):
    """A part with one row per cell, in a file of its own."""

    cell_id: str = Field(min_length=1)


class Genes(Part):
    """wide: ``column`` is empty and every column but the cell id and ``not_genes`` is a gene."""

    not_genes: tuple[str, ...] = ()


class Controls(Part):
    """The rows that are not genes: ``values`` of ``column`` that mark one, how their names start
    (``starts_with``, which also fits the next panel), or their ``names``."""

    values: tuple[str, ...] = ()
    starts_with: tuple[str, ...] = ()
    names: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _some(self):
        if not (self.names or self.starts_with or (self.column and self.values)):
            raise ValueError("controls need their names, how their names start, or a column and the values that mark them")
        if not all(s.strip() for s in self.starts_with):
            raise ValueError("starts_with holds a blank, which every gene starts with")
        return self


class XY(Part):
    """Positions (one row per cell) or outlines (one row per corner)."""

    cell_id: str = Field(min_length=1)
    x: str = Field(min_length=1)
    y: str = Field(min_length=1)


class Samples(Joined):
    donor_column: str = ""


class GeneInfo(_Strict):
    """Optional extra facts about each gene, joined by name."""

    file: str = Field(min_length=1)
    gene: str = Field(min_length=1)
    ensembl_id: str = ""
    annotation: str = ""


class FormatMapping(_Strict):
    layout: Literal["long", "wide", "mtx", "h5ad"]
    cells: Part                      # the cell id, in the counts file (long: may be any cell table)
    genes: Genes
    counts: Part                     # mtx: ``file`` is matrix.mtx(.gz); long: empty column = one per row
    positions: XY
    outlines: XY | None = None
    samples: Samples | None = None
    controls: Controls | None = None
    units: Literal["micrometre", "pixel"]
    um_per_pixel: float | None = Field(default=None, gt=0, allow_inf_nan=False,
                                       description="leave empty unless a file states it; a person is then asked")
    values: Literal["counts", "normalised"] = "counts"
    image: Part | None = None        # a TIFF the positions must fit inside
    clusters: Joined | None = None
    gene_info: tuple[GeneInfo, ...] = ()
    doubts: tuple[str, ...] = ()
    omitted: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _complete(self):
        if self.image and self.units == "micrometre" and self.um_per_pixel is None:
            raise ValueError("comparing positions in micrometres with an image needs um_per_pixel")
        if unknown := set(self.omitted) - {*OPTIONAL, UNMATCHED}:
            raise ValueError(f"cannot leave out {', '.join(sorted(unknown))}")
        for part in OPTIONAL:
            reason = self.omitted.get(part, "").strip()
            if getattr(self, part) is None and not reason:
                raise ValueError(f"{part} is left out without a reason")
            if getattr(self, part) is not None and part in self.omitted:
                raise ValueError(f"{part} is both mapped and left out")
        if UNMATCHED in self.omitted and not self.omitted[UNMATCHED].strip():
            raise ValueError("leaving out unmatched cells needs a reason")
        return self

    def files(self) -> tuple[str, ...]:
        parts = (self.cells, self.genes, self.counts, self.positions, self.outlines, self.samples,
                 self.controls, self.image, self.clusters, *self.gene_info)
        return tuple(sorted({p.file for p in parts if p is not None}))

    def reworded(self, files: Mapping[str, str], say: Callable[[str], str]) -> FormatMapping:
        """The same mapping with its files under other names, and its reasons and doubts passed through ``say``."""
        def walk(v: Any, key: str = "") -> Any:
            if isinstance(v, dict):
                return {k: walk(x, key if key == "omitted" else k) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [walk(x, key) for x in v]
            if key == "file":
                return files.get(v, v)
            return say(v) if isinstance(v, str) else v
        return FormatMapping.model_validate(walk(self.model_dump()))
