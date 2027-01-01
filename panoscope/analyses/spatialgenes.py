"""Spatially variable gene methods: which genes are patterned in the tissue.

Column names were read from each package's own source (``source``). SpatialDE's table is
used as written. nnSVG adds columns to ``rowData(spe)``; ``gene_name`` is the input's own
column there, named as in the package's vignette and its ``filter_genes``.
**Prepared-table convention:** Celina keeps one table per cell type, with genes as row
names and only p-values as columns. The preparation script stacks them as ``gene``,
``cell_type`` and ``celina_pvalue``: the ``CombinedPvals`` column, or the single unnamed
p-value of an ``approximation = TRUE`` run. The number is Celina's own; nothing is counted.

Two things a reader of these rows must know:

- **Celina's statistic is a p-value, so smaller is stronger.** Sort with
  ``spec.strongest_first``, never largest first.
- **Celina tests a gene inside one cell type**, so a gene tested in two types is two rows,
  and the cell type is part of what the row is about.
"""
from panoscope.analyses.spec import MethodSpec

_POOLED = ("all cell types are analysed together, so a marker of one type has a pattern wherever that type "
           "sits")
_SECTION = "the cells come from one section; distances between sections mean nothing"
_BLEED = ("segmentation assigned transcripts to the right cells; signal from neighbouring cells of another "
          "type can make a pattern")
_NOT = ("which cells carry the pattern, what it looks like or why it exists; expression level; or a "
        "difference between conditions")
_ALL_CELLS = "a gene's pattern across all cells together"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="spatialgenes_spatialde", package="SpatialDE", analysis="spatially-variable-genes",
        roles={"g": "g"}, statistic="FSV", signed=False, corroborating=("LLR", "l", "pval"),
        adjusted_p="qval", required=("g", "FSV", "LLR", "l", "pval", "qval"),
        measures=("how much of a gene's variation follows position. FSV is the fraction of variance "
                  "explained by a smooth spatial pattern, l the distance over which it changes, and pval "
                  "tests a model with that pattern against one without"),
        looks_at=_ALL_CELLS,
        does_not_measure=_NOT,
        assumptions=(
            _POOLED, _SECTION, _BLEED,
            ("counts were first made roughly normal, with sequencing depth regressed out; the model "
             "assumes normal noise"),
            "the pattern is smooth, with one distance scale inside the range searched (kernel_space)",
        ),
        missing_row_means=("every gene given to SpatialDE gets a row, so a missing gene was filtered out "
                           "before the run or removed from the file. A gene with a large qval was tested "
                           "and showed no clear pattern, which can also mean too little signal"),
        tests_everything=True,
        settings_to_record=("normalisation, and what was regressed out", "gene and cell filters",
                            "kernel_space", "section analysed"),
        citation=("Svensson V, Teichmann SA, Stegle O. SpatialDE: identification of spatially variable "
                  "genes. Nature Methods 15(5):343-346 (2018). doi:10.1038/nmeth.4636"),
        source="https://github.com/Teichlab/SpatialDE/blob/master/Python-module/SpatialDE/base.py"),
    MethodSpec(
        name="spatialgenes_nnsvg", package="nnSVG", analysis="spatially-variable-genes",
        roles={"g": "gene_name"}, statistic="prop_sv", signed=False,
        corroborating=("LR_stat", "rank", "pval", "mean", "spcov"), adjusted_p="padj",
        required=("gene_name", "prop_sv", "LR_stat", "rank", "pval", "padj"),
        measures=("how much of a gene's variation follows position. prop_sv is the spatial share of the "
                  "variance that the model fits; LR_stat compares that model with one that ignores "
                  "position, and rank orders the genes by it"),
        looks_at=_ALL_CELLS,
        does_not_measure=_NOT,
        assumptions=(
            _POOLED + ", unless cell type or region was given as a covariate (X)",
            _SECTION, _BLEED,
            "values are log-normalised counts or deviance residuals, not raw counts",
        ),
        missing_row_means=("every gene given to nnSVG gets a row, so a missing gene was filtered out first "
                           "(filter_genes drops mitochondrial and low-count genes) or removed from the "
                           "file. A gene with a large padj was tested and showed no clear pattern, which "
                           "can also mean too little signal"),
        tests_everything=True,
        settings_to_record=("assay_name", "X (covariates)", "n_neighbors", "filter_genes settings",
                            "how several sections were combined"),
        citation=("Weber LM, Saha A, Datta A, Hansen KD, Hicks SC. nnSVG for the scalable identification of "
                  "spatially variable genes using nearest-neighbor Gaussian processes. Nature "
                  "Communications 14:4059 (2023). doi:10.1038/s41467-023-39748-z"),
        source="https://github.com/lmweber/nnSVG/blob/devel/R/nnSVG.R"),
    MethodSpec(
        name="spatialgenes_celina", package="Celina", analysis="spatially-variable-genes",
        roles={"g": "gene", "ct": "cell_type"}, shape="gene_within_type",
        statistic="celina_pvalue", signed=False, p_value="celina_pvalue",
        corroborating=(),            # there is nothing else: no effect size, no adjusted p-value
        required=("gene", "cell_type", "celina_pvalue"),
        measures=("whether a gene varies across the tissue within one cell type, after the other types' "
                  "share of its expression is regressed out. The p-value combines tests over several "
                  "pattern shapes; smaller is stronger"),
        looks_at="a gene's pattern within one cell type",
        does_not_measure=("how large the pattern is: a p-value is all it gives, and it is not adjusted for "
                          "the number of genes. Nor where or in which direction the gene changes, or why"),
        assumptions=(
            _SECTION, _BLEED,
            ("the cell-type labels, or the estimated proportions, are right; its authors found it less able "
             "to detect genes with estimated proportions than with true ones"),
            "the single-cell reference used to choose genes matches this tissue",
            "normalised values suit the model, though the counts behind them are sparse",
        ),
        missing_row_means=("not evidence of no pattern: for each cell type Celina tests only genes that are "
                           "in its single-cell reference, are expressed enough, and are not mainly expressed "
                           "in another type"),
        tests_everything=False,
        settings_to_record=("cell types tested", "labels or proportions, and how they were made",
                            "single-cell reference used", "threshold", "approximation", "covariates"),
        citation=("Shang L, Wu P, Zhou X. Statistical identification of cell type-specific spatially "
                  "variable genes in spatial transcriptomics. Nature Communications 16:1059 (2025). "
                  "doi:10.1038/s41467-025-56280-4"),
        source="https://github.com/pekjoonwu/CELINA/blob/master/R/CELINA.R"),
)
