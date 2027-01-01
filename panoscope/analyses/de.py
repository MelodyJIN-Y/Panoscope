"""Differential-expression methods: what changed in one cell type between conditions.

Column names were read from each package's own documentation or source (``source``).
**Prepared-table convention:** each package writes one table per cell type and contrast
with genes as row names. A study's file stacks them, with ``gene``, ``cell_type`` and
``contrast`` as added columns. ``contrast`` should say which condition is the numerator
("treated vs control"), because no package writes that in its table and the sign of the
fold change means nothing without it.
"""
from panoscope.analyses.spec import MethodSpec

_KEYS = ("gene", "cell_type", "contrast")
_ROLES = {"g": "gene", "ct": "cell_type", "contrast": "contrast"}
_NOT = ("anything spatial, since counts are summed over a sample's cells first; anything about a "
        "single cell; whether the cell-type labels are right; or anything about a gene that is not "
        "on the panel")
_LEVEL = "a gene's level in one cell type, between two conditions"
_ASSUME = (
    "cell-type labels are fixed and were produced upstream",
    ("counts were summed for each donor within each cell type, so the donor is the replicate; if cells, or "
    "several samples of one donor, were used instead, the p-value does not generalise to new donors"),
    "samples were assigned to the right conditions; no result table can confirm it",
    "condition is not tied to batch, or batch is in the design",
    ("segmentation assigned transcripts to the right cells; a mis-segmented cell carries its "
    "neighbour's transcripts into the sum"),
)

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="de_edger", package="edgeR", analysis="differential-expression",
        roles=_ROLES, statistic="logFC", signed=True,
        corroborating=("logCPM", "F", "LR", "PValue"),
        required=(*_KEYS, "logFC", "logCPM", "PValue", "FDR"),
        forbids=("Nhood", "SpatialFDR"),           # miloR stores edgeR's columns beside these
        adjusted_p="FDR",
        measures=("the log2 fold change in a gene's abundance between two conditions within one cell "
                  "type, from a negative binomial model with dispersion moderated across genes"),
        looks_at=_LEVEL,
        does_not_measure=_NOT,
        assumptions=(*_ASSUME, "library sizes were normalised (TMM or equivalent) before the fit"),
        missing_row_means=("not evidence of no change: genes filtered by expression were never tested, "
                           "and topTags returns only its top rows unless asked for all"),
        tests_everything=False,
        settings_to_record=("the design and contrast", "samples in each condition",
                            "expression filter (filterByExpr)", "normalisation method",
                            "test used (glmQLFTest, glmLRT, glmTreat, exactTest)",
                            "topTags n and p.value"),
        citation=("Robinson MD, McCarthy DJ, Smyth GK. edgeR: a Bioconductor package for "
                  "differential expression analysis of digital gene expression data. "
                  "Bioinformatics 26(1):139-140 (2010). doi:10.1093/bioinformatics/btp616"),
        source="https://github.com/bioc/edgeR/blob/devel/man/topTags.Rd"),
    MethodSpec(
        name="de_limma", package="limma", analysis="differential-expression",
        roles=_ROLES, statistic="logFC", signed=True,
        corroborating=("AveExpr", "t", "P.Value", "B"),
        required=(*_KEYS, "logFC", "AveExpr", "t", "P.Value", "adj.P.Val"),
        adjusted_p="adj.P.Val",
        measures=("the log2 fold change of a gene between conditions within one cell type under a "
                  "linear model, with a t statistic whose variance is moderated across genes"),
        looks_at=_LEVEL,
        does_not_measure=_NOT,
        assumptions=(*_ASSUME,
                     "log-expression values suit a linear model, or were given precision weights (voom)"),
        missing_row_means=("not evidence of no change: genes filtered before the fit were never tested, "
                           "and topTable returns only its top rows unless asked for all"),
        tests_everything=False,
        settings_to_record=("the design and contrast", "samples in each condition",
                            "voom or log values", "expression filter", "trend and robust in eBayes",
                            "blocking or duplicateCorrelation", "topTable number, p.value and lfc"),
        citation=("Ritchie ME, Phipson B, Wu D, et al. limma powers differential expression analyses "
                  "for RNA-sequencing and microarray studies. Nucleic Acids Research 43(7):e47 "
                  "(2015). doi:10.1093/nar/gkv007"),
        source="https://github.com/bioc/limma/blob/devel/R/toptable.R"),
    MethodSpec(
        name="de_deseq2", package="DESeq2", analysis="differential-expression",
        roles=_ROLES, statistic="log2FoldChange", signed=True,
        corroborating=("baseMean", "lfcSE", "stat", "pvalue"),
        # `stat` is left out of required: some shrinkage estimators in lfcShrink drop it.
        required=(*_KEYS, "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj"),
        adjusted_p="padj",
        measures=("the log2 fold change in a gene's abundance between conditions within one cell type, "
                  "from a negative binomial model with dispersion shrunk toward a trend"),
        looks_at=_LEVEL,
        does_not_measure=_NOT,
        assumptions=(*_ASSUME,
                     ("most genes do not change, so size factors reflect depth; a small targeted panel "
                     "can break this")),
        missing_row_means=("the gene was filtered out before the fit, or dropped from the table after "
                           "it. A row that is present with padj NA is different: the gene had too few "
                           "counts, or one sample was an outlier, and no adjusted p-value was given"),
        tests_everything=False,
        settings_to_record=("the design and contrast", "samples in each condition",
                            "lfcShrink used, and its type", "independentFiltering and alpha",
                            "cooksCutoff", "lfcThreshold", "Wald or LRT"),
        citation=("Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion for "
                  "RNA-seq data with DESeq2. Genome Biology 15(12):550 (2014). "
                  "doi:10.1186/s13059-014-0550-8"),
        source="https://github.com/bioc/DESeq2/blob/devel/man/results.Rd"),
)
