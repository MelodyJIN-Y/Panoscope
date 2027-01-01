"""Marker methods: what each one's numbers mean when the question is "what is this cluster?".

Column names were read from each package's own source (``source``). **Prepared-table
convention:** a package writes one table per comparison, so a study's file holds those
tables stacked, with the comparison in an added column. Here that column is ``cluster``
(FindAllMarkers and jazzPanda write theirs already), and row names become ``gene``.

One known ambiguity: limma and Seurat write the same columns for a cluster against the
rest and for a condition against another. A ``contrast`` column marks the second, so
these two forbid it. A table with neither ``cluster`` nor ``contrast`` is not
recognised, and the person is asked what was compared.
"""
from panoscope.analyses.spec import MethodSpec

_UPSTREAM_LABELS = ("cluster labels are fixed and were produced upstream; the method conditions "
                    "on them and cannot question them")
_CELLS_NOT_SAMPLES = ("cells are treated as independent observations, which they are not: they "
                      "are nested in samples, so the p-value does not generalise to new samples")
_ALL_OTHERS = ("the comparison group is the rest of the tissue, so the number moves when the rest "
               "changes, with no change in this cluster")
_SEGMENTATION = ("segmentation assigned transcripts to the right cells; a mis-segmented cell "
                 "carries its neighbour's transcripts into this cluster's average")
_AVERAGE = "a gene's average expression in the cluster's cells against the other cells"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="markers_jazzpanda", package="jazzPanda", analysis="marker-analysis",
        roles={"g": "gene"}, unit="top_cluster", statistic="glm_coef",
        signed=False,          # each gene is given its best cluster; there is no "down"
        clear_above=0,         # a gene that marks nothing has a coefficient of exactly zero
        corroborating=("pearson", "max_gg_corr", "max_gc_corr"),
        required=("gene", "top_cluster", "glm_coef", "pearson", "max_gg_corr", "max_gc_corr"),
        measures=("whether a gene's transcripts fall in the same tissue tiles as a cluster's cells: "
                  "the lasso/GLM coefficient on that cluster's binned-count vector, with sample "
                  "and background vectors as covariates when they were supplied"),
        looks_at="the one cluster that a gene's transcripts sit with in the tissue",
        does_not_measure=("mean expression, fold change or any cell-level difference; abundance per "
                          "cell; cell-type identity; causation or regulation; or anything about a "
                          "gene that is not on the panel. A large glm_coef does not mean a gene is "
                          "highly expressed, only that its transcripts sit where the cluster sits"),
        assumptions=(
            "a gene's binned counts rise linearly with its cluster's; counts are not normalised",
            "the tile grid was chosen before the run and is part of the result, not a viewing control",
            _UPSTREAM_LABELS,
            "each gene is given to at most one cluster, so its coefficient exists only for that one",
            "small or rare clusters have less power and a less stable ranking",
        ),
        missing_row_means=("get_top_mg returns one row for every gene analysed, so a gene with no row "
                           "was not analysed. A gene that was tested and marks nothing is present, "
                           "with top_cluster 'NoSig' and a coefficient of zero"),
        tests_everything=True,
        settings_to_record=("bin_type and bin_param (the tile grid)", "coef_cutoff",
                            "background (negative-control vectors)", "samples in the model"),
        citation=("Jin X, Putri GH, Cheng J, Asselin-Labat ML, Smyth G, Phipson B. jazzPanda: "
                  "spatially aware marker gene detection for imaging-based spatial transcriptomics. "
                  "bioRxiv (2026), preprint. doi:10.64898/2026.02.13.705867 "
                  "(package: doi:10.18129/B9.bioc.jazzPanda)"),
        source="https://github.com/phipsonlab/jazzPanda/blob/main/R/lm_mg_result.R"),
    MethodSpec(
        name="markers_findmarkers", package="Seurat", analysis="marker-analysis",
        roles={"g": "gene"}, unit="cluster", statistic="avg_log2FC", signed=True,
        corroborating=("pct.1", "pct.2", "p_val"),
        required=("gene", "cluster", "avg_log2FC", "pct.1", "pct.2", "p_val", "p_val_adj"),
        forbids=("contrast",), adjusted_p="p_val_adj",
        measures=("the log2 ratio of a gene's average expression in one cluster's cells against all "
                  "other cells, with a per-gene test over cells (Wilcoxon rank sum by default) and "
                  "the share of cells in each group where the gene was detected (pct.1, pct.2)"),
        looks_at=_AVERAGE,
        does_not_measure=("anything spatial: an evenly spread gene and a tightly clustered one can "
                          "score the same. Nor cell-type identity, abundance, causation, a difference "
                          "between conditions, or anything about a gene that is not on the panel"),
        assumptions=(
            _UPSTREAM_LABELS, _CELLS_NOT_SAMPLES, _ALL_OTHERS, _SEGMENTATION,
            "counts were normalised and log-transformed before the ratio was taken",
        ),
        missing_row_means=("not evidence of absence: min.pct and logfc.threshold stop genes being "
                           "tested, and return.thresh and only.pos drop tested genes from the table"),
        tests_everything=False,
        settings_to_record=("test.use", "min.pct", "logfc.threshold", "return.thresh", "only.pos",
                            "assay and slot or layer", "latent.vars"),
        citation=("Hao Y, Stuart T, Kowalski MH, et al. Dictionary learning for integrative, "
                  "multimodal and scalable single-cell analysis. Nature Biotechnology 42:293-304 "
                  "(published online 2023). doi:10.1038/s41587-023-01767-y"),
        source="https://github.com/satijalab/seurat/blob/main/R/differential_expression.R"),
    MethodSpec(
        name="markers_limma", package="limma", analysis="marker-analysis",
        roles={"g": "gene"}, unit="cluster", statistic="logFC", signed=True,
        corroborating=("AveExpr", "t", "P.Value", "B"),
        required=("gene", "cluster", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val"),
        forbids=("contrast",), adjusted_p="adj.P.Val",
        measures=("the log2 fold change of a gene for one cluster under a linear model, with a t "
                  "statistic whose variance is moderated across genes. What the cluster was compared "
                  "with is set by the contrast matrix and is not written in the table"),
        looks_at=_AVERAGE,
        does_not_measure=("anything spatial; cell-type identity; a difference between conditions; or "
                          "anything about a gene that is not on the panel"),
        assumptions=(
            _UPSTREAM_LABELS, _SEGMENTATION,
            "the contrast is the cluster against the others; the table cannot confirm it",
            "log-expression values suit a linear model, or were given precision weights (voom)",
            ("rows of the model are either cells or summed samples; if cells, the p-value does not "
            "generalise to new samples"),
        ),
        missing_row_means=("not evidence of absence: topTable returns only the top genes unless asked "
                           "for all, can cut by p.value and lfc, and never sees genes filtered before "
                           "the fit"),
        tests_everything=False,
        settings_to_record=("the contrast matrix", "cells or pseudobulk samples as observations",
                            "voom or log values", "expression filter before the fit",
                            "topTable number, p.value and lfc", "trend and robust in eBayes"),
        citation=("Ritchie ME, Phipson B, Wu D, et al. limma powers differential expression analyses "
                  "for RNA-sequencing and microarray studies. Nucleic Acids Research 43(7):e47 "
                  "(2015). doi:10.1093/nar/gkv007"),
        source="https://github.com/bioc/limma/blob/devel/R/toptable.R"),
)
