"""Gene-set methods: what each one's numbers mean when the question is "which programs are active?".

**Prepared-table convention:** results are stacked over clusters, so ``cluster`` is an
added column. camera keeps set names as row names, which become ``gene_set``. fgsea
already names its set column ``pathway``; its ``leadingEdge`` is a list, which a flat
file cannot hold, so it is written as ``leading_edge``, joined by ``;``.

- **camera reports no effect size.** Its table has a p-value and the word Up or Down,
  so the p-value is the only number it offers as a statistic (smaller is stronger), and
  the row's direction is read from that word.
- **jazzPanda's gene-set test is not in the public package.** Its columns were read from
  a real output file in this repository, not from documentation.
"""
from panoscope.analyses.spec import MethodSpec

_UPSTREAM_LABELS = ("cluster labels are fixed and were produced upstream; the test conditions on "
                    "them and cannot question them")
_PANEL = ("the background is the genes that were measured; on a targeted panel those were chosen "
          "for a biological question, so enrichment is relative to that choice")
_RANK = "whether the set's genes rank higher or lower than the other genes"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="genesets_jazzpanda", package="jazzPanda gene-set test", analysis="gene-set-analysis",
        roles={"set": "gene_set", "member": "genes_selected"}, unit="cluster",
        statistic="test_statistic",
        signed=False,          # one-sided test: over-representation only
        corroborating=("n_overlap", "geneset_size", "weighted_mean_coef", "gc_corr", "p_value"),
        required=("gene_set", "cluster", "test_statistic", "p_value", "p_adj_bh", "n_overlap",
                  "geneset_size", "genes_tested", "genes_selected"),
        adjusted_p="p_adj_bh", list_sep=",",
        measures=("over-representation of a set's on-panel genes among the genes whose spatial "
                  "pattern follows this cluster: the set's selected genes, weighted by inverse "
                  "standard error, against the mean of the other panel genes in a one-sided z-test"),
        looks_at="where the transcripts of the set's genes sit in the tissue",
        does_not_measure=("pathway activity, or whether a program is running; expression level or fold "
                          "change; anything genome-wide; anything about the set's off-panel genes. It "
                          "does not confirm or question the cluster's cell type"),
        assumptions=(
            _PANEL, _UPSTREAM_LABELS,
            ("the coefficients come from the same spatial model as the jazzPanda markers, so the two "
            "are not independent"),
            "power falls with the number of the set's genes on the panel",
        ),
        missing_row_means=("not evidence of absence: the file may hold only the top sets for each "
                           "cluster, so a missing set may have been scored and left out"),
        tests_everything=False,
        settings_to_record=("gene-set collection and release", "how many top sets were kept",
                            "the tile grid of the underlying model", "the panel used as background"),
        citation=("No publication describing this test was found. The package it builds on: Jin M, "
                  "Phipson B. jazzPanda. Bioconductor R package. doi:10.18129/B9.bioc.jazzPanda"),
        source=("data/jazzpanda/hbc_sp1_top10_hallmark_test_statistic.csv (header of a real output "
                "file; no public documentation of these columns was found, 2026-12-24)")),
    MethodSpec(
        name="genesets_camera", package="limma camera", analysis="gene-set-analysis",
        roles={"set": "gene_set"}, unit="cluster", statistic="PValue",
        signed=False, direction="Direction",
        corroborating=("NGenes", "Correlation"),
        required=("gene_set", "cluster", "NGenes", "Direction", "PValue"),
        adjusted_p="FDR", p_value="PValue",        # camera leaves FDR out when only one set was tested
        measures=("whether the genes in a set rank higher or lower for differential expression than "
                  "the genes not in it, allowing for correlation between the set's genes. The table "
                  "gives a two-sided p-value and a direction; it gives no effect size"),
        looks_at=_RANK,
        does_not_measure=("how large the change is; which genes carry it; pathway activity; anything "
                          "spatial; or anything about the set's genes that were not measured"),
        assumptions=(
            _PANEL, _UPSTREAM_LABELS,
            ("by default one small preset correlation is used for every set, rather than estimating it, "
            "which ranks interpretable sets higher at some cost in error control"),
            ("the genes of an active set move in the same direction; a set with genes going both ways "
            "can be missed"),
            "the contrast is the cluster against the others; the table cannot confirm it",
        ),
        missing_row_means=("the set was not given to camera, or was dropped beforehand for having too "
                           "few measured genes; camera returns a row for every set it is given"),
        tests_everything=False,
        settings_to_record=("gene-set collection and release", "inter.gene.cor", "use.ranks",
                            "camera or cameraPR", "the contrast", "the genes used as background"),
        citation=("Wu D, Smyth GK. Camera: a competitive gene set test accounting for inter-gene "
                  "correlation. Nucleic Acids Research 40(17):e133 (2012). doi:10.1093/nar/gks461"),
        source="https://github.com/bioc/limma/blob/devel/man/camera.Rd"),
    MethodSpec(
        name="genesets_gsea", package="fgsea", analysis="gene-set-analysis",
        roles={"set": "pathway", "member": "leading_edge"}, unit="cluster", statistic="NES", signed=True,
        corroborating=("ES", "size", "pval", "log2err"),
        required=("pathway", "cluster", "pval", "padj", "ES", "NES", "size", "leading_edge"),
        adjusted_p="padj",
        measures=("whether a set's genes gather at the top or bottom of one ranked gene list: the "
                  "enrichment score divided by the mean score of random sets of the same size (NES), "
                  "with the leading-edge genes that produce it"),
        looks_at=_RANK,
        does_not_measure=("pathway activity; the size of any gene's change; anything spatial; or "
                          "anything about the set's genes missing from the ranking. It cannot tell "
                          "what the genes were ranked by"),
        assumptions=(
            _PANEL, _UPSTREAM_LABELS,
            ("the ranking statistic is meaningful and covers all measured genes, not only significant "
            "ones"),
            ("random sets of genes are the comparison, so correlation between a set's genes can make "
            "p-values too small"),
        ),
        missing_row_means=("not evidence of absence: sets outside minSize and maxSize are left out, "
                           "and tables are often cut to significant or collapsed sets"),
        tests_everything=False,
        settings_to_record=("the ranking statistic", "gene-set collection and release",
                            "minSize and maxSize", "scoreType", "gseaParam", "eps", "random seed"),
        citation=("Korotkevich G, Sukhov V, Budin N, Shpak B, Artyomov MN, Sergushichev A. Fast gene "
                  "set enrichment analysis. bioRxiv (2016), preprint. doi:10.1101/060012. The method "
                  "itself: Subramanian A, Tamayo P, Mootha VK, et al. Gene set enrichment analysis. "
                  "PNAS 102(43):15545-15550 (2005). doi:10.1073/pnas.0506580102"),
        source="https://github.com/bioc/fgsea/blob/devel/man/fgseaMultilevel.Rd"),
)
