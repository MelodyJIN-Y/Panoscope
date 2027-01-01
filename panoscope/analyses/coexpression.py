"""Co-expression methods: which genes rise and fall together.

Column names were read from each package's own source (``source``). **Prepared-table
convention:** each package writes one row per *gene*, but a result here is a *module*, so
the preparation script writes one row per module. ``members`` is the module's genes as the
package assigned them, separated by semicolons. ``n_genes`` is how many: the only count.
Everything else is copied from the package, for one named gene of the module:

- **Smoothie**, node table of ``make_spatial_network``: ``smoothie_module`` is
  ``module_label``; ``hub_gene`` is the module's first ``name`` (the table is sorted by
  ``rescaled_weighted_degree``); that gene's ``rescaled_weighted_degree``,
  ``weighted_degree``, ``degree`` and ``margin_score``. Modules of one gene are left out.
- **hdWGCNA**, ``GetHubGenes`` and ``GetModules``: ``hdwgcna_module`` is ``module``;
  ``hub_gene`` and ``kME`` are the module's first row. ``grey`` (no module) is left out.
- **Hotspot**, ``compute_autocorrelations`` and ``create_modules``: ``hotspot_module`` is
  ``Module``; ``top_gene`` is its gene with the highest ``Z``, with that gene's ``Z``,
  ``C``, ``Pval`` and ``FDR``. Module ``-1`` (unassigned) is left out.

**So the statistic belongs to one gene, not to the module.** None of the three gives a
module a score of its own.
"""
from panoscope.analyses.spec import MethodSpec

_POOLED = ("the cells analysed are of one type, or differences between types are part of the question: "
           "with types pooled, the genes of one type form a module without moving together inside it")
_ONE_MODULE = "each gene is given to at most one module, though it may fit another nearly as well"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="coexpression_smoothie", package="Smoothie", analysis="gene-coexpression",
        roles={"hub": "hub_gene", "member": "members"}, statistic="rescaled_weighted_degree", signed=False,
        corroborating=("weighted_degree", "degree", "margin_score", "n_genes"),
        required=("smoothie_module", "hub_gene", "members", "n_genes", "rescaled_weighted_degree",
                  "margin_score"),
        measures=("groups of genes whose smoothed maps look alike: correlation between genes after Gaussian "
                  "smoothing over the tissue, kept above a cut-off and clustered. The number is the hub "
                  "gene's total rescaled correlation with every gene it is linked to"),
        looks_at="genes whose smoothed maps of the tissue look alike",
        does_not_measure=("regulation or cause; whether the genes are in the same cells, since smoothing "
                          "blends each cell with those around it; genes that avoid each other, since only "
                          "correlations above the cut-off are kept; or a p-value"),
        assumptions=(
            "the smoothing width (gaussian_sd) suits the size of the structures of interest",
            "the correlation cut-off (pcc_cutoff) separates real likeness from chance",
            _POOLED, _ONE_MODULE,
        ),
        missing_row_means=("not evidence that a gene moves alone: it may have been filtered out before the "
                           "run. Genes left in a module of their own, with no correlation strong enough to "
                           "join another, are not in this table"),
        tests_everything=False,
        settings_to_record=("gaussian_sd, in micrometres", "grid_based_or_not, with stride",
                            "min_spots_under_gaussian", "pcc_cutoff", "clustering_power",
                            "gene filter and normalisation"),
        citation=("Holdener C, De Vlaminck I. Smoothie: efficient inference and integration of spatial "
                  "co-expression networks from denoised spatial transcriptomics data. Communications "
                  "Biology 9:459 (2026). doi:10.1038/s42003-026-09898-z"),
        source="https://github.com/caholdener01/Smoothie/blob/main/smoothie/network_analysis.py"),
    MethodSpec(
        name="coexpression_hdwgcna", package="hdWGCNA", analysis="gene-coexpression",
        roles={"hub": "hub_gene", "member": "members"}, statistic="kME", signed=False,
        corroborating=("n_genes",),
        required=("hdwgcna_module", "hub_gene", "kME", "members", "n_genes"),
        measures=("groups of genes that rise and fall together across metacells (small groups of similar "
                  "cells, added or averaged) or metaspots. kME is the correlation of one gene with its "
                  "module's summary profile across single cells; here, that of the first hub gene"),
        looks_at="genes that rise and fall together across small groups of similar cells",
        does_not_measure=("regulation or cause; anything about position in the tissue, unless metaspots "
                          "were used; or how strong the module is as a whole, since kME belongs to one "
                          "gene"),
        assumptions=(
            _POOLED, _ONE_MODULE,
            "metacells were made within each cell type and sample, not across them",
            "the soft power, chosen by a test or by hand, gives the network a sensible shape",
            "enough genes were used; the package warns when there are few, as on a targeted panel",
        ),
        missing_row_means=("not evidence that a gene moves alone: genes not selected for the network were "
                           "never tested, and genes in no module (grey) are not in this table. A group "
                           "smaller than minModuleSize cannot appear"),
        tests_everything=False,
        settings_to_record=("gene_select (variable, fraction or a list)", "cell types and samples used (SetDatExpr)",
                            "metacells or metaspots, and k", "soft_power", "networkType and TOMType",
                            "minModuleSize, mergeCutHeight and deepSplit",
                            "harmonized module summaries, if used",
                            "group_name in ModuleConnectivity"),
        citation=("Morabito S, Reese F, Rahimzadeh N, Miyoshi E, Swarup V. hdWGCNA identifies co-expression "
                  "networks in high-dimensional transcriptomics data. Cell Reports Methods 3(6):100498 "
                  "(2023). doi:10.1016/j.crmeth.2023.100498"),
        source="https://github.com/smorabit/hdWGCNA/blob/dev/R/getters_and_setters.R"),
    MethodSpec(
        name="coexpression_hotspot", package="Hotspot", analysis="gene-coexpression",
        roles={"hub": "top_gene", "member": "members"}, statistic="Z", signed=False,
        corroborating=("C", "Pval", "n_genes"), adjusted_p="FDR",
        required=("hotspot_module", "top_gene", "members", "n_genes", "Z", "C", "FDR"),
        measures=("groups of genes that vary together between similar cells. Z says how much more alike "
                  "neighbouring cells are in one gene than a null model expects; here, that of the gene "
                  "with the highest Z in the module"),
        looks_at="genes that vary together between cells that are alike",
        does_not_measure=("regulation or cause; a score or p-value for the module, since Z and FDR belong to "
                          "one gene; or position in the tissue, unless that was the likeness used: Hotspot "
                          "also runs on expression or lineage"),
        assumptions=(
            "the likeness between cells (tissue position, expression or lineage) is the one being asked about",
            "the null model suits the counts",
            _POOLED, _ONE_MODULE,
        ),
        missing_row_means=("not evidence that a gene moves alone: only genes chosen beforehand, usually "
                           "those with a clear pattern of their own, were compared, and unassigned genes "
                           "(module -1) are not in this table"),
        tests_everything=False,
        settings_to_record=("likeness used: tissue position, expression or lineage",
                            "n_neighbors and weighted_graph", "model",
                            "genes given to compute_local_correlations",
                            "min_gene_threshold, core_only and fdr_threshold"),
        citation=("DeTomaso D, Yosef N. Hotspot identifies informative gene modules across modalities of "
                  "single-cell genomics. Cell Systems 12(5):446-456.e9 (2021). "
                  "doi:10.1016/j.cels.2021.04.005"),
        source="https://github.com/YosefLab/Hotspot/blob/master/hotspot/local_stats.py"),
)
