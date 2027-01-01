"""Spatial-domain methods: how the tissue divides into regions.

**Prepared-table convention.** All three packages write one label per cell, and none
scores a region. So the preparation script counts, and computes nothing else. One row per
region:

- ``banksy_domain``, ``stagate_domain`` or ``graphst_domain``: the package's own label. The
  column names the package because the tables are otherwise alike.
- ``composition``: the cell types in the region, most common first, separated by
  semicolons.
- ``n_cells``: cells in the region. A count.
- ``share_of_top_type``: the share of them that are the most common type. From counts.

The labels come from ``colData`` columns such as ``clust_M0_lam0.8_k50_res0.6`` (BANKSY's
R package), ``adata.obs['mclust']`` or another clustering of ``adata.obsm['STAGATE']``
(STAGATE), and ``adata.obs['domain']`` (GraphST).

**The statistic is a count of cells, not a score:** it ranks regions by size, never by how
real they are. A cell-type name in ``composition`` may hold a comma or a slash, such as
``T/NK cell``, but no semicolon.
"""
from panoscope.analyses.spec import MethodSpec

_LABELS = "the cell-type labels behind composition are fixed and were produced upstream"
_NUMBER = "the number of regions follows a setting a person chose, not the tissue"
_NOT = ("a true boundary; how certain a region is, since no score or p-value is given; what a region is or "
        "does; or why it formed. The counts describe a region after it was drawn and do not support it")
_MISSING = ("every cell given to the method gets a label, so every region has a row. A structure you "
            "expected and do not see was merged into another region, which depends on the settings")
_COUNTS = "Only the label is the package's: n_cells and share_of_top_type are counts made from it"
_SHARE_SETTING = "smallest share listed in composition"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="domains_banksy", package="BANKSY", analysis="spatial-domains",
        roles={"niche": "banksy_domain", "component": "composition"}, statistic="n_cells", signed=False,
        corroborating=("share_of_top_type",),
        required=("banksy_domain", "composition", "n_cells", "share_of_top_type"),
        measures=("regions found by clustering cells on their own expression together with the average "
                  f"expression around them; lambda sets how much the surroundings count. {_COUNTS}"),
        looks_at="each cell's expression together with the average around it",
        does_not_measure=_NOT,
        assumptions=(
            _LABELS, _NUMBER,
            ("lambda was set to find regions on this platform. On single-cell data a low value finds cell "
             "types instead; on older Visium spots its authors advise a low value for regions too"),
            "the surroundings used (k_geom) match the size of the structures of interest",
            "samples were scaled and joined so that a region does not just follow a section",
        ),
        missing_row_means=_MISSING, tests_everything=True,
        settings_to_record=("lambda", "k_geom", "use_agf or M", "npcs",
                            "algo, with its resolution or number of clusters", "smoothLabels, if used",
                            "how samples were scaled and joined", _SHARE_SETTING),
        citation=("Singhal V, Chou N, Lee J, et al. BANKSY unifies cell typing and tissue domain "
                  "segmentation for scalable spatial omics data analysis. Nature Genetics 56(3):431-441 "
                  "(2024). doi:10.1038/s41588-024-01664-3"),
        source="https://github.com/prabhakarlab/Banksy/blob/devel/R/cluster.R"),
    MethodSpec(
        name="domains_stagate", package="STAGATE", analysis="spatial-domains",
        roles={"niche": "stagate_domain", "component": "composition"}, statistic="n_cells", signed=False,
        corroborating=("share_of_top_type",),
        required=("stagate_domain", "composition", "n_cells", "share_of_top_type"),
        measures=("regions found in two steps: a graph attention auto-encoder learns a summary of each cell "
                  "or spot from its expression and its neighbours', then a separate clustering cuts the "
                  f"summary into regions. {_COUNTS}"),
        looks_at="a learned summary of each cell's expression and its neighbours'",
        does_not_measure=_NOT,
        assumptions=(
            _LABELS, _NUMBER,
            "the neighbour network (rad_cutoff or k_cutoff) suits the spacing of cells on this platform",
            ("when sections are joined, a neighbour in another section counts the same as one in this "
             "section, which its authors call a limitation"),
            "it was developed mainly on sequencing-based data and tried on one imaging dataset",
        ),
        missing_row_means=_MISSING, tests_everything=True,
        settings_to_record=("rad_cutoff or k_cutoff", "genes used (highly variable or all)",
                            "hidden_dims and n_epochs", "clustering method and number of clusters",
                            "how sections were joined", _SHARE_SETTING),
        citation=("Dong K, Zhang S. Deciphering spatial domains from spatially resolved transcriptomics with "
                  "an adaptive graph attention auto-encoder. Nature Communications 13:1739 (2022). "
                  "doi:10.1038/s41467-022-29439-6"),
        source="https://github.com/RucDongLab/STAGATE_pyG/blob/main/STAGATE_pyG/utils.py"),
    MethodSpec(
        name="domains_graphst", package="GraphST", analysis="spatial-domains",
        roles={"niche": "graphst_domain", "component": "composition"}, statistic="n_cells", signed=False,
        corroborating=("share_of_top_type",),
        required=("graphst_domain", "composition", "n_cells", "share_of_top_type"),
        measures=("regions found by a graph neural network that learns a summary in which adjacent cells or "
                  "spots are close, then clusters it into a number of regions chosen beforehand. "
                  f"{_COUNTS}"),
        looks_at="a learned summary in which adjacent cells are close",
        does_not_measure=_NOT,
        assumptions=(
            _LABELS, _NUMBER,
            ("if refinement was on, each cell took the most common label around it, which smooths edges and "
             "removes small or scattered regions"),
            "sections were aligned or joined so that a region does not just follow a section",
        ),
        missing_row_means=_MISSING, tests_everything=True,
        settings_to_record=("n_clusters", "clustering method (mclust, leiden or louvain)",
                            "refinement and radius", "datatype", "epochs", "how sections were joined",
                            _SHARE_SETTING),
        citation=("Long Y, Ang KS, Li M, et al. Spatially informed clustering, integration, and deconvolution "
                  "of spatial transcriptomics with GraphST. Nature Communications 14:1155 (2023). "
                  "doi:10.1038/s41467-023-36796-3"),
        source="https://github.com/JinmiaoChenLab/GraphST/blob/main/GraphST/utils.py"),
)
