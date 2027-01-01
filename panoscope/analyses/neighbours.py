"""Neighbourhood methods: which cell types sit together more, or less, than chance gives.

Column names were read from each package's own source (``source``). Both tables are used
as the package writes them; nothing is prepared.

Three things a reader of these rows must know:

- **histoCAT's test is read through imcRtools.** The histoCAT app draws a heatmap of 1, 0
  and -1 for each image and pair, and writes no table. ``imcRtools::testInteractions`` runs
  the same test and writes one; there those values are ``sigval``.
- **That table does not say how neighbours were counted.** Of its four ways, histoCAT's is
  ``conditional`` (``histocat`` before version 1.15.3). So the way is a setting to record,
  and a person is asked for it. Its newer ``zscore`` column, with that way of counting, is
  the score the COZI paper describes, without COZI's ``cond_ratio``.
- **imcRtools tests each image alone**, so a pair of cell types has one row for each image,
  and the image is part of what the row is about. Images are numbered, never named: a name
  may hold a patient's.
"""
from panoscope.analyses.spec import MethodSpec

_LABELS = ("cell-type labels are fixed and were produced upstream; one wrong label moves every pair "
           "it takes part in")
_SHUFFLE = ("shuffling labels over the whole image is a fair picture of chance. Tissue has compartments, "
            "so two types that only share one can look like neighbours")
_GRAPH = "what counts as a neighbour was chosen before the run, and is part of the result"
_NEIGHBOURS = "how many neighbours of one type the cells of another have, against shuffled labels"

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="neighbours_histocat", package="histoCAT (imcRtools)", analysis="neighbourhood-analysis",
        roles={"centre": "from_label", "neighbour": "to_label", "image": "group_by"},
        shape="adjacency_in_image",
        statistic="sigval",          # histoCAT's own result. ct is a raw count, not compared with chance
        signed=True, clear_above=0,  # 1 more than chance, -1 fewer, 0 neither
        corroborating=("ct", "p_gt", "p_lt", "p", "zscore"),
        required=("group_by", "from_label", "to_label", "ct", "p_gt", "p_lt", "sigval"),
        measures=("whether cells of one type have more or fewer neighbours of another type than when "
                  "labels are shuffled within the image: sigval is 1 for more, -1 for fewer and 0 for "
                  "neither at the chosen cut-off; ct is the count, and p_gt and p_lt the shares of "
                  "shuffles at least as high and at least as low"),
        looks_at=_NEIGHBOURS,
        does_not_measure=("contact, attraction or signalling: in this package 'interaction' means 'is a "
                          "neighbour of'. Nor how strong the pattern is, since sigval is a verdict; nor "
                          "whether it only follows a shared tissue region"),
        assumptions=(
            _LABELS, _SHUFFLE, _GRAPH,
            "each image is tested alone, and p-values are not adjusted for the many pairs tested",
            "a rare type can rarely be shown to avoid another, because few neighbours are expected anyway",
        ),
        missing_row_means=("every ordered pair of labels gets a row in every image, so a missing pair was "
                           "removed from the file. NA means one type is not in that image. A sigval of 0 "
                           "was tested and is not different from chance at the cut-off"),
        tests_everything=True,
        settings_to_record=("method (classic, conditional, patch or interaction)",
                            "the neighbour graph and its size", "group_by", "iter", "p_threshold"),
        citation=("Schapiro D, Jackson HW, Raghuraman S, et al. histoCAT: analysis of cell phenotypes and "
                  "interactions in multiplex image cytometry data. Nature Methods 14(9):873-876 (2017). "
                  "doi:10.1038/nmeth.4391"),
        source="https://github.com/BodenmillerGroup/imcRtools/blob/devel/R/testInteractions.R"),
    MethodSpec(
        name="neighbours_cozi", package="COZIpy", analysis="neighbourhood-analysis",
        roles={"centre": "index_cell_type", "neighbour": "neighbor_cell_type"},
        statistic="zscore", signed=True,
        clear_above=1.96,            # ours: COZI sets no cut-off, and this is the usual two-sided 5% line
        corroborating=("cond_ratio", "n_index_cells", "n_neighbor_cells", "n_index_cells_with_neighbor",
                       "n_index_neighbor_edges"),
        required=("index_cell_type", "neighbor_cell_type", "zscore", "cond_ratio"),
        measures=("how the number of neighbours of one type around cells of another compares with shuffled "
                  "labels, in standard deviations (zscore). Only cells with at least one such neighbour "
                  "enter the average; cond_ratio is the share of cells that have one"),
        looks_at=_NEIGHBOURS,
        does_not_measure=("contact, attraction or signalling. It gives no p-value. zscore does not say how "
                          "many cells take part, which is what cond_ratio is for; nor whether the pattern "
                          "only follows a shared tissue region"),
        assumptions=(
            _LABELS, _SHUFFLE, _GRAPH,
            "all cells in a run belong to one piece of tissue; the table has no image column",
            "scores are compared between samples only when their cell types are about equally common",
        ),
        missing_row_means=("every ordered pair of types in the run gets a row, except types with fewer "
                           "cells than min_cell_count, so a missing pair was not tested. A zscore near "
                           "zero was tested and looks like chance"),
        tests_everything=False,
        settings_to_record=("nbh_def, with n_neighbors or radius", "n_permutations", "fixed_type",
                            "min_cell_count", "normalize_zscore"),
        citation=("Schiller C, Ibarra-Arellano MA, Bestak K, Tanevski J, Schapiro D. Comparison and "
                  "optimization of cellular neighbor preference methods for quantitative tissue analysis. "
                  "Nature Communications 17:3514 (2026). doi:10.1038/s41467-026-71699-z"),
        source="https://github.com/SchapiroLabor/COZIpy/blob/main/src/cozipy/nep_cozi.py"),
)
