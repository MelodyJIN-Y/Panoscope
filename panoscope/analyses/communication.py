"""Cell-communication methods: which ligand and receptor could link two cell types.

Column names were read from each package's own source (``source``). CellChat and SpaTalk
tables are used as written. **Prepared-table convention:** COMMOT writes no long table.
For each pair it stores two matrices, senders in rows and receivers in columns, in
``adata.uns['commot_cluster-<clustering>-<database>-<ligand>-<receptor>']``. The
preparation script writes one row per matrix cell: ``ligand``, ``receptor``, ``source``,
``target``, ``commot_score`` (from ``communication_matrix``) and ``commot_pvalue`` (from
``communication_pvalue``). Both numbers are COMMOT's own; nothing is counted or computed.

Two things a reader of these rows must know:

- **A complex is several genes.** COMMOT joins their names (``Tgfbr1_Tgfbr2``). CellChat
  gives a short name (``TGFbR1_R2``) and spells out the parts in ``interaction_name_2``
  (``TGFB1 - (TGFBR1+TGFBR2)``), so they are read from there. Each part is its own gene in
  the row, because each must have been measured.
- **Every CellChat version writes the same columns**, and the earlier ones can run without
  positions. So the version is a setting to record.
"""
from panoscope.analyses.spec import MethodSpec

_LABELS = "cell-type labels are fixed and were produced upstream; the result rests on both of them"
_RNA = "RNA for a ligand or receptor stands in for the protein, which was not measured"
_SEGMENTATION = ("segmentation assigned transcripts to the right cells; a ligand that bled in from a "
                 "neighbour makes the wrong cell look like the sender")
_PVALUE = ("the p-value comes from shuffling, so a ligand that marks one type and a receptor that marks "
           "another can pass without signalling; it is not adjusted for the many pairs tested")

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="communication_spatialcellchat", package="Spatial CellChat", analysis="cell-communication",
        roles={"ligand": "ligand", "receptor": "receptor", "source": "source", "target": "target"},
        statistic="prob", signed=False, corroborating=("pval",), p_value="pval",
        pair_in="interaction_name_2", list_sep="+",
        required=("source", "target", "ligand", "receptor", "prob", "pval", "interaction_name",
                  "interaction_name_2", "pathway_name"),
        measures=("a modelled strength of signalling through a ligand and receptor. Each pair of cells "
                  "gets a strength from the expression of both partners and the distance between them; "
                  "prob averages (or sums) it over the linked cells of two types, and pval is the share "
                  "of label shuffles that give a larger value"),
        looks_at="a strength modelled from both partners' expression and the distance between the cells",
        does_not_measure=("that signalling happened: this is RNA, and no response in the receiving cell "
                          "is checked. prob is a strength, not the chance that signalling happens; nor "
                          "does it say how many cells take part"),
        assumptions=(
            _LABELS, _RNA, _SEGMENTATION, _PVALUE,
            "the interaction database suits this species and tissue",
            "one distance limit suits every secreted signal, and another every contact signal",
        ),
        missing_row_means=("not evidence of absence: the pair may not be in the database, a partner may be "
                           "off the panel, or it was removed by the expression, distance or cell-number "
                           "filters, or by the p-value cut (thresh) made when the table is written"),
        tests_everything=False,
        settings_to_record=("which CellChat version wrote the table", "CellChatDB version and subset",
                            "distance.use, interaction.range, contact.range and contact.dependent",
                            "scale.distance", "avg.type", "min.percent, min.cells and min.cells.sr",
                            "nboot", "thresh in subsetCommunication"),
        citation=("Jin S, Plikus MV, Nie Q. CellChat for systematic analysis of cell-cell communication "
                  "from single-cell transcriptomics. Nature Protocols 20(1):180-219 (2025). "
                  "doi:10.1038/s41596-024-01045-4. This describes CellChat v2, and is the paper its "
                  "authors ask users to cite; no paper on Spatial CellChat (v3) itself was found"),
        source="https://github.com/jinworks/SpatialCellChat/blob/main/R/analysis.R"),
    MethodSpec(
        name="communication_commot", package="COMMOT", analysis="cell-communication",
        roles={"ligand": "ligand", "receptor": "receptor", "source": "source", "target": "target"},
        statistic="commot_score", signed=False, corroborating=("commot_pvalue",), p_value="commot_pvalue",
        list_sep="_",
        required=("ligand", "receptor", "source", "target", "commot_score", "commot_pvalue"),
        measures=("the average signal sent from cells of one type to cells of another through a ligand and "
                  "receptor. Optimal transport matches ligand to receptor within a distance limit, with "
                  "all pairs competing; commot_pvalue is the share of shuffles that average at least as "
                  "much"),
        looks_at="the signal sent between two types when all pairs compete for it",
        does_not_measure=("that signalling happened: this is RNA, and no response in the receiving cell is "
                          "checked. Nor a pair on its own: ligands and receptors compete, so the score "
                          "depends on which other pairs were in the run"),
        assumptions=(
            _LABELS, _RNA, _SEGMENTATION, _PVALUE,
            "one distance limit (dis_thr) suits the pair, which is hard to know",
            ("shuffling labels is a fair picture of chance; COMMOT's own documentation says it may "
             "overestimate signalling between neighbouring clusters"),
        ),
        missing_row_means=("not evidence of absence: a pair is removed when a partner, or one part of a "
                           "complex, is not in the data or was filtered out, and only pairs that someone "
                           "summarised by cell type are here. Within a listed pair every sender and "
                           "receiver has a row, so a score of zero means no signal was placed there"),
        tests_everything=False,
        settings_to_record=("ligand-receptor database, version and filter", "dis_thr", "heteromeric_rule",
                            "what was shuffled: labels or positions", "n_permutations", "normalisation"),
        citation=("Cang Z, Zhao Y, Almet AA, et al. Screening cell-cell communication in spatial "
                  "transcriptomics via collective optimal transport. Nature Methods 20(2):218-228 (2023). "
                  "doi:10.1038/s41592-022-01728-4"),
        source="https://github.com/zcang/COMMOT/blob/main/commot/tools/_spatial_communication.py"),
    MethodSpec(
        name="communication_spatalk", package="SpaTalk", analysis="cell-communication",
        roles={"ligand": "ligand", "receptor": "receptor", "source": "celltype_sender",
               "target": "celltype_receiver"},
        statistic="score", signed=False,
        corroborating=("lr_co_exp_num", "lr_co_ratio", "lr_co_ratio_pvalue"), p_value="lr_co_ratio_pvalue",
        required=("ligand", "receptor", "celltype_sender", "celltype_receiver", "lr_co_exp_num",
                  "lr_co_ratio", "lr_co_ratio_pvalue", "score"),
        measures=("support for a ligand and receptor linking neighbouring cells of two types. lr_co_ratio "
                  "is the share of neighbouring pairs where both genes were detected, with a p-value "
                  "against random cells of any type; score joins that p-value to how well the receptor "
                  "connects to expressed downstream genes in a pathway database"),
        looks_at=("how often neighbouring cells carry both genes, and whether genes downstream of the receptor "
                  "are expressed"),
        does_not_measure=("that signalling happened: this is RNA, and a downstream gene being expressed "
                          "does not show that this receptor switched it on. Nor long-range signalling, "
                          "nor a probability"),
        assumptions=(
            "cell types were given, or were assigned by SpaTalk from a single-cell reference that matches",
            _RNA, _SEGMENTATION, _PVALUE,
            "partners sit among each other's nearest cells (n_neighbor)",
            "the pair and pathway databases suit this species and tissue",
        ),
        missing_row_means=("not evidence of absence: a pair is skipped when a partner is off the panel, "
                           "when none of the receptor's downstream genes is on it, or when the two types "
                           "have too few neighbouring cells, and is dropped when its p-value misses the cut"),
        tests_everything=False,
        settings_to_record=("lrpairs and pathways databases", "how cell types were assigned", "n_neighbor",
                            "min_pairs and min_pairs_ratio", "per_num", "pvalue", "co_exp_ratio", "max_hop"),
        citation=("Shao X, Li C, Yang H, et al. Knowledge-graph-based cell-cell communication inference for "
                  "spatially resolved transcriptomic data with SpaTalk. Nature Communications 13:4429 "
                  "(2022). doi:10.1038/s41467-022-32111-8"),
        source="https://github.com/ZJUFanLab/SpaTalk/blob/main/README.md"),
)
