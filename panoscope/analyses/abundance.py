"""Differential-abundance methods: which cell types became more or less common.

Column names were read from each package's own documentation or source (``source``).
**Prepared-table convention:** propeller and miloR write one table per contrast, so
``contrast`` is added, and propeller's row names become ``cell_type``. miloR tests
neighbourhoods, not cell types: ``annotateNhoods(..., coldata_col = "cell_type")`` adds
``cell_type`` and ``cell_type_fraction``. scCODA already names both of its keys, so its
own ``Covariate`` and ``Cell Type`` are used as written.

Two things a reader of these rows must know:

- **propeller's sign runs first group minus second**, in the order of the group levels,
  so ``contrast`` must be written in that order.
- **scCODA writes exactly zero for "no credible change"**, so a zero carries no direction
  and anything else is a result.
"""
from panoscope.analyses.spec import MethodSpec

_UPSTREAM_LABELS = "cell-type labels are fixed, were produced upstream, and mean the same in every sample"
_DONORS = "every sample comes from a different donor, because the donor is the replicate"
_REGION = ("each sample shows a comparable region of tissue; if not, the difference may be in what was "
           "cut, not in the biology")

SPECS: tuple[MethodSpec, ...] = (
    MethodSpec(
        name="abundance_propeller", package="speckle propeller", analysis="differential-abundance",
        roles={"ct": "cell_type", "contrast": "contrast"},
        statistic="Tstatistic",                    # PropRatio is never negative, so has no sign
        signed=True, corroborating=("PropRatio", "P.Value"),
        required=("cell_type", "contrast", "PropRatio", "Tstatistic", "P.Value", "FDR"),
        adjusted_p="FDR",
        measures=("whether a cell type's share of each sample differs between two groups: a moderated "
                  "t statistic on transformed proportions, which counts each sample as a replicate, and "
                  "the ratio of the two mean proportions (PropRatio)"),
        looks_at="a cell type's share of each sample",
        does_not_measure=("absolute numbers or density of cells; where the cells are; why a share "
                          "changed; or which type moved first when shares move together"),
        assumptions=(
            _UPSTREAM_LABELS, _REGION,
            f"{_DONORS}, with more than one in each group",
            ("each cell type is tested on its own, though shares must add to one, so one real change "
            "can make others appear"),
        ),
        missing_row_means=("propeller returns a row for every label it is given, so a missing type was "
                           "never found by the clustering, or was removed from the file"),
        tests_everything=True,
        settings_to_record=("transform (logit or asin)", "robust and trend", "samples in each group",
                            "order of the group levels", "covariates, if propeller.ttest was used"),
        citation=("Phipson B, Sim CB, Porrello ER, Hewitt AW, Powell J, Oshlack A. propeller: testing "
                  "for differences in cell type proportions in single cell data. Bioinformatics "
                  "38(20):4720-4726 (2022). doi:10.1093/bioinformatics/btac582"),
        source="https://github.com/bioc/speckle/blob/devel/R/propeller.ttest.R"),
    MethodSpec(
        name="abundance_milo", package="miloR", analysis="differential-abundance",
        roles={"ct": "cell_type", "contrast": "contrast"}, statistic="logFC", signed=True,
        # Nhood is an identifier, kept because several rows share one cell type.
        corroborating=("Nhood", "cell_type_fraction", "logCPM", "PValue"),
        required=("cell_type", "contrast", "Nhood", "logFC", "logCPM", "PValue", "SpatialFDR"),
        adjusted_p="SpatialFDR",
        measures=("the log fold change in the number of cells between conditions within one "
                  "neighbourhood: a small group of cells with similar expression, which may overlap "
                  "others. Each row is a neighbourhood, labelled with its most common cell type"),
        looks_at="the number of cells in small groups with similar expression",
        does_not_measure=("closeness in the tissue: these neighbourhoods are in expression space, and "
                          "'spatial' in SpatialFDR refers to that graph. Nor a whole cell type's change, "
                          "nor absolute numbers of cells"),
        assumptions=(
            _UPSTREAM_LABELS, _REGION,
            f"{_DONORS}, with more than one in each condition",
            "batch was removed from the reduced dimensions, or neighbourhoods may separate by batch",
            ("the label given to a neighbourhood describes most of its cells; cell_type_fraction says "
            "how many"),
        ),
        missing_row_means=("no tested neighbourhood had this type as its most common label. The type may "
                           "still be there, spread among others or in neighbourhoods dropped by "
                           "min.mean, so this is not evidence of no change"),
        tests_everything=False,
        settings_to_record=("k and d of the graph", "prop of cells sampled", "the reduced dimensions",
                            "the design and contrast", "norm.method", "min.mean", "fdr.weighting"),
        citation=("Dann E, Henderson NC, Teichmann SA, Morgan MD, Marioni JC. Differential abundance "
                  "testing on single-cell data using k-nearest neighbor graphs. Nature Biotechnology "
                  "40(2):245-253 (2022). doi:10.1038/s41587-021-01033-z"),
        source="https://github.com/bioc/miloR/blob/devel/man/testNhoods.Rd"),
    MethodSpec(
        name="abundance_sccoda", package="scCODA", analysis="differential-abundance",
        roles={"ct": "Cell Type", "contrast": "Covariate"}, statistic="Final Parameter",
        signed=True, clear_above=0,    # exactly zero means "no credible change", and carries no direction
        # A type can rise against the reference and still fall as a share, when other types rise more.
        ways=("up against the reference type", "down against the reference type"), also="log2-fold change",
        corroborating=("Inclusion probability", "Expected Sample", "log2-fold change", "SD"),
        required=("Covariate", "Cell Type", "Final Parameter", "Inclusion probability",
                  "Expected Sample", "log2-fold change"),
        measures=("the effect of a condition on a cell type's share, relative to a reference cell type "
                  "assumed not to change, from a Bayesian model of all types together. Final Parameter "
                  "is zero when the effect is not credible at the chosen false discovery rate"),
        looks_at="a cell type's share relative to a reference type that is assumed not to change",
        does_not_measure=("absolute numbers of cells; whether the reference type really is stable; where "
                          "the cells are. It gives no p-value"),
        assumptions=(
            _UPSTREAM_LABELS, _REGION,
            ("the reference cell type does not change between conditions; every other effect is relative "
            "to it"),
            _DONORS,
            "the sampling chain converged",
        ),
        missing_row_means=("scCODA returns a row for every cell type and covariate in the model, so a "
                           "missing type was not in the input. The reference type has a row, fixed at "
                           "zero, which is an assumption and not a finding"),
        tests_everything=True,
        fixed_by="the reference cell type, and how it was chosen",
        settings_to_record=("the reference cell type, and how it was chosen", "the formula",
                            "the target false discovery rate", "sampler, chain length and burn-in",
                            "random seed"),
        citation=("Büttner M, Ostner J, Müller CL, Theis FJ, Schubert B. scCODA is a Bayesian model "
                  "for compositional single-cell data analysis. Nature Communications 12:6876 (2021). "
                  "doi:10.1038/s41467-021-27150-6"),
        source="https://github.com/theislab/scCODA/blob/master/sccoda/util/result_classes.py"),
)
