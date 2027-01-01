---
name: spatialgenes-nnsvg
description: Read nnSVG output, which ranks genes by how well a spatial model fits their expression compared with one that ignores position.
---
What the numbers mean
Each row is one gene (`gene_name`).
- `prop_sv` is the spatial share of the variance the model fits. Its authors call it the effect size.
- `LR_stat` is how much better the spatial model fits than one without position. `rank` orders the genes by it, with
  `1` the strongest. `pval` and `padj` come from it, and `padj` allows for the number of genes.
- `mean` is average expression. `spcov` is the size of the spatial variation set against that average.

What they do not mean
- Not where the gene is high, or what the pattern looks like.
- Not a pattern beyond cell types, unless cell type or region was given as a covariate (`X`). With one, the question
  becomes "is there a pattern within those groups?".
- Not a difference between conditions.

Which genes it tested
Every gene given to it.

A missing row
The gene was filtered out before the run, or removed from the file. The package's `filter_genes` drops mitochondrial
genes and genes with low counts. A gene with a large `padj` was tested and showed no clear pattern, which can also
mean too little signal.

Settings that change the result
`assay_name` (log counts or residuals), the covariates in `X`, `n_neighbors`, and the `filter_genes` settings. It is
made for one section. With several, it is run on each and the ranks are averaged, so ask how that was done.

Common misreadings
- Mixing up the two orders. `rank` follows `LR_stat`, not `prop_sv`, so the top gene may not have the largest effect.
- Leaving `filter_genes` at its defaults on a targeted panel. They were chosen for spot data, and can remove genes
  that matter.
- Forgetting to ask about `X`. The table does not show whether covariates were used.

Its paper
Weber and colleagues, Nature Communications, 2023. doi:10.1038/s41467-023-39748-z
