---
name: de-edger
description: Read edgeR topTags output comparing conditions within one cell type.
---
What the numbers mean
- `logFC` is the log2 fold change for the contrast that was fitted. The table does not say which condition is on
  top; the `contrast` column added for Panoscope does.
- `logCPM` is the gene's average abundance over all samples in the model. Low values mean few counts.
- `F` or `LR` is the test statistic. Which one appears depends on the test used.
- `PValue` and `FDR` test whether the fold change is zero, or beyond a set size if `glmTreat` was used.

What they do not mean
- Nothing about location. Counts were summed over a sample's cells first.
- Nothing about single cells, or how many of them changed.
- Not whether the cell-type label is right.

What it tested
Genes kept by the expression filter, usually `filterByExpr`, within this cell type. A gene can be tested in one
cell type and filtered out in another.

A missing row
Not evidence of no change. The gene may have been filtered, or left out because `topTags` returns only its top
rows unless asked for all.

Settings that change the result
The design and contrast, the number of samples in each condition, the filter, the normalisation, the test
(`glmQLFTest`, `glmLRT`, `glmTreat` or `exactTest`), and the `topTags` cuts.

Common misreadings
- A large fold change with a low `logCPM`. A handful of counts can produce it.
- Assuming donors were the replicates. If cells, or several samples of one donor, were counted as replicates, the
  p-values are far too small.
- Reading a significant gene as a large change. With steady replicates, a small one can be significant.
- Trusting normalisation on a small panel without asking. It assumes most genes do not change.

Its paper
Robinson, McCarthy and Smyth, Bioinformatics, 2010. doi:10.1093/bioinformatics/btp616
