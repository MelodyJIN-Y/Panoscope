---
name: de-deseq2
description: Read DESeq2 results output comparing conditions within one cell type.
---
What the numbers mean
- `log2FoldChange` is the log2 fold change for the contrast. The `contrast` column added for Panoscope says which
  condition is on top.
- `baseMean` is the gene's average normalised count over all samples. Low values mean little data.
- `lfcSE` is the standard error of the fold change. Read the two together.
- `stat` is the test statistic. It is missing after some kinds of shrinkage.
- `pvalue` and `padj` test whether the fold change is zero, or beyond `lfcThreshold` if one was set.

What they do not mean
- Nothing about location, and nothing about single cells when counts were summed.
- Not whether the cell-type label is right.

What it tested
Every gene given to it. It then sets some values to NA rather than deleting the row.

A missing row
The gene was filtered out before the fit, or dropped afterwards. Neither shows that it did not change.

NA in a row means something different each time
- `padj` only: the gene had too few counts to be worth adjusting. Not tested well, not "unchanged".
- `pvalue` and `padj`: one sample had an extreme count. Look at that sample.
- Everything: the gene had no counts in this cell type.

Settings that change the result
The design and contrast, the number of samples in each condition, whether `lfcShrink` was used and which type,
`independentFiltering` and `alpha`, `cooksCutoff`, `lfcThreshold`, and Wald or likelihood ratio test.

Common misreadings
- Comparing shrunken fold changes with unshrunken ones from another method. Shrinkage pulls noisy genes to zero.
- Reading the fold change as what a likelihood ratio test tested. That test may cover several terms at once.
- Trusting size factors on a small panel without asking. They assume most genes do not change.

Its paper
Love, Huber and Anders, Genome Biology, 2014. doi:10.1186/s13059-014-0550-8
