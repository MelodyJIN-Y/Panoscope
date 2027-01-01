---
name: de-limma
description: Read limma topTable output comparing conditions within one cell type.
---
What the numbers mean
- `logFC` is the log2 fold change for the contrast that was fitted. The `contrast` column added for Panoscope
  says which condition is on top.
- `AveExpr` is the gene's average log expression over all samples in the model.
- `t` is a t statistic whose variance borrows strength from the other genes. That helps when samples are few; it
  does not replace them.
- `P.Value` and `adj.P.Val` test whether the difference is zero.
- `B` is the log-odds that the gene differs. Use it to rank.

What they do not mean
- Nothing about location, and nothing about single cells when counts were summed.
- Not a cluster marker. If the comparison was one cluster against the rest, use the `markers-limma` skill.
- Not whether the cell-type label is right.

What it tested
The genes left after the expression filter, within this cell type.

A missing row
Not evidence of no change. `topTable` returns only its top genes unless asked for all, can cut by p-value or fold
change, and never sees filtered genes.

Settings that change the result
The design and contrast, the number of samples in each condition, `voom` or plain log values, the filter, any
blocking for donor or `duplicateCorrelation`, and `trend` and `robust` in `eBayes`.

Common misreadings
- Paired samples analysed as unpaired, or the reverse. Ask whether donors appear in both conditions.
- Low-count genes on plain log values. Without `voom` or a trend, their variance can be misjudged.
- An `F` column instead of `t`. Several contrasts were tested together, so there is no single direction.
- Mixing up columns: the adjusted p-value is `adj.P.Val`.

Its paper
Ritchie and colleagues, Nucleic Acids Research, 2015. doi:10.1093/nar/gkv007
