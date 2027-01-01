---
name: markers-limma
description: Read limma topTable output when limma was used to find markers of a cluster rather than to compare conditions.
---
What the numbers mean
- `logFC` is the log2 difference for the contrast that was fitted, here one cluster against others.
- `AveExpr` is the gene's average over everything in the model, not in this cluster.
- `t` is a t statistic whose variance borrows strength from the other genes. `P.Value` and `adj.P.Val` follow
  from it.
- `B` is the log-odds that the gene differs. It depends on a prior guess, so use it to rank, not to judge.

What they do not mean
- Nothing about location in the tissue.
- Not what was compared. The table does not name the contrast. One cluster against the average of the others,
  against all other cells, and against each other cluster in turn give different numbers.
- Not a difference between conditions. That is the `de-limma` skill.

What it tested
The genes left after any expression filter applied before the fit.

A missing row
Not evidence of absence. `topTable` returns only its top genes unless asked for all of them, and can also cut
by p-value or fold change. Filtered genes were never tested.

Settings that change the result
The contrast, whether each observation was a cell or a summed sample, `voom` or plain log values, the filter,
the `topTable` cuts, and `trend` and `robust` in `eBayes`.

Common misreadings
- Trusting the p-value without knowing what an observation was. If it was a cell, the p-value says little about
  other samples. If it was a sample, it says more.
- Reading a high `AveExpr` as high in this cluster.
- Mixing up columns: the adjusted p-value is `adj.P.Val`.

Its paper
Ritchie and colleagues, Nucleic Acids Research, 2015. doi:10.1093/nar/gkv007
