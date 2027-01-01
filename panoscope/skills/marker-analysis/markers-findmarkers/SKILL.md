---
name: markers-findmarkers
description: Read Seurat FindMarkers or FindAllMarkers output comparing a cluster with all other cells.
---
What the numbers mean
- `avg_log2FC` compares a gene's average expression in this cluster with all other cells. Positive means
  higher in the cluster.
- `pct.1` and `pct.2` are the shares of cells, inside and outside the cluster, where it was detected. Read
  them beside the fold change: they show whether many cells carry the gene or a few.
- `p_val` comes from a test over cells, Wilcoxon rank sum by default. `p_val_adj` is adjusted for the number
  of genes in the dataset.

What they do not mean
- Nothing about location. An evenly spread gene and a tightly clustered one can score the same.
- The p-value treats cells as independent. They are not, so it says little about other samples.
- "All other cells" is the comparison. If the rest of the tissue changes, the number changes.
- Not a difference between conditions. The same function can compare conditions; check what was compared.

What it tested
Only genes that passed its filters: detected in enough cells (`min.pct`) and different enough on average
(`logfc.threshold`).

A missing row
Not evidence of absence. Genes can be filtered out before testing, or dropped from the table after it by
`return.thresh` or `only.pos`.

Settings that change the result
`test.use`, `min.pct`, `logfc.threshold`, `return.thresh`, `only.pos`, the assay and layer used, and any
`latent.vars`.

Common misreadings
- Treating a very small p-value as strong evidence of identity. With many cells, almost any difference gets one.
- Reading a large fold change without `pct.1`. It can rest on a small share of the cluster.
- Overlooking bleed. A neighbour's strong marker can be higher here than in the rest of the tissue.
- Treating a table with no negative values as proof that nothing is lower. `only.pos` may have removed them.

Its paper
Hao and colleagues, Nature Biotechnology. doi:10.1038/s41587-023-01767-y
