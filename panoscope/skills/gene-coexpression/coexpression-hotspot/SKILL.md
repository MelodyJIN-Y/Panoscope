---
name: coexpression-hotspot
description: Read Hotspot output, which finds genes that vary together between neighbouring or similar cells and groups them into modules.
---
What the numbers mean
Hotspot asks whether cells that are alike have similar levels of a gene, then groups genes that behave alike. Each
row is one module (`hotspot_module`), prepared from its table of genes.
- `top_gene` is the module's gene with the highest `Z`. The package does not call it a hub.
- `Z` says how much more alike neighbouring cells are in that gene than a null model expects. `C` is the same
  likeness as a coefficient, from minus one to one. `Pval` and `FDR` come from `Z`.
- `members` lists the genes, and `n_genes` counts them.

What they do not mean
- Not a score or a p-value for the module. All four numbers belong to one gene, on its own.
- Not position, unless position was used. "Neighbouring" can mean close in the tissue, similar in expression, or
  related by lineage. Find out which before you say anything about place.
- Not that the genes are in the same cell. Neighbouring cells of two types can link them.

Which genes it tested
Every gene for `Z`. Only a chosen set, usually those with a clear pattern of their own, was then compared pair by
pair and could join a module.

A missing row
Not evidence that a gene moves alone. It may not have been in the chosen set, or it may have been left unassigned.
Unassigned genes carry module `-1` and are left out here.

Settings that change the result
What likeness was used, `n_neighbors`, `weighted_graph`, the null `model`, how genes were chosen,
`min_gene_threshold`, `core_only` and `fdr_threshold`.

Common misreadings
- Quoting `FDR` as the module's significance.
- Calling a result spatial when the run compared cells by expression.
- Treating `core_only` as harmless. With it on, genes that fit two modules are left out.

Its paper
DeTomaso and Yosef, Cell Systems, 2021. doi:10.1016/j.cels.2021.04.005
