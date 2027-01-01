---
name: coexpression-smoothie
description: Read Smoothie output, which groups genes whose smoothed maps look alike across the tissue.
---
What the numbers mean
Smoothie blurs each gene's map over the tissue, correlates the maps, keeps the correlations above a cut-off and
groups the genes into modules. Each row is one module (`smoothie_module`), prepared from its table of genes.
- `hub_gene` is the module's best connected gene. The other numbers belong to that gene, not to the module.
- `rescaled_weighted_degree` adds up its correlations, rescaled above the cut-off, with every gene it is linked to.
  `weighted_degree` adds up the plain correlations, and `degree` counts the links. All three include genes outside
  the module.
- `margin_score` compares its average link to its own module with its link to the next best one. Near one, it
  clearly belongs. Near zero or below, it fits another module as well or better.
- `members` lists the genes, and `n_genes` counts them.

What they do not mean
- Not that the genes are in the same cells. Blurring blends each cell with those around it, so two cell types that
  sit side by side can share a module.
- Not a p-value. The package gives none for a module.
- Nothing about genes that avoid each other. Only correlations above the cut-off are kept.

Which genes it tested
Those left after the gene filter.

A missing row
Not evidence that a gene moves alone. It may have been filtered out. Genes that joined no other gene are left out
of this table too.

Settings that change the result
`gaussian_sd` (how far the map is blurred), `pcc_cutoff`, `clustering_power`, `grid_based_or_not` with its
`stride`, `min_spots_under_gaussian`, the gene filter and the normalisation.

Common misreadings
- Treating a large `rescaled_weighted_degree` as a strong module. Bigger networks give bigger sums.
- Comparing two runs blurred by different amounts.
- Calling the hub gene a regulator.

Its paper
Holdener and De Vlaminck, Communications Biology, 2026. doi:10.1038/s42003-026-09898-z
