---
name: markers-jazzpanda
description: Read jazzPanda marker output, which scores whether a gene's transcripts sit where a cluster's cells sit.
---
What the numbers mean
jazzPanda lays a grid over the tissue. For each gene it counts transcripts in every tile, and for each cluster
it counts cells. A gene marks a cluster when the two rise together across the tiles.
- `glm_coef` is how steeply the gene's counts rise with the cluster's cells. Larger is a stronger link.
- `pearson` is the correlation between the gene and its own cluster: how closely the two patterns match.
- `max_gc_corr` is the gene's best correlation with any cluster. If it is larger than `pearson`, the gene
  follows another cluster more closely than the one it was given to.
- `max_gg_corr` is its best correlation with any other gene. Near one, its pattern is not its own.
- `top_cluster` is the one cluster it was given to. `NoSig` means tested, and a marker of nothing.

What they do not mean
- Not fold change or expression level. A faint gene in the right places can score well.
- Not cell identity.
- Not comparable across clusters as strength of identity: larger clusters tend to give larger coefficients.

What it tested
Every gene given to it, one row each, against all clusters at once. Each gene goes to at most one cluster.

A missing row
The gene was not analysed. A gene that was tested and marks nothing has a row with `NoSig` and a coefficient
of zero. A gene given to another cluster was tested here too and fitted better there. That does argue against
it as this cluster's marker, but it does not show the gene is absent from these cells.

Settings that change the result
The tile grid (`bin_type`, `bin_param`), the coefficient cut-off, whether negative-control probes were
included as background, and which samples were in the model.

Common misreadings
- Quoting a gene's coefficient for a cluster other than its own. It was never reported for that cluster.
- Reading a zero on a `NoSig` row as "no expression".
- Treating the tile size as a display choice. It is part of the result.
- Expecting a shared marker to appear under two clusters. This table can only show one.

Its paper
Jin and colleagues, bioRxiv preprint, 2026. doi:10.64898/2026.02.13.705867
