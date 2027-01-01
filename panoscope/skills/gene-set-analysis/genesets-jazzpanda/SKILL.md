---
name: genesets-jazzpanda
description: Read the jazzPanda gene-set test, which asks whether a set's panel genes follow a cluster in the tissue more than other panel genes do.
---
What the numbers mean
- `test_statistic` is a z-score. It compares the set's selected genes, weighted by how precisely each was
  estimated, with the average of the other panel genes. Larger is more over-represented.
- `p_value` and `p_adj_bh` belong to a one-sided test: only over-representation can be found.
- `geneset_size` is the full set. `genes_tested` lists the ones that were on the panel.
- `genes_selected` are the genes that followed the cluster. They carry the score.
- `gc_corr` is the average correlation between those genes and the cluster.

What they do not mean
- Not that the program is running.
- Not a genome-wide result. The comparison is with the other genes on this panel.
- Not support for the cluster's cell type. The scores come from the same model as the jazzPanda markers.

What it tested
Only the set's genes that were on the panel. Always give that number beside the full size of the set.

A missing row
Not evidence of absence. The file may hold only the top sets for each cluster, so a missing set may have been
scored and left out. Ask how the file was cut.

Settings that change the result
The gene-set collection and its release, how many top sets were kept, the grid used for the spatial model, and
the panel that serves as background.

Common misreadings
- A large score from very few genes. It is still only those genes.
- Comparing scores between clusters as if they were amounts. A larger cluster can score higher.
- Reading a low score as "lower in this cluster". This test cannot show that.
- Counting a jazzPanda marker and a jazzPanda gene set as two pieces of evidence.

Its paper
No publication describing this gene-set test was found, and its columns are not in the public package
documentation. The package is doi:10.18129/B9.bioc.jazzPanda. Say this if you are asked for the source.
