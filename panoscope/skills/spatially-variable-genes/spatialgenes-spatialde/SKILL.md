---
name: spatialgenes-spatialde
description: Read SpatialDE output, which tests whether a gene's expression follows a smooth pattern across the tissue.
---
What the numbers mean
Each row is one gene (`g`).
- `FSV` is the fraction of the gene's variance that a smooth spatial pattern explains. Near one, almost all of it
  follows position.
- `l` is the distance over which the pattern changes, in the units of the coordinates. Small is patchy, large is
  broad.
- `LLR` is how much better the model with a pattern fits than the model without. `pval` and `qval` come from it, and
  `qval` allows for the number of genes.

What they do not mean
- Not where the gene is high, or what the pattern looks like.
- Not a pattern beyond cell types. All cells are analysed together, so a marker follows its cell type.
- Not expression level. A faint gene can have a large `FSV`.
- Not a difference between conditions.

Which genes it tested
Every gene given to it.

A missing row
The gene was filtered out before the run, or removed from the file. A gene with a large `qval` was tested and showed
no clear pattern, which can also mean too little signal.

Settings that change the result
- How counts were made roughly normal, and what was regressed out. Its authors stabilise the counts and remove
  sequencing depth first. Without that step the test is not sound.
- The gene and cell filters, and `kernel_space` (the distances searched).

Common misreadings
- Ranking genes by `qval` alone. With many cells, faint patterns get tiny values. Read `FSV` beside it.
- Reading `l` as a biological distance without checking the units, or whether it sits at the end of the range
  searched.
- Running several sections together. Distances between sections mean nothing.

Its paper
Svensson and colleagues, Nature Methods, 2018. doi:10.1038/nmeth.4636
