---
name: abundance-propeller
description: Read propeller (speckle) output testing whether a cell type's share of cells differs between groups.
---
What the numbers mean
- `PropMean` columns give the average share of the cell type in each group.
- `PropRatio` is the first group's average share divided by the second's. Above one, the first is larger.
- `Tstatistic` tests that difference on transformed shares. It counts every sample it is given as a replicate, so
  each must come from a different donor. Positive means a larger share in the first group.
- `BaselineProp` is the share over all cells together, so samples with more cells weigh more.
- `P.Value` and `FDR` follow from the test.

What they do not mean
- Not numbers of cells or density. Only shares.
- Not which type changed first. Shares move together.
- Nothing about where the cells are.

What it tested
Every label it was given, each one on its own.

A missing row
The type was never found by the clustering, or was removed from the file. propeller does not filter types.

Settings that change the result
The transform (`logit` or `asin`), `robust` and `trend`, the number of samples in each group, the order of the
groups, and any covariates added through `propeller.ttest`.

Common misreadings
- Reading the sign the wrong way round. propeller takes the first group minus the second, and by default groups
  are in alphabetical order, so "control" can come before "treated". Check it against the `PropMean` columns.
- A large ratio for a rare type. A few cells can produce it.
- Counting a rise in one type and a fall in another as two findings. They may be one.
- An `Fstatistic` column. That means more than two groups, so there is no direction, and Panoscope does not read
  that table.

Its paper
Phipson and colleagues, Bioinformatics, 2022. doi:10.1093/bioinformatics/btac582
