---
name: neighbours-cozi
description: Read COZI output, a score for how one cell type's neighbours compare with shuffled labels, with the share of cells that take part.
---
What the numbers mean
Each row asks about cells of `neighbor_cell_type` around cells of `index_cell_type`.
- `zscore` compares the average number of such neighbours with the average after labels are shuffled, in standard
  deviations. Above zero is more than chance, below zero is fewer. Only index cells with at least one such
  neighbour enter the average.
- `cond_ratio` is the share of index cells that have at least one such neighbour.
- `n_index_cells` and `n_neighbor_cells` count the cells of each type. `n_index_cells_with_neighbor` and
  `n_index_neighbor_edges` count the cells and the links behind the score.

Read the two together
- A high score with a large share: most index cells have more of these neighbours than chance gives.
- A high score with a small share: a few index cells are packed among them, and the rest are not.

What they do not mean
- Not contact, attraction or signalling.
- Not a p-value. The package gives none.
- Not how many cells take part. That is what `cond_ratio` and the counts are for.
- Not the same both ways. The row with the two types swapped is a separate result.
- Not comparable between samples whose cell types differ in how common they are.

Which pairs it tested
Every ordered pair of types in one run, each type with itself included. The table has no image column, so check
that a run was one piece of tissue.

A missing row
Types with fewer cells than `min_cell_count` are left out, so a missing pair was not tested. A score near zero
was tested and looks like chance.

Settings that change the result
`nbh_def` with its `n_neighbors` or `radius`, `n_permutations`, `fixed_type` (a type held still while the others
are shuffled), `min_cell_count` and `normalize_zscore`.

Common misreadings
- Quoting `zscore` without `cond_ratio`.
- Reading a high score as a link between two types that only share a region. Labels are shuffled over all the
  tissue in the run.
- Comparing a run that used `normalize_zscore` with one that did not. The scales differ.

Its paper
Schiller and colleagues, Nature Communications, 2026. doi:10.1038/s41467-026-71699-z
