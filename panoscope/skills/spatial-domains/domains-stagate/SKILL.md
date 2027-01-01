---
name: domains-stagate
description: Read STAGATE regions, found by clustering a summary that a neural network learns from each cell and its neighbours.
---
What the numbers mean
STAGATE itself writes a summary of each cell or spot. A separate clustering step turns those into labels. Each row
here is one label, prepared by counting the cells that carry it.
- `stagate_domain` is the label from that clustering.
- `composition` lists the cell types in the region, most common first. `n_cells` is how many cells it holds, and
  `share_of_top_type` is the share that are the most common type. These are counts, not STAGATE's.

What they do not mean
- Not a score. Nothing here says how certain a region is, and a large region is not a better one.
- Not support for the region. The counts describe it after it was drawn.
- Not a finding about how many regions there are. A person chose that number for the clustering.

What it covers
Every cell given to it gets a label.

A missing row
A structure you expected and do not see was merged into another region. That depends on the settings below. It does
not show that the structure is absent.

Settings that change the result
- `rad_cutoff` or `k_cutoff`, which decide who counts as a neighbour. They must suit the spacing of cells.
- The clustering method and the number of groups.
- Which genes went in, `hidden_dims` and `n_epochs`.
- How sections were joined. A neighbour in another section counts the same as one in this section, which its authors
  call a limitation.

Common misreadings
- Crediting STAGATE with the number of regions, or with edges that the clustering step drew.
- Expecting it to do as well on an imaging panel as in its paper. It was developed mainly on sequencing-based data
  and tried on one imaging dataset.
- Assuming the module that uses cell types was on. The PyTorch version does not have it.
- Saying a cell type is absent because `composition` does not list it. Rare types are left out of that list.
- Comparing label numbers between runs. They are arbitrary.

Its paper
Dong and Zhang, Nature Communications, 2022. doi:10.1038/s41467-022-29439-6
