---
name: domains-banksy
description: Read BANKSY regions, found by clustering cells on their own expression and on the expression around them.
---
What the numbers mean
BANKSY gives each cell a label. Each row here is one label, prepared by counting the cells that carry it.
- `banksy_domain` is BANKSY's own label.
- `composition` lists the cell types in the region, most common first. `n_cells` is how many cells it holds, and
  `share_of_top_type` is the share that are the most common type. These are counts, not BANKSY's.

What they do not mean
- Not a score. BANKSY gives none for a region, and a large region is not a better one.
- Not support for the region. The counts describe it after it was drawn.
- Not a cell type, although the same function can be set to find those.

What it covers
Every cell given to it gets a label.

A missing row
A structure you expected and do not see was merged into another region. That depends on the settings below. It does
not show that the structure is absent.

Settings that change the result
- `lambda` sets how much the surroundings count. On single-cell data a high value finds regions and a low one finds
  cell types. On older Visium spots its authors advise a low value for regions too.
- `k_geom` sets how many neighbours make up the surroundings, and `use_agf` adds how expression changes around the
  cell.
- `npcs`, and the clustering with its resolution or number of groups.
- `smoothLabels`, if it was run. It relabels cells to match their neighbours.
- How samples were scaled and joined.

Common misreadings
- Reading a run that was set to find cell types as a map of regions. Labels such as `clust_M0_lam0.8_k50_res0.6`
  carry the `lambda` that was used. Check it.
- Saying a cell type is absent because `composition` does not list it. Rare types are left out of that list.
- Comparing label numbers between runs. They are arbitrary.
- Treating a clean edge as a sharp one in the tissue. Check whether labels were smoothed.

Its paper
Singhal and colleagues, Nature Genetics, 2024. doi:10.1038/s41588-024-01664-3
