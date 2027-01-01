---
name: domains-graphst
description: Read GraphST regions, found by a graph neural network that draws neighbouring cells together before clustering them.
---
What the numbers mean
GraphST learns a summary in which adjacent cells or spots are close, then clusters it. Each row here is one label,
prepared by counting the cells that carry it.
- `graphst_domain` is GraphST's own label, called `domain` in its output.
- `composition` lists the cell types in the region, most common first. `n_cells` is how many cells it holds, and
  `share_of_top_type` is the share that are the most common type. These are counts, not GraphST's.

What they do not mean
- Not a score. Nothing here says how certain a region is, and a large region is not a better one.
- Not support for the region. The counts describe it after it was drawn.
- Not a finding about how many regions there are. A person gave that number before the run.

What it covers
Every cell given to it gets a label.

A missing row
A structure you expected and do not see was merged into another region. That depends on the settings below. It does
not show that the structure is absent.

Settings that change the result
- `n_clusters`, the number of regions asked for, and the clustering `method`.
- `refinement`, with its `radius`. When it is on, each cell takes the most common label among its nearest
  neighbours. Small or scattered regions, such as a thin layer or a small follicle, can be erased.
- `datatype`, `epochs`, and which genes went in.
- How sections were aligned or joined.

Common misreadings
- Reading smooth regions as evidence that the tissue is smooth. The method and its refinement both favour that.
- Saying a cell type is absent because `composition` does not list it. Rare types are left out of that list.
- Confusing this with GraphST's other uses. It can also map cell types onto spots, which is another result.
- Comparing label numbers between runs. They are arbitrary.

Its paper
Long and colleagues, Nature Communications, 2023. doi:10.1038/s41467-023-36796-3
