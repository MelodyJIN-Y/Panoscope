---
name: abundance-milo
description: Read miloR output testing small overlapping groups of similar cells for a change in number between conditions.
---
What the numbers mean
- Each row is a neighbourhood: a small group of cells with similar expression. Neighbourhoods can share cells.
- `logFC` is the log fold change in its number of cells between conditions. The `contrast` column added for
  Panoscope says which condition is on top.
- `logCPM` reflects how many cells the neighbourhood holds on average.
- `SpatialFDR` is the adjusted p-value to use. It allows for neighbourhoods that overlap. Plain `FDR` does not.
- `cell_type` is the most common label in the neighbourhood, and `cell_type_fraction` is its share there.

What they do not mean
- Not places in the tissue. "Neighbourhood" and "Spatial" here refer to similarity of expression. Say this
  whenever you report the result in a spatial study.
- Not a whole cell type's change. One type usually has many neighbourhoods, and they can go different ways.
- Not absolute numbers of cells in the tissue.

What it tested
A sample of neighbourhoods across the data. Very small ones may be left out by `min.mean`.

A missing row
If a cell type has no rows, no tested neighbourhood was mostly that type. The cells may still be there, spread
among others.

Settings that change the result
`k` and `d` of the graph, `prop` of cells sampled, the reduced dimensions and any batch correction, the design,
`norm.method`, `min.mean` and `fdr.weighting`.

Common misreadings
- Counting neighbourhoods as separate findings. They overlap.
- Quoting the strongest neighbourhood as the cell type's result. Give the spread, and how many went each way.
- Trusting the label of a mixed neighbourhood. Read `cell_type_fraction` first.
- Reading a batch effect as a condition effect, if batches separate in the reduced dimensions.

Its paper
Dann and colleagues, Nature Biotechnology, 2022. doi:10.1038/s41587-021-01033-z
