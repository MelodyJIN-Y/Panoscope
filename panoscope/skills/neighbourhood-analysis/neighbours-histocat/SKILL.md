---
name: neighbours-histocat
description: Read histoCAT's neighbour test, as imcRtools writes it, for whether one cell type has more or fewer neighbours of another than shuffled labels give.
---
What the numbers mean
Each row is one image (`group_by`), one cell type (`from_label`) and one neighbour type (`to_label`).
- `sigval` is the verdict: `1` for more such neighbours than shuffled labels give, `-1` for fewer, `0` for no
  difference at the chosen cut-off.
- `ct` is the count behind it. In histoCAT's way of counting it is the average number of `to_label` neighbours,
  taken only over `from_label` cells that have at least one.
- `p_gt` is the share of shuffles with a count at least as high, and `p_lt` at least as low. `p` is the smaller.
- `zscore`, in newer versions, is how far `ct` lies from the shuffled average.

What they do not mean
- Not interaction. The package uses that word for any two neighbours.
- Not strength. Two pairs with the same `sigval` can differ a great deal.
- Not the same both ways. The row with the two types swapped is a separate test.
- Not free of tissue structure. Labels are shuffled over the whole image, so two types that share a region can
  pass for that reason alone.

Which pairs it tested
Every ordered pair of types, in every image.

A missing row
Every pair gets a row. `NA` means one of the types is not in that image, so nothing was tested. `0` means it was
tested and did not differ from chance at the cut-off. Keep the two apart: histoCAT's own clustered heatmap draws
both as zero.
A rare type has few neighbours to begin with, so "fewer than chance" is seldom found for it. A `0` there says
little.

Settings that change the result
- `method`. histoCAT's way is `conditional`, called `histocat` in older versions. The table does not record which
  was used, so ask. `classic`, `patch` and `interaction` give `ct` another meaning.
- The neighbour graph and its size, `group_by`, `iter` and `p_threshold`.

Common misreadings
- Adding up `sigval` over images without saying how many could be tested.
- Treating several images of one patient as several patients.
- Quoting `p` as if it were adjusted for the many pairs tested.
- Reading `zscore` without knowing what share of the cells take part. With histoCAT's way of counting it is the
  score COZI's authors describe; see the `neighbours-cozi` skill.

Its paper
Schapiro and colleagues, Nature Methods, 2017. doi:10.1038/nmeth.4391
