---
name: communication-spatialcellchat
description: Read Spatial CellChat output, which scores ligand and receptor pairs between cell types from expression and distance.
---
What the numbers mean
Each row is a sender type (`source`), a receiver type (`target`), a `ligand` and a `receptor`.
- `prob` is a modelled strength. Every pair of cells gets one from how much of both partners they express and how
  far apart they are. `prob` is the average, or the sum, over the linked cells of the two types.
- `pval` is the share of label shuffles that gave a larger value.
- `interaction_name_2` spells out the parts of a complex. `receptor` may hold a short name for several genes.
- `pathway_name` is the family the pair belongs to. `annotation` says whether the signal is secreted, needs
  contact or comes from the matrix between cells.

What they do not mean
- Not a probability, in spite of its name. A larger `prob` is a stronger modelled link, not a better chance that
  signalling happens.
- Not how many cells take part. The average is over linked cells only, so a few can carry it.
- Not a response. Nothing in the receiving cells is checked.
- Not comparable between runs with other settings or another database.

Which pairs it tested
Pairs in its database whose genes passed its expression filter, between cells within the distance it was given.

A missing row
Not evidence of absence. The table keeps only rows that pass the p-value cut. A pair can also be missing because
a partner is off the panel or not in the database, too few cells express it, the two types are too far apart, or
one of them has too few cells.

Settings that change the result
- The CellChat version. Every version writes the same columns, and the older ones can run without positions. Ask.
- The database and which part of it was used.
- `distance.use`, `interaction.range`, `contact.range`, `contact.dependent` and `scale.distance`.
- `avg.type`, `min.percent`, `min.cells`, `min.cells.sr`, `nboot` and `thresh`.

Common misreadings
- Calling a complex "not on the panel" because its short name is not a gene.
- Reading the table as the list of everything tested. It holds what passed.
- Counting several pairs of one pathway as separate findings. They often share a gene.
- Quoting `pval` as if it were adjusted for the many pairs tested.

Its paper
No paper on Spatial CellChat itself was found. Its authors ask users to cite the paper on the version before it:
Jin and colleagues, Nature Protocols, 2025. doi:10.1038/s41596-024-01045-4
