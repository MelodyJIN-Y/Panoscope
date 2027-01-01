---
name: genesets-camera
description: Read limma camera output, a competitive gene-set test that allows for genes in a set moving together.
---
What the numbers mean
- camera asks whether a set's genes rank higher, or lower, for differential expression than all other
  measured genes.
- `Direction` is Up or Down, relative to those other genes.
- `NGenes` is how many of the set's genes were found in the data.
- `PValue` is two-sided. `FDR` adjusts for the number of sets; it is left out if only one set was tested.
- `Correlation` appears only when the correlation between genes was estimated for each set.

What they do not mean
- There is no effect size. A small p-value does not mean a large change.
- It does not name the genes behind the result. To see them, look at the gene-level table.
- Not that the pathway is active, and nothing about location.
- "Down" can mean less raised than the other genes. It does not have to mean lowered.

What it tested
Every set it was given, using the genes that were measured. The other measured genes are the comparison.

A missing row
The set was never given to camera, or was dropped beforehand for having too few measured genes. Neither is
evidence that the program is absent.

Settings that change the result
`inter.gene.cor` (preset by default, or estimated for each set), `use.ranks`, `camera` or the pre-ranked
`cameraPR`, the contrast, the collection and its release, and which genes were kept as background.

Common misreadings
- Ranking programs by p-value and calling the top one the strongest.
- Missing a set whose genes move in both directions. They cancel out.
- Comparing with a run that used a different `inter.gene.cor`. The p-values are not on the same footing.
- Reading the result on a small panel as if the whole transcriptome were the background.

Its paper
Wu and Smyth, Nucleic Acids Research, 2012. doi:10.1093/nar/gks461
