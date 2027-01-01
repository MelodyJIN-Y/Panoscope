---
name: genesets-gsea
description: Read fgsea output, which scores whether a set's genes gather at the top or bottom of a ranked gene list.
---
What the numbers mean
- `ES` is the enrichment score: how far the set's genes gather at one end of the ranked list.
- `NES` is that score divided by the average for random sets of the same size. Use it to compare sets of
  different sizes in one run. Positive is the top of the list; negative is the bottom.
- `pval` and `padj` compare the set with random sets of genes. `log2err` is the expected error in the p-value.
- `size` is how many of the set's genes were in the list.
- `leading_edge` holds the genes that produce the score. fgsea calls this column `leadingEdge`.

What they do not mean
- Not how much any gene changed.
- Not that the pathway is active, and nothing about location.
- The sign means nothing until you know how the genes were ranked. The table does not say.

What it tested
Sets whose measured genes fell between `minSize` and `maxSize`, using every gene in the ranked list.

A missing row
Not evidence of absence. The set may have been too small or too large once off-panel genes were removed, or the
table may have been cut to significant or non-overlapping sets. A row with no `NES` could not be scored.

Settings that change the result
The ranking statistic above all. Then the collection and release, `minSize` and `maxSize`, `scoreType`,
`gseaParam`, `eps` and the random seed.

Common misreadings
- Reading a set's score without its leading edge. A few genes near the top can carry it.
- Counting two sets with nearly the same leading edge as two findings.
- Trusting small p-values when the set's genes always move together. Random sets do not, so it can look too good.
- Using it on a list that was already cut to significant genes. It needs the full ranking.

Its papers
fgsea: Korotkevich and colleagues, bioRxiv preprint, 2016. doi:10.1101/060012
The method: Subramanian and colleagues, PNAS, 2005. doi:10.1073/pnas.0506580102
