---
name: gene-set-analysis
description: Judge which biological programs a cluster's genes point to, and what a gene-set score on a limited panel can support.
---
The question is whether this cluster's genes point to a known program, and how much of that program was
measured. There is no single right answer: a cluster can show several programs, or none.

Settle first
1. How many of the set's genes were measured? Run `panel_capability`. If too few were, the set is untestable.
   That is different from not enriched.
2. Which genes carry the score? Name them. If the method does not list them, say so.
3. Is the cluster's cell type decided? If not, say the reading depends on it.
4. What was the background? On a targeted panel it is the panel, which was chosen with a question in mind.

Then rule out
- A few genes. One or two strong genes can carry a whole set. Run `few_genes_drive_it`. If they do, talk about
  the genes, not the program.
- Overlap. Two sets that share genes are not two findings. Run `set_overlap`, then report them together.
- The cell type again. A T cell cluster will score for T cell sets. Ask what the set adds to the label.
  `same_cell` asks whether the driving genes occur in the same cells or in different ones.
- Neighbours. An immune program in an epithelial cluster may be immune cells close by. Look at which genes
  drive it, and whether they are markers of a neighbour.
- The same everywhere. A program found in most clusters says little about this one.

Which test for which doubt
| Doubt | Test |
|---|---|
| Were enough of its genes measured? | `panel_capability` |
| Do one or two genes carry it? | `few_genes_drive_it` |
| Do two sets rest on the same genes? | `set_overlap` |
| Do the driving genes occur in the same cells? | `same_cell` |

When methods differ
- They ask different questions. One asks whether the set's genes follow the cluster in the tissue, another
  whether they rank high in a list, another whether they rank higher than the remaining genes.
- Direction matters. A test that looks only for enrichment cannot report a program that is lower.
- Compare the driving genes before the scores. Scores from different methods are on different scales.
- Check that both used the same collection and release. A set can change its genes between releases.

What this cannot show
- That a pathway is active. This is RNA for some of its genes, not protein, signalling or flux.
- Anything genome-wide, when only a panel was measured.
- Whether the cell-type label is right. Tension with the label is worth raising; a match does not support it.

Report
For each program give the set's name, how many of its genes were measured, the genes that drive it, and what
it might mean here, marked as a direction. Say which sets could not be tested.

Wording
Say "genes of this program are over-represented among those measured here". Do not say "the pathway is
activated" or "is driving". A set's name is a label given by the people who made the collection; read the genes.
