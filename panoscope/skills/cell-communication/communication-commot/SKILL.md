---
name: communication-commot
description: Read COMMOT output, which places ligand on nearby receptors by optimal transport and averages the signal between cell types.
---
What the numbers mean
COMMOT moves ligand to receptor over the shortest distances it can, up to a limit. Ligands and receptors compete,
so ligand sent to one cell is not sent to another. It stores a matrix for each pair; the preparation script wrote
that matrix as one row per sender (`source`) and receiver (`target`). Both numbers are COMMOT's own.
- `commot_score` is the average signal from cells of the sender type to cells of the receiver type.
- `commot_pvalue` is the share of shuffles whose average was at least as high.

What they do not mean
- Not a probability, and not a response. Nothing in the receiving cells is checked.
- Not a property of the pair alone. Because pairs compete, leaving others out of the run changes this score.
- Not the strength where the signal is. The average is over all cells of both types, so a small active area in a
  large tissue gives a small score.

Which pairs it tested
Pairs in its database with every gene in the data, after any filter. A separate step then averages one pair at a
time by cell type, so only the pairs someone asked for are here.

A missing row
Not evidence of absence. The pair may have lost a partner, or one part of a complex, to the panel or a filter, or
nobody averaged it. Within a listed pair every sender and receiver has a row, so a score of zero means the run
placed no signal between them.

Settings that change the result
- `dis_thr`, how far a signal may travel. It is one limit for every pair, and hard to know.
- The ligand-receptor database and any filter, `heteromeric_rule` (how the parts of a complex are combined),
  `n_permutations`, and how expression was normalised.
- What was shuffled. Shuffling labels is quick, but COMMOT's own documentation says it may overestimate signalling
  between neighbouring clusters. Shuffling positions is the slower alternative.

Common misreadings
- Trusting a small p-value between two types that are neighbours anyway, when only labels were shuffled.
- Calling a complex "not on the panel" because a name such as `Tgfbr1_Tgfbr2` is not a gene.
- Comparing scores between runs with different pairs or distance limits.
- Quoting the distance limit as a finding. A person chose it.

Its paper
Cang and colleagues, Nature Methods, 2023. doi:10.1038/s41592-022-01728-4
