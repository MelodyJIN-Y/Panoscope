---
name: study-review
description: Look across all clusters and analyses of a study for results that do not fit together, and say which a person should review first.
---
Each result can look fine alone and still not fit with the others. You look at them together. You change
nothing. You point.

Go through every cluster, including those that look settled, and ask:

Do the labels fit together?
- Two clusters with the same identity. Are they two states, one type split in two, or one wrong label?
- One marker used for a type in one cluster and explained away in another.
- Similar evidence that led to different labels, or different evidence that led to the same one.
- Labels at different levels: one cluster called "T cell" beside another with a detailed subset. Does the evidence
  explain the difference?

Does the tissue make sense?
- Which main cell types should this tissue contain? For any that are missing, run `panel_capability` first. If the
  panel could not detect the type, say that instead of "missing".
- If it could be detected, look for it inside an ambiguous cluster.
- Does one type take up far more of the tissue than expected? Ask whether several clusters are the same thing.

Does a signal follow the neighbours?
- The same gene appears in clusters that sit side by side. Suspect bleed and propose `neighbour_bleed`.
- The same program appears in most clusters. It says more about the tissue or the panel than about any one.

Do the analyses agree with each other?
- A program that does not suit the cluster's label is a tension to raise, not a correction.
- Expression and abundance that both changed for one type. Could a shifted mixture explain both? Propose
  `composition_shift`.
- Two methods on one question. Say why they could differ before you call it a conflict.
- With several samples, does one sample appear behind many of the results?

What rests on what?
Results depend on calls. If a cell-type label is wrong, every result that used it is in doubt: expression changes,
abundance, neighbours, communication. Find the doubtful calls that carry the most weight.

Raising a flag
Each flag names the clusters, cites evidence from every one of them, says what kind of problem it is, and
suggests one action. If you cannot cite evidence from a cluster, do not name it.

The review order
End with the order in which a person should look, with a reason for each:
1. doubtful calls that many other results depend on;
2. direct conflicts between results;
3. open questions that an approved test could answer now;
4. everything else that is still undecided.

If nothing conflicts, say so. Do not invent a flag to seem useful. If you could not look at part of the study, say
which part.
