---
name: differential-expression
description: Judge a claim that a gene's expression changed between conditions within one cell type.
---
The question is whether a gene differs between conditions inside one cell type, or whether something else makes
it look that way. The replicate is the donor, never the sample or the cell.

Settle first
1. How many donors are in each condition? Without replicates in each, stop: the data cannot show a condition
   effect. Say what was seen in these samples and no more.
2. Which way does the comparison run? Write it out: "treated compared with control". A sign means nothing
   without it.
3. Was the gene measured and tested in this cell type? Run `panel_capability`, then check the method's
   missing-row rule.
4. Is the cell-type label decided? If not, say the result depends on it.
5. Were donors, samples or cells the unit of the test? The method skill says how to tell, and why it matters.

Then rule out, in this order
- Bleed. If a neighbour changed, its transcripts can leak into these cells and look like a change here. Run
  `neighbour_bleed` first, above all when the gene is a strong marker of another type.
- One sample. Run `replicate_driven`. It needs values for each sample; without them it cannot tell, and
  the doubt stays open.
- A shifted mixture. If the cell type contains two subtypes and their balance changed, the average moves
  though no cell changed. Run `composition_shift`.
- Batch. If all of one condition was run together, condition and batch cannot be separated. No test repairs
  that. Say it plainly.
- The label. Run `label_sensitivity` when the boundary with a related type is in doubt.

Which test for which doubt
| Doubt | Test |
|---|---|
| Could this gene have been detected? | `panel_capability` |
| Is it the neighbour's signal? | `neighbour_bleed` |
| Does one sample cause it? | `replicate_driven` |
| Did the mixture change, not the gene? | `composition_shift` |
| Does it survive if a doubtful label changes? | `label_sensitivity` |

When methods differ
- edgeR, limma and DESeq2 usually ask the same question of the same counts, so a difference is often in the
  settings: the filter, the design, or shrinkage of the fold change. Compare those first.
- Opposite signs often mean opposite comparisons. Check the direction of both.
- A gene absent from one table may have been filtered there.
- Agreement is not a second proof. They used the same samples.

What this cannot show
- An effect of the condition when there are no replicates, or when it is tied to batch.
- Cause. A change that follows treatment may be a response to another cell's change.
- Protein, or activity of a pathway.
- "No change", from a gene that was filtered out or barely detected.

Report
Give the gene, the cell type, the direction in words, how many donors stand behind it, and which doubts were
tested. A gene that was tested and did not differ is worth reporting when it was expected to.

Wording
Say "higher in treated than control, in these samples". Do not say "treatment induces" or "is upregulated by".
