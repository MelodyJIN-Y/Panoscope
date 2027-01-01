---
name: differential-abundance
description: Judge a claim that a cell type became more or less common between conditions.
---
The question is whether a cell type's numbers differ between conditions, or whether the sampling, the labels or
the arithmetic of shares makes it look that way. The replicate is the donor, never the sample or the cell.

Settle first
1. How many donors are in each condition? Without replicates in each, stop: a difference between two pieces of
   tissue is not a difference between conditions.
2. Is this a share or a count? Most methods work with shares. A share can fall while the number of cells stays
   the same.
3. Which way does the comparison run? Write it out before you read a sign.
4. Is the cell-type label decided, and does it mean the same in every sample?
5. What part of the tissue does each sample show? Ask if nobody has said.

Then rule out
- Another type grew. Shares add up to one, so when one type rises the others fall. Run `shared_total` before you
  call any fall a loss.
- One sample. Run `replicate_driven`. It needs shares for each sample; without them it cannot tell, and the
  doubt stays open.
- The label. If two similar types were split differently between samples, one seems to rise as the other falls.
  Run `label_sensitivity`.
- A different region. One section with more stroma or a lymphoid follicle changes every share. No approved test
  settles this. Ask what was cut, and record it as an open question.
- Lost cells. Some types are harder to segment, or fail quality checks more often. If that differs between
  conditions, it looks like a change in the tissue.

Which test for which doubt
| Doubt | Test |
|---|---|
| Is the fall only another type's rise? | `shared_total` |
| Does one sample cause it? | `replicate_driven` |
| Does it survive if a doubtful label changes? | `label_sensitivity` |
| Could the panel identify this type at all? | `panel_capability` |

When methods differ
- They count different things. One tests each type's share, one tests small groups of similar cells, one models
  all types together against a reference type. Say which before you call it a conflict.
- A change in part of a cell type can show up in small groups and vanish in the total. Both can be right.
- A method with a reference type gives changes relative to that type. Another reference can give another answer.
- Agreement is not a second proof. They used the same cells and samples.

What this cannot show
- Absolute numbers or density, from shares alone. Density needs the area of tissue as well.
- Why numbers changed: growth, death, arrival, or a change of state that moved cells to another label.
- Where in the tissue the change happened.
- That a type is absent, when the panel cannot identify it.

Report
Give the cell type, the direction in words, whether it is a share or a count, how many donors stand behind it,
and which other types moved with it.

Wording
Say "made up a larger share of cells in treated samples". Do not say "expanded", "was recruited" or "was
depleted" unless something other than shares supports it.
