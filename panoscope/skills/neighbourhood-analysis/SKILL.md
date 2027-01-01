---
name: neighbourhood-analysis
description: Judge a claim that two cell types sit next to each other more, or less, than chance would give.
---
The question is whether two cell types are neighbours more often, or less often, than you would expect from how
common each one is and where each one lives. It is about position only. It never shows that the cells touch, or
do anything to each other.

Settle first
1. What counted as a neighbour? The nearest few cells, everything within a distance, and touching outlines give
   different answers. Find it in the method's settings and say it in your answer.
2. Which way does the row run? "B around A" and "A around B" are two results, and one can hold without the
   other.
3. Are both cell-type labels decided? If not, say the result rests on them.
4. One image or several? A method may give a row for each image. Read them one by one before you speak for the
   study.

Then rule out
- Both are simply common there. A type that fills the tissue is everyone's neighbour. Run `chance_adjacency`.
- The same region. Two types that both live in the stroma sit near each other with nothing else linking them.
  Shuffling labels over the whole image cannot see this. `chance_adjacency` compares within small blocks of
  tissue, so run it even when the method's own test passed.
- The label. If one label is doubtful, the two may be one type split in two. Run `label_sensitivity`.
- One image. Count the images where the pair goes the same way, and those where it could not be tested.
- Badly cut cells. When segmentation splits one cell in two, the pieces become neighbours. No approved test
  settles this. Look at the image, and record it as an open question.

Which test for which doubt
| Doubt | Test |
|---|---|
| Neighbours only because both are common, or share a region? | `chance_adjacency` |
| Does it survive if a doubtful label changes? | `label_sensitivity` |
| Could the panel identify both types at all? | `panel_capability` |

When methods differ
- They may average over different cells. One counts every cell of a type; another counts only the cells that
  have such a neighbour. If a few cells are packed among the other type and the rest are far away, the first
  gives a small number and the second a large one. Both are right.
- They may draw neighbours differently. Compare the settings before you call it a conflict.
- One gives a verdict, another a score. "No difference" and a small score can be the same finding.
- Agreement is not a second proof. They used the same cells and the same labels.

What this cannot show
- Contact, attraction or interaction. Some packages call any two neighbours an "interaction". Do not repeat it.
- What either cell does to the other, or which came first.
- Neighbours above or below the section. They were cut away.
- Anything about a type the panel cannot identify.

Report
Name the two types and the direction ("T cells around tumour cells"). Say whether it is more or less than
chance, how a neighbour was defined, what share of the cells take part if the method says so, and in how many
images it held.

Wording
Say "sit next to each other more often than chance would give" or "are seldom neighbours". Never "interact",
"attract", "recruit" or "communicate".
