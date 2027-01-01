---
name: cell-communication
description: Judge a claim that one cell type signals to another through a ligand and receptor.
---
The question is whether this result supports possible signalling. It can never show that signalling happened.

Settle first
1. Were the ligand and receptor both measured? If the receptor has several parts, was each one? If not, stop:
   the pair is untestable. Name the missing gene. Run `panel_capability` for each gene.
2. Is the name a gene at all? Methods write a complex as one name, such as `Tgfbr1_Tgfbr2`. Look up its parts
   before you say it was not on the panel.
3. Are both cell-type labels decided? If not, say the result depends on them.
4. Did the run use positions, and how far did it let a signal travel? Find it in the settings.

Then rule out
- Bleed. The ligand may belong to a cell beside the one it was assigned to. Run `neighbour_bleed` first.
- Distance. Are sender and receiver close enough? Run `within_reach`. Ask whether the ligand is secreted or needs
  contact; if you do not know, make it a literature question.
- Abundance. Could the score reflect only how common these cell types are, or that they sit in one region? Read
  the neighbourhood result for the two types.
- Markers. Could the ligand simply mark one type and the receptor the other? The p-values come from shuffling, so
  such a pair can pass whether or not it signals. No approved test settles this; say that it is open.
- The label. If either label is doubtful, run `label_sensitivity`.
- The mechanism. A database lists pairs that signal somewhere. Whether this one does so in this tissue is a
  literature question.
- The database. A pair missing from the method's database was never tested.

Which test for which doubt
| Doubt | Test |
|---|---|
| Was each partner measured? | `panel_capability` |
| Is the ligand or receptor from the cell next door? | `neighbour_bleed` |
| Are the two types ever close enough? | `within_reach` |
| Does it survive if a doubtful label changes? | `label_sensitivity` |
| Is each partner found in its cell type in every sample? | `replicate_agreement` |

When methods differ
- They start from different databases. A pair that only one method reports may not be in the other's list. Check
  that first.
- They ask different things. One models a strength that falls with distance, one lets pairs compete for the same
  ligand, and one asks whether genes downstream of the receptor are expressed too.
- Their scores are on different scales. Compare the pair, the direction and the cell types, never the numbers.
- Agreement is not a second proof. They used the same cells and labels, and may share a database.

What this cannot show
- That signalling happened. This is RNA. The protein may not be made, may not reach the receiver, or may not be
  active.
- That the receiving cell responded.
- Which of two signals matters more, from their scores.
- That a cell type sends no signals. A targeted panel holds only some ligands and receptors.

Report
Name the ligand, the receptor with all its parts, the sender and the receiver. Say how far the signal was allowed
to travel, which doubts were tested, and what is still open.

Wording
Say "is consistent with signalling" or "both partners are present and close". Never "signals to", "activates" or
"communicates with".
