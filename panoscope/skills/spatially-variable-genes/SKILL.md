---
name: spatially-variable-genes
description: Judge a claim that a gene is patterned in the tissue, and whether the pattern belongs to the gene or to a cell type.
---
The question is whether this gene's expression follows position, and whether that says more than where a cell type
sits. Any marker of a cell type is patterned if the type is. The interesting pattern is the one that is left when
you look inside one type.

Settle first
1. Were all cells analysed together, or one cell type alone? "Patterned across the tissue" and "patterned within T
   cells" are different findings.
2. What is the number, and which way is stronger? One method gives the share of variation that follows position.
   Another gives only a p-value, where smaller is stronger.
3. Is there enough signal? Run `panel_capability`.
4. Where is the gene high? No method here says. Look at the map before you describe a pattern.

Then rule out
- Only where one cell type sits. Run `pattern_within_type`. If the pattern goes, report it as the cell type's.
- Bleed. A strong gene in one type paints a pattern on the cells around it. Run `neighbour_bleed`.
- Too little signal. A sparse gene can miss a real pattern. "No clear pattern" is then not a finding. Run
  `panel_capability`.
- A technical gradient. A fold, a dim field or thin tissue gives many genes the same pattern. No approved test
  settles this. Ask whether the total count per cell follows the same map.
- One section. With several samples, run `replicate_agreement`.

Which test for which doubt
| Doubt | Test |
|---|---|
| Does the pattern remain inside one cell type? | `pattern_within_type` |
| Is the signal from the cell next door? | `neighbour_bleed` |
| Is there enough signal to call a pattern, or its absence? | `panel_capability` |
| Does it hold in every sample? | `replicate_agreement` |

When methods differ
- They ask different things. A gene can be patterned across all cells and flat inside every type, or the other way
  round. Both can be right.
- One ranks genes by how much of the variation is spatial, another by a test. With many cells a faint pattern can
  get a tiny p-value.
- They search for patterns of different sizes. A pattern much finer or broader than the range searched is missed.
- Agreement is not a second proof. They used the same cells.

What this cannot show
- Why the pattern exists, or what the gene does there.
- Which cells carry it, unless one type was tested alone.
- That a gene with no pattern does not matter. A gene can be even across the tissue and still be active.
- A difference between conditions.

Report
Give the gene, what was compared (all cells or one type), how much of the variation follows position if the method
says, where the gene is high according to the map, and whether the pattern remains inside one cell type.

Wording
Say "its expression follows position" or "part of the pattern remains inside T cells". Never "is regulated by
position", "drives the region" or "defines the niche".
