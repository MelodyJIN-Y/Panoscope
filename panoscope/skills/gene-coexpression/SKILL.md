---
name: gene-coexpression
description: Judge a claim that a group of genes rises and falls together, and what could explain it.
---
The question is whether these genes move together, and if they do, why. The most common reason is that the same
cell type expresses them. Moving together is a pattern in the data. It is never regulation, and never a cause.

Settle first
1. Together across what? Genes can rise together across single cells, across averaged groups of cells, or across
   places in the tissue. Each method means one of these. Say which.
2. Which cells went in? If several cell types were pooled, expect modules that are cell types.
3. Which genes could enter? A targeted panel is chosen by hand, often as sets of markers, so markers of one type
   group together by design.
4. What does the number belong to? In these tables it belongs to one gene, the hub or top gene. It does not score
   the module.

Then rule out
- Cell types that differ. Genes of one type look linked whenever types are pooled. Run `same_cell`, which
  compares cells within each cluster.
- Bleed. Transcripts from touching cells of another type link genes that no single cell expresses together. Run
  `neighbour_bleed` on the genes that look out of place.
- A few genes. One or two strong genes can hold a module together. Run `few_genes_drive_it`.
- Cells that simply hold more RNA. They have more of every gene. Ask how expression was normalised. No approved
  test settles this.
- One sample. If samples were pooled, a module can be a difference between them. Ask how they were joined.

Which test for which doubt
| Doubt | Test |
|---|---|
| Are the genes in the same cells, once cell type is allowed for? | `same_cell` |
| Is a gene here only because of the cell next door? | `neighbour_bleed` |
| Do one or two genes carry the module? | `few_genes_drive_it` |
| Could a gene you expected have been detected? | `panel_capability` |

When methods differ
- Together in space is not together in a cell. A method that smooths over the tissue, or compares neighbours, can
  join genes from two cell types that sit side by side. A method built on cells would not.
- Module numbers and colours are arbitrary. Match modules by the genes they share.
- Settings decide how many modules there are. More modules is not more biology.
- Agreement is not a second proof. They used the same cells.

What this cannot show
- Regulation, a cause, or a shared regulator.
- That the hub gene controls the others. "Hub" means the most connected gene in this network, nothing more.
- Anything about genes that were not measured, or were filtered out before the run.
- How active the module is in a cell type. These tables hold no score for that.

Report
List the genes that carry the module and say what they were compared across, which cells went in, and which
doubts were tested. If you name the module, describe its genes ("mostly collagen genes"). A name that claims a
function needs the gene-set result or papers behind it.

Wording
Say "rise and fall together" or "are high in the same places". Never "regulates", "drives", "controls" or
"co-regulated".
