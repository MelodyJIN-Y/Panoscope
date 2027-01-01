---
name: marker-analysis
description: Work out what a cluster is from its marker genes, and which other cell types the measured genes cannot rule out.
---
The question is which cell type, or mixture of types, best explains this cluster's markers. A marker table
gives evidence about identity. It never gives the identity itself.

Settle first
1. Which genes could have been seen? Run `panel_capability` for the genes that would decide it, before you
   weigh anything missing.
2. What did each method compare? Read its method skill. Where transcripts sit and how strongly they are
   expressed are different questions.
3. Were the clusters made over one sample or several? If several, ask whether the markers hold in each.

Read the markers
- Start with the genes that separate this type from its closest relative, not the ones that fit any related
  type. A gene shared by all immune cells does not tell you which immune cell.
- Look for a set of genes that tell one story. One strong gene alone is a lead.
- Programs such as dividing, stress or interferon response describe a state. Look for the type underneath.
- Read what is missing, in two separate lists. Measured and not a marker here argues against a type, unless
  the means show that these cells hold the gene as well as those it marks. Never measured says nothing for or
  against it.

Then rule out
- Two types in one cluster. Markers of two lineages may come from two kinds of cell or from one. Run
  `mixture`; `same_cell` asks whether the genes occur together in single cells.
- Bleed. Transcripts may belong to the cell next door, above all when the odd marker is a strong marker of a
  neighbouring cluster. Run `neighbour_bleed`.
- A related type. Name the closest rival, then run `rival_markers` to find measured genes that separate the
  two.
- An off-panel marker. If the gene that would decide it was not measured, say so and name it. The question
  stays open; do not settle it by default.
- One sample. With several samples, run `replicate_agreement`.

Which test for which doubt
| Doubt | Test |
|---|---|
| Could the deciding gene have been detected? | `panel_capability` |
| Is the signal from the cell next door? | `neighbour_bleed` |
| Are two types mixed? | `mixture`, then `same_cell` |
| Does a related type fit as well? | `rival_markers` |
| Does it hold in every sample? | `replicate_agreement` |

When methods differ
- A spatial method and an average-expression method can disagree and both be right. A gene spread evenly over
  the tissue can be higher in a cluster without being located with it.
- Say what each one measured before you call it a conflict.
- Agreement is not a second proof. They used the same cells.
- A gene missing from one table may never have been tested there. Check that method's missing-row rule.

What this cannot show
- A cell type the panel has no genes to detect.
- That a type is absent from the tissue. It may sit inside another cluster.
- Function, origin or malignancy, from marker genes alone.

How specific to be
Name the broadest type that the measured genes support, then say what stops you going further: "a T cell; the
genes that would separate the subsets were not measured". A cluster can also be a mixture or an artefact. Say
that when the evidence points there.

Wording
Say "the markers fit", "argues against", "was not on the panel". Do not say "is definitely", or "does not
express" for a gene that was never measured. When a gene marks another cluster, say that it is "found in" the
cells of this one, not that they "express" it: it may come from the cell next door. "Few cells" means a quarter
of them at most, "most cells" more than half. When another method marks a cluster with a gene and jazzPanda does
not, name both methods. Panoscope works out how strong the call is; you give the evidence for and against.
