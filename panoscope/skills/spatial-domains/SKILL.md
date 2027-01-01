---
name: spatial-domains
description: Judge a claim that the tissue divides into regions, and work out what a region could be called.
---
The question is how the tissue is organised, and whether a region is more than a patch of colour on a map. These
methods always return regions, whatever the tissue looks like. That one was found is not evidence that it is real.

Settle first
1. Who chose the number of regions? A person sets it, directly or through a resolution. It is a choice, not a
   finding.
2. What do the numbers describe? These tables hold counts made after the regions were drawn: how many cells, which
   types, and what share is the most common one. None of them scores the region.
3. Are the cell-type labels behind the composition decided? If not, say the description rests on them.
4. One section or several? If several, find out how they were joined.

Then rule out
- Only one cell type. If nearly every cell in the region is one type, it may be that type under another name. Run
  `domain_or_cell_type`.
- A section or batch. A region found in one section only, or one that stops where the section stops, may be
  technical. Run `replicate_agreement` on the region.
- Poor tissue. Dead areas, folds and out-of-focus fields can come out as regions of their own. No approved test
  settles this. Look at the image, and at how many transcripts the cells there hold.
- Smoothing. These methods pull neighbouring cells towards one label. Thin or scattered structures vanish, and
  edges look cleaner than the tissue is.

Which test for which doubt
| Doubt | Test |
|---|---|
| Is the region only one cell type? | `domain_or_cell_type` |
| Does the region appear in every sample? | `replicate_agreement` |
| Could the panel identify the types you expected there? | `panel_capability` |

When methods differ
- Region numbers mean nothing outside their own run. Match regions by where they lie and which cells they hold.
- A run asked for more regions will split one that another keeps whole. Compare the settings first.
- Edges move from method to method. If the middles agree and the edges do not, say so.
- Agreement is not a second proof. They used the same cells, and all of them favour smooth regions.

How to name a region
Say what is in it and where it lies: "mostly T and B cells, beside the tumour". Use the name of a structure, such as
a follicle or an invasive edge, only when the tissue image or a pathologist supports it. If nothing fits, leave
the number and say why.

What this cannot show
- A true boundary. The line is where a setting put it.
- Why the region formed, or what it does.
- That a structure is absent. A small one is merged into what surrounds it.
- Regions that differ only in genes or cell types the panel cannot see.

Report
Give the cell types in the region, how many cells it holds, where it lies, how the number of regions was chosen,
and in how many samples it appears.

Wording
Say "the method separates an area of mostly B cells". Do not say "the tissue has seven regions" or "the boundary
runs here".
