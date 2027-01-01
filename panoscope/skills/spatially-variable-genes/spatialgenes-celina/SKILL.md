---
name: spatialgenes-celina
description: Read Celina output, a p-value for whether a gene varies across the tissue within one cell type.
---
What the numbers mean
Each row is one `gene` tested in one `cell_type`, prepared by stacking Celina's tables for each type.
- `celina_pvalue` is Celina's own p-value. Smaller is stronger. It combines tests for several shapes of pattern, or
  is a single test if the approximate version was run.
- Other cell types' share of the expression was removed first, so the pattern is about this type.

What they do not mean
- Not how large the pattern is. A p-value is all it gives. Do not turn it into a strength.
- Not adjusted. Many genes were tested, and this number does not allow for that.
- Not where the gene is high, or in which direction it changes.
- Not specific to this type. The same gene can be patterned inside several.

Which genes it tested
A different set for each cell type. The gene must be in the single-cell reference it was given, be expressed enough,
and not be mainly a gene of another type. Mitochondrial genes are dropped.

A missing row
Not evidence of no pattern. The gene may never have been tested in this cell type. Ask for the list of genes that
were.

Settings that change the result
The cell types tested, the labels or proportions and how they were made, the single-cell reference, the expression
`threshold`, `approximation`, and any covariates.

Common misreadings
- Sorting the table with the largest number first. That puts the weakest genes on top.
- Reading one gene's rows without its `cell_type`. Read one cell type at a time.
- Trusting the split between types on spot data. The proportions are estimates, and its authors found it less able to
  detect genes with estimated proportions than with true ones.
- Assuming neighbouring cells cannot matter. Bleed from another type can still make a pattern inside this one.

Its paper
Shang and colleagues, Nature Communications, 2025. doi:10.1038/s41467-025-56280-4
