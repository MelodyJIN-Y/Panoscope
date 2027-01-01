---
name: abundance-sccoda
description: Read scCODA output, a Bayesian model of all cell-type shares together, relative to a reference cell type.
---
What the numbers mean
- `Final Parameter` is the effect of the condition on the cell type, relative to the reference type. Exactly zero
  means no credible change at the false discovery rate that was chosen. Otherwise the sign is the direction.
- `Inclusion probability` is how often the model kept this effect while sampling.
- `Expected Sample` is the number of cells the model expects in a sample with this condition.
- `log2-fold change` compares that with a sample without the condition.
- `Covariate` names the condition, such as `Condition[T.treated]`. The level it is compared with is not shown.

What they do not mean
- There is no p-value. Do not turn the inclusion probability into one.
- Not absolute numbers of cells.
- Not proof that the reference type is stable. That was assumed.

What it tested
Every cell type in the input, all in one model, for each covariate.

A missing row
The type was not in the input. The reference type does have a row, fixed at zero. That is an assumption, never a
finding.

Settings that change the result
The reference cell type above all, and whether a person or the software chose it. Then the formula, the target
false discovery rate, the sampler and its chain length, and the random seed.

Common misreadings
- Reading `log2-fold change` where `Final Parameter` is zero. It can still be above or below zero, because other
  types moved. It is not a finding for this type.
- Reading a positive `Final Parameter` as a larger share. It is larger against the reference type. When other types
  rise more, the share still falls, and `log2-fold change` is then below zero.
- Saying "no change" for a zero. It means none was credible with these samples.
- Comparing two runs with different reference types as if they measured the same thing.

Its paper
Büttner and colleagues, Nature Communications, 2021. doi:10.1038/s41467-021-27150-6
