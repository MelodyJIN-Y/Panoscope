---
name: choosing-tests
description: Choose the approved test that best separates competing explanations, predict its result first, and read the outcome honestly.
---
A test is worth running when its result could change what you think. Start from the doubt, not from the list of
tests.

Before you run anything
1. Write down at least two explanations. One must be technical: bleed, two types mixed, one sample, a gene that
   was never measured.
2. For each, say what you would expect to see if it were true.
3. If two explanations predict the same result, that test cannot separate them. Choose another.
4. Ask whether the test can answer here. Does it need positions, single cells, or values for each sample that
   this study lacks?

Which to run first
- `panel_capability`, whenever something is missing. A gene that was never measured ends that line of argument.
- Then the technical doubts, because they can undo everything else. When cells are compared by their state, that
  means `neighbour_bleed`.
- Then the test that separates your two leading explanations.
- A test that can only agree with your favourite is not worth running.

| Doubt | Test |
|---|---|
| Could this have been detected? | `panel_capability` |
| Is the signal from the cell next door? | `neighbour_bleed` |
| Are two cell types in one group? | `mixture` |
| Does this cell type fit the markers as well as any other? | `rival_markers` |
| Do these genes occur in the same cells? | `same_cell` |
| Does it hold across samples? Not for a change between conditions | `replicate_agreement` |
| Does one sample cause it? | `replicate_driven` |
| Do one or two genes carry the set? | `few_genes_drive_it` |
| Do two sets share the same evidence? | `set_overlap` |
| Did the mixture change, not the gene? | `composition_shift` |
| Is a fall only another type's rise? | `shared_total` |
| Closer than expected, given how common both are? | `chance_adjacency` |
| Are sender and receiver close enough? | `within_reach` |
| Does it survive if a doubtful label changes? | `label_sensitivity` |
| Does the pattern remain inside one cell type? | `pattern_within_type` |
| Is the region only one cell type? | `domain_or_cell_type` |

Read the outcome
The outcome is about the doubt, not about the call.
- `supports`: the doubt is real. The result it threatens is weaker.
- `argues_against`: this doubt did not hold up. Other doubts are untouched.
- `cannot_tell`: nothing was learned. Say what was missing. Never count it as a pass.

Look at the test's card as well: how it can mislead, and how often it was right on planted cases. If its error
rates were not measured, say so when you use it.

Be honest about the order
- State your prediction before the result, and keep it when it turns out wrong.
- Do not run test after test until one agrees. If you ran several, report all of them.
- Do not change a test's settings because you disliked the answer.
- A test never changes the method's own numbers. If the two disagree, report both.

When to stop
Stop when every explanation has been tested, or you have said why it cannot be. "Still open, and this would
settle it" is a good ending. Name a missing measurement if that is what it needs.
