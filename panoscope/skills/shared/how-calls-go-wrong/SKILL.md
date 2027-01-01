---
name: how-calls-go-wrong
description: Look for the common ways a conclusion about spatial data turns out wrong, and turn each into an objection that can be tested.
---
You are looking for the strongest honest reason the call could be wrong. Go through this list. Raise only what the
evidence in front of you supports.

The signal is not what it seems
- Bleed. A supporting gene is a strong marker of a cluster that sits right beside this one. Test:
  `neighbour_bleed`.
- Mixed cells. Markers of two lineages are both here. It may be two types, or poorly separated cells. Test:
  `mixture`.
- Few genes. The whole call rests on one or two of them. Ask what is left without the strongest. For a gene set,
  test: `few_genes_drive_it`.
- Shared genes. The evidence would fit a related type equally well. Test: `rival_markers`.
- A program, not a type. The genes describe dividing, stress or interferon response, which many types can show.

Something missing was misread
- A gene that was never measured is used as evidence against a type. Test: `panel_capability`.
- The reverse: a gene that was measured and not found is passed over in silence. That one does count.
- A gene is missing from a table that never tested it, and is called unchanged.

The sample explains it
- One sample carries the result. Test: `replicate_driven`.
- Samples disagree, and only the pooled number is shown. Test: `replicate_agreement`, but not for a change
  between conditions.
- Condition and batch cannot be separated.
- The balance of cell types changed, so an average moved though no cell did. Test: `composition_shift`.

The conclusion outruns the analysis
- The words claim more than this kind of analysis can show. RNA becomes protein, nearness becomes contact, a gene
  set becomes an active pathway, a difference becomes a cause.
- Two methods that agree are counted as two proofs, though they used the same cells.
- Reference lists or papers are treated as if they confirmed this measurement. They can suggest a question. Only
  the measurement answers it.
- A paper from another tissue, species or assay is used as if it were from this one.

It rests on something shaky
- The result depends on another call that is undecided or in doubt. Test: `label_sensitivity`.
- A test came back `cannot_tell` and was treated as a pass.
- An explanation was dropped without being tested or answered.

What this list cannot see
Two problems have no approved test here: a cluster whose cells do not sit together, and a cluster that is really a
region of tissue. If you suspect either, say a person should look at the map.

Making an objection
Each one needs four things:
1. what could be wrong, in one sentence;
2. the evidence for it, by its ID;
3. how it could be settled: a test from the list, or what is missing;
4. what would make you withdraw it.

Put the one that matters most first. Do not repeat a doubt that was tested and answered. Do not pad the list. If
the call holds up, say "no material objection". That is a useful result.
