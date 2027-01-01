---
name: communication-spatalk
description: Read SpaTalk output, which scores ligand and receptor pairs in neighbouring cells together with the genes downstream of the receptor.
---
What the numbers mean
Each row is a `ligand`, a `receptor`, a sender type (`celltype_sender`) and a receiver type (`celltype_receiver`).
- `lr_co_exp_num` counts the neighbouring sender and receiver cells with the ligand in one and the receptor in the
  other.
- `lr_co_ratio` is that count as a share of all neighbouring cells of the two types.
- `lr_co_ratio_pvalue` asks how often random pairs of cells, of any type, do as well.
- `score` joins that p-value to how well the receptor connects, in a pathway database, to downstream genes that the
  receiving cells express.

What they do not mean
- Not proof that the receptor switched those genes on. They can be expressed for other reasons.
- Not a probability. The score is built from the p-value, and pairs with larger p-values were already dropped, so
  no listed pair can score low. Compare rows with each other.
- Not long-range signalling. Only near neighbours are looked at.

Which pairs it tested
Pairs with both genes in the data, whose receptor also has a downstream gene there. On a targeted panel this can
remove many receptors, because the genes downstream of them were never measured.

A missing row
Not evidence of absence. A partner or its downstream genes may be off the panel, the two types may have too few
neighbouring cells, or the pair missed the p-value cut.

Settings that change the result
- The pair and pathway databases, and how cell types were assigned: given, or worked out by SpaTalk from a
  single-cell reference.
- `n_neighbor`, `min_pairs`, `min_pairs_ratio`, `per_num`, `pvalue`, `co_exp_ratio` and `max_hop`.

Common misreadings
- Reading a small p-value as signalling between neighbours. The random pairs come from all cells, so a ligand that
  marks the sender type and a receptor that marks the receiver type can pass anyway.
- Reading a high score as strong signalling. Every listed pair has one.
- Taking downstream genes as evidence that this receptor acted. Ask which other signals use the same genes.
- Trusting the sender and receiver when the cell types came from a reference that does not match the tissue.
- Quoting the p-value as if it were adjusted for the many pairs tested.

Its paper
Shao and colleagues, Nature Communications, 2022. doi:10.1038/s41467-022-32111-8
