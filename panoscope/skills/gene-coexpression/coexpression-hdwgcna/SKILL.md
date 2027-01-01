---
name: coexpression-hdwgcna
description: Read hdWGCNA output, which groups genes that rise and fall together across small groups of similar cells.
---
What the numbers mean
hdWGCNA first joins similar cells into metacells, or nearby spots into metaspots, then builds a network of genes
and cuts it into modules. Each row is one module (`hdwgcna_module`), prepared from its table of genes.
- `hub_gene` is the module's gene with the highest `kME`.
- `kME` is the correlation of that gene with the module's summary profile across single cells. It belongs to the
  gene, not to the module.
- `members` lists the genes, and `n_genes` counts them.

What they do not mean
- Not position. Metacells join cells by expression, wherever they sit. Only a run on metaspots uses place.
- Not a test. `kME` is a correlation, and no p-value comes with it here.
- Not proof that the genes share a cell. The network is built on joined cells.
- Not regulation. A hub gene is typical of its module, nothing more.

Which genes it tested
Those selected for the network: the most variable genes, genes found in enough cells, or a list someone wrote. Ask
which. The package warns when there are few, which is likely on a targeted panel.

A missing row
Not evidence that a gene moves alone. Genes that were not selected were never tested. Genes in the `grey` group
belong to no module and are left out here. A group smaller than `minModuleSize` cannot appear, whatever its genes
do.

Settings that change the result
- How genes were selected, and which cell types and samples went in.
- Metacells or metaspots, how many cells each joins, and whether they were made within each cell type and sample.
- `soft_power`, `networkType`, `TOMType`, `minModuleSize`, `mergeCutHeight` and `deepSplit`.
- Which cells `kME` was computed on, and whether the summary profiles were harmonised between samples.

Common misreadings
- Reading a module from a pooled run as a programme inside one cell type.
- Reading module colours as meaningful. They are only names.
- Finding no modules on a small panel and concluding that nothing moves together.

Its paper
Morabito and colleagues, Cell Reports Methods, 2023. doi:10.1016/j.crmeth.2023.100498
