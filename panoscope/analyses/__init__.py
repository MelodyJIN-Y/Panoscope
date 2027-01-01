"""The nine analyses and every declared method. One line per method file."""

from __future__ import annotations

from importlib import import_module

import pandas as pd

from panoscope.analyses.spec import Analysis, MethodSpec, NotThisMethod, Rival, Row, read, recognises

__all__ = ["ANALYSES", "SPECS", "Analysis", "MethodSpec", "NotThisMethod", "Rival", "Row",
           "methods_for", "read", "recognise", "recognises"]


def _r(id: str, text: str, technical: bool, test: str = "", literature: bool = False) -> Rival:
    return Rival(id, text, technical, test, literature)


_BLEED = _r("bleed", "the signal comes from neighbouring cells of another type", True, "neighbour_bleed")

ANALYSES: dict[str, Analysis] = {a.id: a for a in (
    Analysis("marker-analysis", "What is this cluster?", "markers", "Cell Type Investigator",
             "gene", "a cluster", True,
             (_r("mixture", "two cell types are mixed in this cluster", True, "mixture"), _BLEED,
              _r("rival", "a related cell type fits the measured markers as well", False, "rival_markers"),
              _r("off_panel", "the marker that would decide it was not measured, or marks no cluster here", True, "panel_capability")),
             "cell types the panel cannot detect"),
    Analysis("gene-set-analysis", "Which programs are active?", "genesets", "Program Investigator",
             "gene_set", "a program in a cluster", False,
             (_r("few_genes", "one or two genes drive the whole set", True, "few_genes_drive_it"),
              _r("overlap", "another enriched set rests on the same genes", True, "set_overlap"),
              _r("restates_type", "it only restates the cell type", False, "same_cell")),
             "programs with too few genes on the panel, or the activity of the pathway itself",
             depends_on=("marker-analysis",)),
    Analysis("differential-expression", "What changed between conditions?", "de", "Expression Change Investigator",
             "gene_in_type", "a gene change in one cell type", False,
             (_r("one_sample", "one sample drives the change", True, "replicate_driven"),
              _r("mixture_shift", "the mixture of cells changed, not the gene", True, "composition_shift"),
              _BLEED,
              _r("batch", "condition and batch cannot be told apart", True)),
             "a condition effect without replicates in each condition",
             needs_conditions=True, depends_on=("marker-analysis",)),
    Analysis("differential-abundance", "Which cell types became more or less common?", "abundance",
             "Abundance Investigator", "type_change", "a cell type between conditions", False,
             (_r("shared_total", "another type grew, so this one shrank as a share", True, "shared_total"),
              _r("one_sample", "one sample drives the change", True, "replicate_driven"),
              _r("labels", "it depends on a doubtful label", True, "label_sensitivity"),
              _r("region", "a different region of tissue was sampled", True)),
             "absolute numbers, from proportions alone",
             needs_conditions=True, fewest_donors=3, depends_on=("marker-analysis",)),
    Analysis("neighbourhood-analysis", "Which cell types sit together?", "neighbours",
             "Neighbourhood Investigator", "adjacency", "a pair of cell types", False,
             (_r("chance", "both are simply common there", True, "chance_adjacency"),
              _r("region", "both follow the same tissue region", False, "chance_adjacency"),
              _r("labels", "it depends on a doubtful label", True, "label_sensitivity")),
             "contact, attraction or interaction", depends_on=("marker-analysis",)),
    Analysis("cell-communication", "Which cells may be signalling?", "communication",
             "Cell Communication Investigator", "signal",
             "a ligand and receptor between two cell types", False,
             (_BLEED,
              _r("distance", "sender and receiver are never close enough", True, "within_reach"),
              _r("off_panel", "a partner was not measured, or marks no cluster here", True, "panel_capability"),
              _r("mechanism", "the pair is not known to signal in this tissue", False, literature=True)),
             "that signalling happened: this is RNA, not protein",
             depends_on=("marker-analysis", "neighbourhood-analysis")),
    Analysis("gene-coexpression", "Which genes move together?", "coexpression",
             "Co-expression Investigator", "module", "a group of genes", False,
             (_r("cell_types", "the cell types differ, rather than the genes moving together", False, "same_cell"),
              _BLEED,
              _r("few_genes", "a couple of genes carry the module", True, "few_genes_drive_it")),
             "regulation or cause", depends_on=("marker-analysis",)),
    Analysis("spatial-domains", "How is the tissue organised?", "domains", "Tissue Region Investigator",
             "niche", "a region", False,
             (_r("one_type", "the region is only one cell type under another name", True, "domain_or_cell_type"),
              _r("section", "it follows a section or batch", True, "replicate_agreement")),
             "a true boundary", depends_on=("marker-analysis",)),
    Analysis("spatially-variable-genes", "Which genes are patterned in space?", "spatialgenes",
             "Spatial Pattern Investigator", "gene", "a gene's pattern in the tissue", False,
             (_r("one_type", "it only follows where one cell type sits", False, "pattern_within_type"), _BLEED,
              _r("low_detection", "there is too little signal to call a pattern", True, "panel_capability")),
             "why the pattern exists, or what the gene does there", depends_on=("marker-analysis",)),
)}

_FILES = ("markers", "genesets", "de", "abundance", "neighbours", "communication",
          "coexpression", "domains", "spatialgenes")

SPECS: dict[str, MethodSpec] = {}
for _f in _FILES:
    for _s in import_module(f"panoscope.analyses.{_f}").SPECS:
        if _s.name in SPECS:
            raise ValueError(f"method {_s.name!r} declared twice")
        if _s.analysis not in ANALYSES or not _s.name.startswith(ANALYSES[_s.analysis].prefix + "_"):
            raise ValueError(f"{_s.name}: must name a known analysis and start with its prefix")
        if ANALYSES[_s.analysis].prefix in ("markers", "genesets") and _s.unit not in _s.required:
            raise ValueError(f"{_s.name}: must name the column that holds the cluster")
        SPECS[_s.name] = _s


def methods_for(analysis: str) -> tuple[MethodSpec, ...]:
    return tuple(s for s in SPECS.values() if s.analysis == analysis)


def recognise(table: pd.DataFrame) -> tuple[MethodSpec, ...]:
    """Every method whose table this could be. More than one means the person is asked."""
    return tuple(s for s in SPECS.values() if recognises(s, table))
