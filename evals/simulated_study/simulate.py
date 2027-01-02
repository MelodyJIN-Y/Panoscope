"""A made-up Xenium study with a known answer to every question that Panoscope asks.

    python -m evals.simulated_study.simulate <raw Xenium breast folder> <out>

Expression, depth and dropout are learned from the real breast section, cell type by cell type. What is planted is written to
``truth.json``, and is the only thing the scorer trusts:

    nine cell types in a laid-out tissue    markers, neighbourhoods, regions
    a cluster of merged cells               two cell types in one cluster (``mixture``)
    counts that leak to the next cell       ``neighbour_bleed``
    8 genes up in treated tumour cells      differential expression
    1 gene up in one treated donor only     ``replicate_driven``
    T cells more common when treated        differential abundance, and the shares it pushes down
    3 genes that rise across the tumour     spatially variable genes, within one type
    6 stromal genes that move together      co-expression
    1 gene that gives no signal at all      on the panel, and nothing can be said of it

It is written twice: donor P1 as 10x writes a folder, and all eight donors as one .h5ad, as scanpy keeps them.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mmwrite
from scipy.spatial import cKDTree

SEED, CELLS, SIDE = 2027, 3000, 1600.0                         # per donor; micrometres
TYPES = ("Tumor", "Stromal", "Macrophages", "Myoepithelial", "T_Cells", "B_Cells", "Endothelial", "Dendritic", "Mast_Cells")
DONORS = {f"P{i}": "control" if i <= 4 else "treated" for i in range(1, 9)}
UP = ("ABCC11", "AGR3", "CCND1", "CEACAM6", "ESR1", "FOXA1", "GATA3", "TFAP2A")
ONE_DONOR, GRADIENT = "MKI67", ("KRT8", "MLPH", "SERHL2")
MODULE, SILENT = ("CCDC80", "CXCL12", "FBLN1", "LUM", "PDGFRA", "POSTN"), "TCF15"
LEAK, MERGED = 0.06, "Merged"                                  # a merged cell holds a tumour cell and a macrophage


def learn(raw: Path, clusters: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Mean profile of each cell type, its real depths, and the feature table."""
    m = raw / "cell_feature_matrix"
    f = pd.read_csv(m / "features.tsv.gz", sep="\t", header=None, names=["feature_id", "feature_name", "feature_type"])
    cells = pd.read_csv(m / "barcodes.tsv.gz", header=None)[0].astype(str)
    x = sparse.csr_matrix(mmread(m / "matrix.mtx.gz")).T.tocsr()
    kind = cells.map(clusters.set_index("cell_id")["type"]).to_numpy()
    gene = (f["feature_type"] == "Gene Expression").to_numpy()
    profile, depth = {}, {}
    for t in TYPES:
        own = x[kind == t][:, gene]
        per = np.asarray(own.sum(1)).ravel()
        profile[t], depth[t] = np.asarray(own.sum(0)).ravel() / per.sum(), per[per >= 20]
    return pd.DataFrame(profile, index=f["feature_name"][gene]), depth, f


def tissue(rng: np.random.Generator, treated: bool) -> pd.DataFrame:
    """Tumour nests inside a ring of myoepithelium; T and B cells together in islands; vessels; stroma everywhere between."""
    xy = rng.uniform(0, SIDE, (CELLS * 3, 2))
    keep, tree = np.ones(len(xy), bool), cKDTree(xy)           # cells do not lie on each other
    for i, j in sorted(tree.query_pairs(9.0)):
        if keep[i]:
            keep[j] = False
    xy = xy[keep][:CELLS]
    nests, islands = rng.uniform(250, SIDE - 250, (5, 2)), rng.uniform(150, SIDE - 150, (6, 2))
    d_nest, d_island = (cKDTree(c).query(xy)[0] for c in (nests, islands))
    kind = rng.choice(["Stromal", "Macrophages", "Mast_Cells", "Endothelial", "T_Cells"], len(xy), p=[.68, .15, .03, .09, .05]).astype(object)
    in_island = d_island < (150 if treated else 95)            # T cells are what grows
    kind[in_island] = rng.choice(["T_Cells", "B_Cells", "Dendritic", "Stromal"], in_island.sum(), p=[.72, .15, .06, .07] if treated else [.50, .34, .09, .07])
    kind[d_nest < 250] = "Tumor"
    kind[(d_nest >= 220) & (d_nest < 250)] = "Myoepithelial"
    kind[(d_nest < 220) & (rng.random(len(xy)) < .06)] = "Macrophages"
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "type": kind, "region": np.where(d_nest < 250, "nest", np.where(in_island, "island", "stroma"))})


def counts(rng: np.random.Generator, c: pd.DataFrame, profile: pd.DataFrame, depth: dict[str, np.ndarray], donor: str) -> np.ndarray:
    genes = profile.index
    at = {g: i for i, g in enumerate(genes)}
    n = np.array([rng.choice(depth[t]) for t in c["type"]], float)
    mu = profile[c["type"]].to_numpy().T * n[:, None] * rng.lognormal(0, .12, len(genes))        # each donor differs a little
    tumour, stroma = (c["type"] == "Tumor").to_numpy(), (c["type"] == "Stromal").to_numpy()
    if DONORS[donor] == "treated":
        mu[np.ix_(tumour, [at[g] for g in UP])] *= 3
    if donor == "P5":
        mu[tumour, at[ONE_DONOR]] *= 15
    mu[np.ix_(tumour, [at[g] for g in GRADIENT])] *= (0.25 + 3 * c["x"].to_numpy()[tumour] / SIDE)[:, None]
    mu[np.ix_(stroma, [at[g] for g in MODULE])] *= rng.lognormal(-.5, 1.0, stroma.sum())[:, None]
    mu[:, at[SILENT]] = 0
    joined = (c["cluster"] == MERGED).to_numpy()
    mu[joined] = mu[joined] + profile["Macrophages"].to_numpy() * np.median(depth["Macrophages"])
    x = rng.poisson(mu * rng.gamma(4, 1 / 4, mu.shape))        # more spread than Poisson, as real counts have
    gone, near = rng.binomial(x, LEAK), cKDTree(c[["x", "y"]]).query(c[["x", "y"]], k=2)[1][:, 1]
    x = x - gone
    np.add.at(x, near, gone)
    return x


def tenx(out: Path, c: pd.DataFrame, x: np.ndarray, f: pd.DataFrame, rng: np.random.Generator) -> None:
    """The files of a Xenium output folder, with today's names for the cells (aaaabbbb-1)."""
    m = out / "cell_feature_matrix"
    m.mkdir(parents=True, exist_ok=True)
    genes = f["feature_type"].eq("Gene Expression").to_numpy()
    full = np.zeros((len(c), len(f)), int)
    full[:, genes], full[:, ~genes] = x, rng.poisson(.002, (len(c), int((~genes).sum())))
    f.to_csv(m / "features.tsv.gz", sep="\t", header=False, index=False)
    c[["cell_id"]].to_csv(m / "barcodes.tsv.gz", header=False, index=False)
    with gzip.open(m / "matrix.mtx.gz", "wb") as h:
        mmwrite(h, sparse.csc_matrix(full.T))
    pd.DataFrame({"cell_id": c["cell_id"], "x_centroid": c["x"], "y_centroid": c["y"], "transcript_counts": x.sum(1), "cell_area": 60.0}
                 ).to_csv(out / "cells.csv.gz", index=False)
    a = np.linspace(0, 2 * np.pi, 9)[:-1]
    pd.DataFrame({"cell_id": np.repeat(c["cell_id"], 8), "vertex_x": (c["x"].to_numpy()[:, None] + 4.4 * np.cos(a)).ravel(),
                  "vertex_y": (c["y"].to_numpy()[:, None] + 4.4 * np.sin(a)).ravel()}).to_csv(out / "cell_boundaries.csv.gz", index=False)


def main(raw: Path, clusters: Path, out: Path) -> None:
    import anndata

    rng, out = np.random.default_rng(SEED), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(clusters, dtype=str)
    key["type"] = key["cluster"].map({f"c{i + 1}": t for i, t in enumerate(TYPES)})
    profile, depth, f = learn(Path(raw), key)
    missing = {*UP, ONE_DONOR, *GRADIENT, *MODULE, SILENT} - set(profile.index)
    if missing:
        raise SystemExit(f"not on the panel: {sorted(missing)}")
    cells, xs = [], []
    for donor, condition in DONORS.items():
        c = tissue(rng, condition == "treated")
        c["cluster"] = c["type"]
        merged = rng.choice(np.flatnonzero(c["type"] == "Tumor"), 90, replace=False)
        c.loc[merged, "cluster"] = MERGED
        xs.append(counts(rng, c, profile, depth, donor))
        letters = rng.choice(list("abcdefghijklmnop"), (len(c), 8))
        c["cell_id"] = ["".join(w) + "-1" for w in letters]
        cells.append(c.assign(sample=f"{donor}_slide", donor=donor, condition=condition))
    tenx(out / "xenium_P1", cells[0], xs[0], f, rng)
    obs = pd.concat(cells, ignore_index=True)
    obs.index = obs["sample"] + "_" + obs["cell_id"]
    number = {t: str(i) for i, t in enumerate((*TYPES, MERGED))}        # counted from 0, as scanpy and Seurat do
    obs["cluster"] = obs["cluster"].map(number)
    a = anndata.AnnData(sparse.csr_matrix(np.vstack(xs).astype("float32")), obs=obs.drop(columns=["x", "y", "type", "region", "cell_id"]),
                        var=pd.DataFrame(index=profile.index), obsm={"spatial": obs[["x", "y"]].to_numpy()})
    (out / "merged").mkdir(exist_ok=True)
    a.obs["cluster"] = a.obs["cluster"].astype("category")
    a.write_h5ad(out / "merged" / "merged.h5ad")
    obs.to_csv(out / "cells_truth.csv", index_label="cell")
    (out / "truth.json").write_text(json.dumps({
        "cluster_of": number, "donors": DONORS, "up_in_treated_tumour": UP, "one_donor_only": ONE_DONOR, "gradient_in_tumour": GRADIENT,
        "stromal_module": MODULE, "silent": SILENT, "merged": ["Tumor", "Macrophages"], "more_common_when_treated": "T_Cells",
        "sit_together": ["T_Cells", "B_Cells"], "never_together": ["Tumor", "B_Cells"], "never_measured": ["COL1A1", "VIM", "TPSB2"],
    }, indent=2) + "\n")
    print(obs.groupby(["condition", "type"]).size().unstack().to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
