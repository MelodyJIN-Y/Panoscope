"""The Python packages on the made-up study: SpatialDE, Hotspot and COMMOT. Each needs its own package, not Panoscope's.

    python analyse.py <dir with counts.mtx, genes.txt, obs.csv> <out> spatialde|hotspot|commot
"""
import sys
import warnings

import anndata
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

warnings.filterwarnings("ignore")
path, out, what = sys.argv[1:]
obs = pd.read_csv(f"{path}/obs.csv", index_col="cell", dtype={"cluster": str})          # old packages need an old anndata, which reads no new file
a = anndata.AnnData(sparse.csr_matrix(mmread(f"{path}/counts.mtx").T).astype("float32"), obs=obs, obsm={"spatial": obs[["x", "y"]].to_numpy()},
                    var=pd.DataFrame(index=open(f"{path}/genes.txt").read().split()))

if what == "spatialde":
    import scipy
    for n in ("array", "argsort", "arange", "zeros_like", "log", "exp", "pi", "sum", "ones", "sqrt", "zeros", "dot", "diag", "linspace", "logspace"):
        if not hasattr(scipy, n):
            setattr(scipy, n, getattr(np, n))                  # SpatialDE 1.1.3 was written for an older scipy
    import SpatialDE
    b = a[a.obs.donor == "P1"][::2]
    m = np.asarray(b.X.todense())
    keep = m.sum(0) >= 20
    y = pd.DataFrame(np.log1p(m[:, keep] / m.sum(1, keepdims=True).clip(1) * 100), columns=b.var_names[keep])
    r = SpatialDE.run(b.obsm["spatial"], y - y.mean())
    r.to_csv(f"{out}/spatialgenes_spatialde.csv", index=False)
elif what == "hotspot":
    import hotspot
    b = a[(a.obs.donor == "P1") & (a.obs.cluster == "1")].copy()
    b.obs["n"] = np.asarray(b.X.sum(1)).ravel()
    b = b[b.obs["n"] > 0][:, np.asarray((b.X > 0).sum(0)).ravel() >= 20].copy()
    b.X = b.X.tocsc()
    b.obsm["pc"] = np.linalg.svd(np.log1p(b.X.toarray()) - np.log1p(b.X.toarray()).mean(0), full_matrices=False)[0][:, :10]
    hs = hotspot.Hotspot(b, model="danb", latent_obsm_key="pc", umi_counts_obs_key="n")
    hs.create_knn_graph(weighted_graph=False, n_neighbors=30)
    h = hs.compute_autocorrelations()
    hs.compute_local_correlations(h.index[h.FDR < .05])
    mod = hs.create_modules(min_gene_threshold=3, core_only=False, fdr_threshold=.05)
    rows = []
    for k in sorted(set(mod[mod > 0])):
        g = h.loc[mod.index[mod == k]].sort_values("Z", ascending=False)
        rows.append({"hotspot_module": int(k), "top_gene": g.index[0], "members": ";".join(g.index), "n_genes": len(g),
                     "Z": g.Z.iloc[0], "C": g.C.iloc[0], "FDR": g.FDR.iloc[0]})
    pd.DataFrame(rows).to_csv(f"{out}/coexpression_hotspot.csv", index=False)
else:
    import commot as ct
    b = a[a.obs.donor == "P1"].copy()
    m = b.X.toarray()
    b.X = np.log1p(m / m.sum(1, keepdims=True).clip(1) * 100)
    lr = pd.DataFrame([["CXCL12", "CXCR4", "CXCL", "Secreted"], ["CCL5", "CXCR4", "CCL", "Secreted"]])
    ct.tl.spatial_communication(b, database_name="own", df_ligrec=lr, dis_thr=100, heteromeric=True, pathway_sum=True)
    rows = []
    for lig, rec in (("CXCL12", "CXCR4"), ("CCL5", "CXCR4")):
        ct.tl.cluster_communication(b, database_name="own", lr_pair=(lig, rec), clustering="cluster", n_permutations=50)
        u = b.uns[f"commot_cluster-cluster-own-{lig}-{rec}"]
        for s in u["communication_matrix"].index:
            for t in u["communication_matrix"].columns:
                rows.append({"ligand": lig, "receptor": rec, "source": s, "target": t,
                             "commot_score": u["communication_matrix"].loc[s, t], "commot_pvalue": u["communication_pvalue"].loc[s, t]})
    pd.DataFrame(rows).to_csv(f"{out}/communication_commot.csv", index=False)
print(what, "done")
