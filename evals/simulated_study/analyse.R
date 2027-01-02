# The standard analyses on the made-up study, each by its real package, each table as Panoscope's reader expects it.
#   Rscript analyse.R <dir with counts.mtx, genes.txt, obs.csv> <out> <analysis>
a <- commandArgs(TRUE); dir <- a[1]; out <- a[2]; what <- a[3]
suppressPackageStartupMessages({library(Matrix)})
x <- as(readMM(file.path(dir, "counts.mtx")), "CsparseMatrix")
obs <- read.csv(file.path(dir, "obs.csv"), colClasses = c(cluster = "character"))
dimnames(x) <- list(readLines(file.path(dir, "genes.txt"), warn = FALSE), obs$cell)
save <- function(d, name) { write.csv(d, file.path(out, paste0(name, ".csv")), row.names = FALSE); cat(name, nrow(d), "rows\n") }
set.seed(2027)
logn <- function(m) { s <- colSums(m); s[s == 0] <- 1; log1p(t(t(m) / s) * 100) }
bulk <- function() {                                     # counts summed for each cell type in each donor
  key <- paste(obs$cluster, obs$donor, sep = "|"); g <- t(rowsum(as.matrix(t(x)), key))
  p <- do.call(rbind, strsplit(colnames(g), "|", fixed = TRUE)); cond <- obs$condition[match(p[, 2], obs$donor)]
  list(g = g, cl = p[, 1], donor = p[, 2], cond = factor(cond, c("control", "treated")))
}
sets <- list(ESTROGEN_TUMOUR = c("ESR1","GATA3","FOXA1","PGR","AR","CCND1","KRT8","MLPH","TFAP2A"),
             MATRIX = c("LUM","POSTN","CCDC80","FBLN1","PDGFRA","PDGFRB","MMP2","PCOLCE","DPT","SFRP4"),
             T_CELL_RECEPTOR = c("CD3D","CD3E","CD3G","TRAC","CD247","IL7R","CD4","CD8A","PTPRC"),
             B_CELL = c("MS4A1","CD79A","CD79B","BANK1","CD19","TCL1A","MZB1"),
             PHAGOCYTE = c("LYZ","CD68","CD14","CD163","C1QA","C1QC","FCER1G","TYROBP","AIF1","ITGAX"))
t0 <- Sys.time()

if (what == "jazzpanda") {
  suppressPackageStartupMessages(library(jazzPanda))
  ids <- unique(obs$sample); cl <- data.frame(x = obs$x, y = obs$y, cluster = paste0("k", obs$cluster), sample = obs$sample, cell_id = obs$cell)
  nz <- summary(x); tr <- data.frame(x = obs$x[nz$j], y = obs$y[nz$j], feature_name = rownames(x)[nz$i], sample = obs$sample[nz$j])[rep(seq_len(nrow(nz)), nz$x), ]
  set.seed(2027); tr$x <- tr$x + rnorm(nrow(tr), sd = 2); tr$y <- tr$y + rnorm(nrow(tr), sd = 2)     # each molecule has its own place: points that coincide are counted once
  lst <- lapply(ids, function(s) list(trans_info = tr[tr$sample == s, 1:3])); names(lst) <- ids
  tr_all <- setNames(lapply(ids, function(s) tr[tr$sample == s, 1:3]), ids)
  v <- get_vectors(x = tr_all, cluster_info = cl, sample_names = ids, bin_type = "square", bin_param = c(20, 20), test_genes = rownames(x))
  v$gene_mt <- v$gene_mt[, colSums(v$gene_mt > 0) >= 30]           # jazzPanda refuses a gene without signal, so the analyst takes it out
  r <- lasso_markers(gene_mt = v$gene_mt, cluster_mt = v$cluster_mt, sample_names = ids, keep_positive = TRUE, background = NULL)
  top <- get_top_mg(r, coef_cutoff = 0.1); top$top_cluster <- sub("^k", "", top$top_cluster); save(top, "markers_jazzpanda")
  saveRDS(v, file.path(out, "vectors.rds"))
}
if (what %in% c("seurat", "gsea")) {
  suppressPackageStartupMessages(library(Seurat))
  s <- CreateSeuratObject(x); s <- NormalizeData(s, verbose = FALSE); Idents(s) <- obs$cluster
  if (what == "seurat") save(FindAllMarkers(s, verbose = FALSE), "markers_findmarkers") else {
    .libPaths(c(a[4], .libPaths())); suppressPackageStartupMessages(library(fgsea)); d <- s[["RNA"]]$data
    save(do.call(rbind, lapply(sort(unique(obs$cluster)), function(k) { i <- obs$cluster == k
      st <- rowMeans(d[, i]) - rowMeans(d[, !i]); st <- st + seq_along(st) * 1e-9
      f <- as.data.frame(fgsea(sets, st, minSize = 3)); f$leading_edge <- vapply(f$leadingEdge, paste, "", collapse = ";"); f$leadingEdge <- NULL; cbind(f, cluster = k) })), "genesets_gsea")
  }
}
if (what == "limma") {
  library(limma); b <- bulk(); y <- logn(b$g)
  fits <- lapply(sort(unique(b$cl)), function(k) { f <- eBayes(lmFit(y, model.matrix(~ I(b$cl == k))), trend = TRUE); t <- topTable(f, coef = 2, number = Inf); cbind(gene = rownames(t), t, cluster = k) })
  save(do.call(rbind, fits), "markers_limma")
  save(do.call(rbind, lapply(sort(unique(b$cl)), function(k) { r <- camera(y, ids2indices(sets, rownames(y)), model.matrix(~ I(b$cl == k))); cbind(gene_set = rownames(r), r, cluster = k) })), "genesets_camera")
  save(do.call(rbind, lapply(sort(unique(b$cl)), function(k) { i <- b$cl == k; f <- eBayes(lmFit(y[, i], model.matrix(~ b$cond[i])), trend = TRUE)
    t <- topTable(f, coef = 2, number = Inf); cbind(gene = rownames(t), t, cell_type = k, contrast = "treated vs control") })), "de_limma")
}
if (what == "edger") {
  suppressPackageStartupMessages(library(edgeR)); b <- bulk()
  save(do.call(rbind, lapply(sort(unique(b$cl)), function(k) { i <- b$cl == k; y <- calcNormFactors(DGEList(b$g[, i])); d <- model.matrix(~ b$cond[i])
    t <- topTags(glmQLFTest(glmQLFit(estimateDisp(y, d), d)), n = Inf)$table; cbind(gene = rownames(t), t, cell_type = k, contrast = "treated vs control") })), "de_edger")
}
if (what == "deseq2") {
  .libPaths(c(a[4], .libPaths())); suppressPackageStartupMessages(library(DESeq2)); b <- bulk()
  save(do.call(rbind, lapply(sort(unique(b$cl)), function(k) { i <- b$cl == k; storage.mode(b$g) <- "integer"
    r <- as.data.frame(results(DESeq(DESeqDataSetFromMatrix(b$g[, i], data.frame(cond = b$cond[i]), ~ cond), quiet = TRUE, fitType = "mean", sfType = "poscounts")))
    cbind(gene = rownames(r), r, cell_type = k, contrast = "treated vs control") })), "de_deseq2")
}
if (what == "propeller") {
  suppressPackageStartupMessages(library(speckle)); r <- propeller(clusters = obs$cluster, sample = obs$sample, group = factor(obs$condition, c("treated", "control")))
  names(r)[1] <- "cell_type"; r$cell_type <- rownames(r); save(cbind(r, contrast = "treated vs control"), "abundance_propeller")
}
if (what == "milo") {
  .libPaths(c(a[4], .libPaths())); suppressPackageStartupMessages({library(miloR); library(SingleCellExperiment)})
  i <- sort(sample(ncol(x), 8000)); o <- obs[i, ]; m <- logn(x[, i]); pc <- prcomp(t(as.matrix(m)), rank. = 20)$x
  s <- SingleCellExperiment(list(counts = x[, i], logcounts = m), reducedDims = list(PCA = pc), colData = o)
  s <- Milo(s); s <- buildGraph(s, k = 30, d = 20); s <- makeNhoods(s, prop = .1, k = 30, d = 20, refined = TRUE); s <- countCells(s, meta.data = o, sample = "sample")
  des <- unique(o[, c("sample", "condition")]); rownames(des) <- des$sample; des <- des[colnames(nhoodCounts(s)), ]; des$condition <- factor(des$condition, c("control", "treated"))
  r <- testNhoods(s, ~ condition, des, fdr.weighting = "graph-overlap"); r <- annotateNhoods(s, r, "cluster"); r$cell_type <- r$cluster; r$cluster <- NULL
  save(cbind(r, contrast = "treated vs control"), "abundance_milo")
}
if (what == "banksy") {
  suppressPackageStartupMessages({library(Banksy); library(SpatialExperiment)}); off <- (as.integer(factor(obs$sample)) - 1) * 1e4
  s <- SpatialExperiment(list(n = logn(x)), spatialCoords = cbind(x = obs$x + off, y = obs$y))
  s <- computeBanksy(s, "n", k_geom = 30, compute_agf = FALSE, verbose = FALSE); s <- runBanksyPCA(s, use_agf = FALSE, lambda = .8, npcs = 20, seed = 1)
  s <- clusterBanksy(s, use_agf = FALSE, lambda = .8, npcs = 20, algo = "kmeans", kmeans.centers = 4, seed = 1)
  d <- as.character(colData(s)[[clusterNames(s)[1]]]); write.csv(data.frame(cell_id = obs$cell, domain = d), file.path(out, "domain_of_cell.csv"), row.names = FALSE)
  save(do.call(rbind, lapply(sort(unique(d)), function(k) { t <- sort(table(obs$cluster[d == k]), decreasing = TRUE); t <- t[t / sum(t) >= .05]
    data.frame(banksy_domain = k, composition = paste(names(t), collapse = ";"), n_cells = sum(d == k), share_of_top_type = as.numeric(t[1]) / sum(d == k)) })), "domains_banksy")
}
if (what == "nnsvg") {
  .libPaths(c(a[4], .libPaths())); suppressPackageStartupMessages({library(nnSVG); library(SpatialExperiment)}); i <- which(obs$donor == "P1" & obs$cluster == "0")
  m <- x[, i]; m <- m[rowSums(m) >= 20, ]; s <- SpatialExperiment(list(counts = m, logcounts = logn(m)), spatialCoords = cbind(x = obs$x[i], y = obs$y[i])); rowData(s)$gene_name <- rownames(m)
  save(as.data.frame(rowData(nnSVG(s, n_threads = 1))), "spatialgenes_nnsvg")
}
if (what == "histocat") {
  .libPaths(c(a[4], .libPaths())); suppressPackageStartupMessages({library(imcRtools); library(SpatialExperiment)})
  s <- SpatialExperiment(list(counts = x), colData = DataFrame(sample_id = obs$sample, image = obs$sample, cluster = obs$cluster), spatialCoords = cbind(Pos_X = obs$x, Pos_Y = obs$y))
  s <- buildSpatialGraph(s, img_id = "image", type = "expansion", threshold = 30, coords = c("Pos_X", "Pos_Y"))
  save(as.data.frame(testInteractions(s, group_by = "image", label = "cluster", colPairName = "expansion_interaction_graph", method = "classic", iter = 200)), "neighbours_histocat")
}
cat(what, round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s\n")
