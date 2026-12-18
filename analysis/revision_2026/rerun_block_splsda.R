# Rerun the keepX = 5 block sPLS-DA models of analysis/R/block-sPLS-by-category-summary.R
# (repo global_picoplankton_biogeography), whose temperate and tropical outputs feed Supp
# Figs 10 and 11 but are missing from provinces_final/data/R. Same inputs, parameters and
# calls as the repo script; outputs go to <outdir>, never to provinces_final/data/R.
# The polar model is rerun too: its published outputs exist, so they test reproduction.
#
# Usage: Rscript rerun_block_splsda.R <biogo-hub dir> <outdir>
suppressMessages({
  library(dplyr)
  library(mixOmics)
})
args <- commandArgs(trailingOnly = TRUE)
hub <- args[1]
outdir <- args[2]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
setwd(hub)
pdf(file.path(outdir, "Rplots.pdf"))
cat("R", R.version.string, "mixOmics", as.character(packageVersion("mixOmics")), "\n")

# from hub_provinces/scripts/utils.R (sourced by the repo script)
env_cols <- c("Salinity", "Nitrate", "OceanTemperature", "DissolvedMolecularOxygen",
              "Silicate", "pH", "SeaWaterSpeed", "DissolvedIron", "Phosphate",
              "SeaIceCover", "Chlorophyll")

rd <- function(name) read.csv(sprintf("./provinces_final/data/counts/%s_trimmed_mean_formatted_clean_normalised.csv", name),
                              row.names = 1, check.names = FALSE)
smd <- read.csv("./provinces_final/data/metadata_1454_cluster_labels.csv", row.names = 1)
genomes <- rd("genomes")
genus <- rd("genus")
KEGG_ko <- rd("KEGG_ko")
KEGG_Pathway <- rd("KEGG_Pathway")
env <- smd[, env_cols]

default_keepX <- 5
ncomp <- 2
color.blocks <- c("#A56768", "#76ADAC", "#5F5FA0", "#7F7F7F")
out <- function(grp, tbl, what) file.path(outdir, sprintf("block_splsda_%s_%s_keepX%s_ncomp_%s_%s.csv",
                                                            grp, tbl, default_keepX, ncomp, what))

run <- function(grp, ids, labels, colors, pch, tax, nzv, var_cutoff, cim_transpose) {
  s <- smd %>% subset(sourmash_k_10_1487_25m %in% as.integer(names(labels)))
  Y <- unname(labels[as.character(s$sourmash_k_10_1487_25m)])
  cat(sprintf("%s: %d samples, %s\n", grp, nrow(s), paste(names(table(Y)), table(Y), collapse = ", ")))
  X <- list(Taxonomy = tax[row.names(s), ],
            Function_Pathway = KEGG_Pathway[row.names(s), ],
            Function_ko = KEGG_ko[row.names(s), ],
            Environment = env[row.names(s), ])
  keepX <- list(Taxonomy = rep(default_keepX, ncomp),
                Function_Pathway = rep(default_keepX, ncomp),
                Function_ko = rep(default_keepX, ncomp))
  model <- if (nzv) block.splsda(X, Y, ncomp = ncomp, keepX = keepX, near.zero.var = TRUE)
           else block.splsda(X, Y, ncomp = ncomp, keepX = keepX)
  tbl <- ids
  p <- plotIndiv(model, col = colors, ind.names = F, pch = pch)
  p$df %>% write.csv(out(grp, tbl, "plotIndiv"))
  p <- plotVar(model, col = color.blocks, cutoff = var_cutoff)
  data.frame(p$x, p$y, p$Block, p$names, p$col) %>% write.csv(out(grp, tbl, "plotVar"))
  p <- if (cim_transpose) cimDiablo(model, margins = c(10, 25), color.Y = colors, color.blocks = color.blocks,
                                    clust.method = c("average", "average"), transpose = T)
       else cimDiablo(model, margins = c(10, 25), color.Y = colors, color.blocks = color.blocks,
                      clust.method = c("average", "average"))
  p$mat %>% cbind(p$row.sideColors) %>% write.csv(out(grp, tbl, "cim"))
  saveRDS(model, file.path(outdir, sprintf("block_splsda_%s_%s_keepX%s_ncomp_%s_model.rds", grp, tbl, default_keepX, ncomp)))
}

# labels as in the repo script (legacy codes; the figure scripts map them to the new ones)
run("polar", "genomes_Pathway_KO_Environment", c(`0` = "APLR", `14` = "BPLR"),
    c("#c7c7c7", "#7f7f7f"), c(15, 17), genomes, nzv = FALSE, var_cutoff = 0.0, cim_transpose = TRUE)
run("temp", "genomes_Pathway_KO_Environment", c(`10` = "UPWL", `2` = "SSTC", `3` = "NADR", `7` = "MEDI"),
    c("#DBDC8D", "#FF9896", "#d62728", "#2ca02c"), c(15, 16, 17, 18), genomes,
    nzv = TRUE, var_cutoff = 0.0, cim_transpose = FALSE)
run("trop", "genus_Pathway_KO_Environment", c(`11` = "PEQD", `5` = "TGYR", `9` = "TROP"),
    c("#9467bd", "#aec7e8", "#1f77b4"), c(5, 8, 9), genus,
    nzv = TRUE, var_cutoff = 0.2, cim_transpose = FALSE)
cat("done\n")
