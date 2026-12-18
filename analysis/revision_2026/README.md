# Revision analyses (Microbiology Horizons, December 2026)

Scripts written for the revision of the manuscript (MHRZ-D-26-00003) in response to the reviewers. They were run from a separate working tree on the University of Melbourne HPC (Spartan), so the input and output paths at the top of each script point there and need adjusting to run elsewhere. Each script's docstring gives its inputs, outputs and usage.

The checks on the clustering itself (cophenetic correlation, silhouette widths, resampling stability, the fixed-height cut, the size-fraction and SGYR/STEM checks, the MTEM patch west of Ireland and the environmental PCA scree analysis) are in `analysis/python/`: `clustering_robustness.py`, `clustering_height_cut.py`, `province_checks.py`, `mtem_ireland.py` and `env_pca_scree.py`.

| Script | What it produces |
|---|---|
| `fetch_ena_runs.py` | Run-level ENA metadata for every BioProject in Supplementary File S1 |
| `build_sample_tables.py` | Per-sample sequencing depth, the table of the 58 removed samples (File S7) and the confounder cross-tabulations |
| `build_size_fraction.py` | Prefilter and collection-filter size for the 1,454 analysed samples, from NCBI BioSample, SRA and the source publications |
| `build_review_tables.py` | The revised Supplementary File S1, Table 1 and Files S7 and S8 |
| `pass3_tables.py` | Final changes: size fraction added to File S8, projected latitude recomputed in Table 1 |
| `pass3_fraction_probe.py` | Mean 1 − Jaccard between province and size-fraction groups (whether the CTEM boundary could be a protocol effect) |
| `rerun_block_splsda.R`, `compare_block_splsda.py` | Rerun of the keepX = 5 block sPLS-DA models and comparison with the published outputs |
| `fig1_world_atlas_rev.py` | Figure 1 from the saved random forest prediction, with hatching where confidence is below 0.5 |
| `fig2_tax_profile_rev.py` | Figure 2 with the SGYR code |
| `suppfig6_mapping_rev.py` | Supplementary Figure 6 (reads mapped per province) with the SGYR code |
