"""Support for the ten k-mer provinces (Supplementary Methodology, Iterative clustering procedure).

1. Rebuild the final clustering from the 2,132 sourmash distance matrix exactly as
   analysis/ipynb/clustering.ipynb does (cells 33, 37, 49, 57) and check that it
   reproduces the saved labels (column sourmash_k_10_1487_25m).
2. Cophenetic correlation (CPCC) of the UPGMA tree on the 1,487 samples that were
   cut, and of the tree on the final 1,454.
3. Silhouette widths of the ten provinces on the 1,454 (precomputed 1 - Jaccard).
4. Stability: B subsamples of 80% of the 1,487 without replacement, UPGMA, one cut at
   k = 18, keep clusters with more than 16 samples (the >20 rule scaled by 0.8).
   Per resample: ARI against the original labels on samples kept by both; per
   province: best-match Jaccard (Hennig 2007, clusterboot style).
5. Check that sourmash.csv equals the published 2,133 matrix on shared samples.

Usage: python clustering_robustness.py <outdir> [B] [seed]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_samples

HUB = Path("/local/path/to")
DIST = HUB / "data/distances/sourmash.csv"
META = HUB / "data/metadata_2132.csv"
SAVED = HUB / "data/clustering/sourmash_k_10_1487_25m.csv"
PUB = HUB / "data/distances/published"  # the 2,133-sample matrix as first deposited
LABEL = "sourmash_k_10_1487_25m"
CODES = {0: "APLR", 2: "OTEM", 3: "STEM", 5: "SGYR", 7: "MTEM", 9: "TRLO",
         10: "CTEM", 11: "TRHI", 14: "BPLR", 16: "BALT"}

outdir = Path(sys.argv[1])
B = int(sys.argv[2]) if len(sys.argv) > 2 else 100
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261127
outdir.mkdir(parents=True, exist_ok=True)


def upgma(dm):
    return linkage(squareform(dm.values, checks=False), method="average")


def cut(Z, index, k):
    return pd.Series(cut_tree(Z, n_clusters=k)[:, 0], index=index)


# ---- 1. reproduce the notebook -------------------------------------------------
df = pd.read_csv(DIST, index_col=0)
md = pd.read_csv(META, index_col=0)
df = df.loc[md.index, md.index]
print(f"matrix {df.shape}, range {df.values[np.triu_indices(len(df), 1)].min():.6f}"
      f"-{df.values.max():.6f}")

md = md[md["depth"] < 25].copy()                      # cell 33
df = df.loc[md.index, md.index]
n_depth = len(md)

N = 10                                                # cell 37
lab = cut(upgma(df), df.index, 6)
small = lab.value_counts()[lab.value_counts() < N].index
lab[lab.isin(small)] = 99
md["L"] = lab
robust = md.index[md["L"] != 99]
n_k6 = len(robust)

sub = md.index[md["L"] == 2]                          # cell 49, tropical subtree
lab_sub = cut(upgma(df.loc[sub, sub]), sub, 14) + 20
md.loc[sub, "L"] = lab_sub
vc = md["L"].value_counts()
robust = md.index[md["L"].isin(vc[vc >= N].index)]
n_1487 = len(robust)

d1487 = df.loc[robust, robust]                        # cell 57
Z1487 = upgma(d1487)
lab18 = cut(Z1487, robust, 18)
vc = lab18.value_counts()
keep = vc[vc > 20].index
final = lab18[lab18.isin(keep)]
print(f"after depth<25 {n_depth}; after k=6 rule {n_k6}; after tropical k=14 {n_1487}; "
      f"final {len(final)} in {len(keep)} clusters")

saved = pd.read_csv(SAVED, index_col=0)[LABEL]
common = final.index.intersection(saved.index)
same_ids = bool((final.loc[common] == saved.loc[common]).all())
ari_saved = adjusted_rand_score(saved.loc[common], final.loc[common])
repro = (len(common) == len(saved) == len(final)) and same_ids
print(f"reproduces saved labels: {repro} (common {len(common)}, ids equal {same_ids}, "
      f"ARI {ari_saved:.6f})")
if not repro:
    sys.exit("reproduction failed; stopping before any metric is computed")

prov = final.map(CODES)
d1454 = df.loc[final.index, final.index]

# ---- 2. cophenetic correlation -------------------------------------------------
cpcc_1487, _ = cophenet(Z1487, squareform(d1487.values, checks=False))
cpcc_1454, _ = cophenet(upgma(d1454), squareform(d1454.values, checks=False))

# ---- 3. silhouette ---------------------------------------------------------------
sil = pd.Series(silhouette_samples(d1454.values, prov.values, metric="precomputed"),
                index=final.index, name="silhouette")
sil_tab = (pd.DataFrame({"province": prov, "silhouette": sil})
           .groupby("province")["silhouette"]
           .agg(n="size", mean="mean", median="median",
                q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
                frac_negative=lambda s: (s < 0).mean()))
sil_tab = sil_tab.sort_values("n", ascending=False)
pd.DataFrame({"province": prov, "silhouette": sil}).to_csv(outdir / "silhouette_samples.tsv", sep="\t")
sil_tab.to_csv(outdir / "silhouette_by_province.tsv", sep="\t", float_format="%.4f")

# ---- 4. stability ------------------------------------------------------------------
rng = np.random.default_rng(seed)
m = int(round(0.8 * n_1487))
thr = 20 * 0.8
runs, jac = [], []
for b in range(B):
    s = np.sort(rng.choice(n_1487, size=m, replace=False))
    idx = robust[s]
    dsub = d1487.iloc[s, s]
    lb = cut(upgma(dsub), idx, 18)
    vc = lb.value_counts()
    kept = vc[vc > thr].index
    lb_kept = lb[lb.isin(kept)]
    both = lb_kept.index.intersection(final.index)
    orig_in_s = final.index.intersection(idx)
    runs.append({"resample": b, "n_sub": m, "n_clusters_kept": len(kept),
                 "n_kept": len(lb_kept), "n_orig_in_sub": len(orig_in_s),
                 "frac_orig_kept": len(both) / len(orig_in_s),
                 "ari": adjusted_rand_score(final.loc[both], lb_kept.loc[both])})
    new_sets = {c: set(lb_kept.index[lb_kept == c]) for c in kept}
    for pid, code in CODES.items():
        p = set(final.index[final == pid]).intersection(idx)
        best, best_c = 0.0, None
        for c, cs in new_sets.items():
            j = len(p & cs) / len(p | cs)
            if j > best:
                best, best_c = j, c
        jac.append({"resample": b, "province": code, "n_in_sub": len(p),
                    "jaccard": best, "best_cluster_size": len(new_sets.get(best_c, ()))})
runs = pd.DataFrame(runs)
jac = pd.DataFrame(jac)
runs.to_csv(outdir / "stability_resamples.tsv", sep="\t", index=False, float_format="%.5f")
jac.to_csv(outdir / "stability_jaccard_long.tsv", sep="\t", index=False, float_format="%.5f")
stab = jac.groupby("province")["jaccard"].agg(
    mean="mean", median="median", min="min",
    frac_ge_0_75=lambda s: (s >= 0.75).mean(),
    frac_le_0_5=lambda s: (s <= 0.5).mean())
stab.insert(0, "n", prov.value_counts())
stab = stab.sort_values("n", ascending=False)
stab.to_csv(outdir / "stability_by_province.tsv", sep="\t", float_format="%.4f")

# ---- 5. matrix provenance ------------------------------------------------------
pub_lab = [Path(x.strip()).stem for x in open(PUB / "sourmash_labels_2133.txt") if x.strip()]
pub = pd.read_csv(PUB / "sourmash_compare_distance_2133.csv")
pub.index = pub.columns = pub_lab
name = pd.read_csv(META, index_col=0)["sample_name"]
shared = [i for i in final.index if name[i] in pub.index]
a = df.loc[shared, shared].values
bm = pub.loc[name[shared], name[shared]].values
prov_diff = float(np.abs(a - bm).max())

# ---- summary ---------------------------------------------------------------------
summary = pd.Series({
    "samples_depth_lt_25": n_depth, "samples_after_k6_rule": n_k6,
    "samples_cut_at_k18": n_1487, "samples_final": len(final),
    "reproduces_saved_labels": repro,
    "cpcc_upgma_1487": cpcc_1487, "cpcc_upgma_1454": cpcc_1454,
    "silhouette_mean_1454": sil.mean(), "silhouette_median_1454": sil.median(),
    "silhouette_frac_negative": (sil < 0).mean(),
    "resamples": B, "subsample_size": m, "keep_threshold": f">{thr:g}", "seed": seed,
    "ari_mean": runs["ari"].mean(), "ari_median": runs["ari"].median(),
    "ari_q05": runs["ari"].quantile(0.05), "ari_min": runs["ari"].min(),
    "frac_resamples_10_clusters": (runs["n_clusters_kept"] == 10).mean(),
    "frac_orig_kept_mean": runs["frac_orig_kept"].mean(),
    "max_abs_diff_vs_published_2133": prov_diff, "shared_with_published": len(shared),
})
summary.to_csv(outdir / "summary.tsv", sep="\t", header=False)
pd.set_option("display.width", 160)
print(summary.to_string())
print("\nsilhouette by province\n", sil_tab.round(3).to_string())
print("\nstability by province (best-match Jaccard)\n", stab.round(3).to_string())
print("\nclusters kept per resample\n", runs["n_clusters_kept"].value_counts().sort_index().to_string())
