"""Is the lower stability of SGYR and STEM genuine or an artefact of cutting at a fixed k?

Fixed k = 18 under 80% subsampling moves the cut height from resample to resample.
Here every resample is cut at the height that gives k = 18 on the full 1,487 tree
instead (UPGMA merge heights are average distances, so a height is comparable across
subsamples). The subsamples are the same as in clustering_robustness.py (same seed, same
draw order), so the k = 18 rows reproduce that run and the two cuts are paired.

Cuts per resample: k18 (as before), and heights lo, mid, hi of the k = 18 interval
on the full tree ([Z[n-19], Z[n-18]) for n = 1,487). Keep clusters > 16 as before.

Also writes a tree diagnostic for the full 1,487 tree: for each kept province, the
height of its root node, the height at which it joins its sibling, and what the
sibling holds.

Usage: python clustering_height_cut.py <outdir> [B] [seed]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

HUB = Path("/local/path/to")
DIST = HUB / "data/distances/sourmash.csv"
META = HUB / "data/metadata_2132.csv"
SAVED = HUB / "data/clustering/sourmash_k_10_1487_25m.csv"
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


def cut_h(Z, index, h):
    return pd.Series(fcluster(Z, t=h, criterion="distance"), index=index)


# ---- rebuild the 1,487 and the final labels (as in clustering_robustness.py) ---------
df = pd.read_csv(DIST, index_col=0)
md = pd.read_csv(META, index_col=0)
df = df.loc[md.index, md.index]
md = md[md["depth"] < 25].copy()
df = df.loc[md.index, md.index]
N = 10
lab = cut(upgma(df), df.index, 6)
small = lab.value_counts()[lab.value_counts() < N].index
lab[lab.isin(small)] = 99
md["L"] = lab
sub = md.index[md["L"] == 2]
md.loc[sub, "L"] = cut(upgma(df.loc[sub, sub]), sub, 14) + 20
vc = md["L"].value_counts()
robust = md.index[md["L"].isin(vc[vc >= N].index)]
n_1487 = len(robust)

d1487 = df.loc[robust, robust]
Z = upgma(d1487)
lab18 = cut(Z, robust, 18)
vc = lab18.value_counts()
final = lab18[lab18.isin(vc[vc > 20].index)]
saved = pd.read_csv(SAVED, index_col=0)[LABEL]
if not (len(final) == len(saved) and (final.loc[saved.index] == saved).all()):
    sys.exit("reproduction failed")
prov = final.map(CODES)
print(f"reproduced: {n_1487} cut, {len(final)} final in {final.nunique()} provinces")

# ---- the k = 18 height interval on the full tree --------------------------------
n = n_1487
h_lo, h_hi = Z[n - 19, 2], Z[n - 18, 2]
heights = {"lo": h_lo + 1e-12, "mid": 0.5 * (h_lo + h_hi), "hi": h_hi - 1e-12}
for name, h in heights.items():
    ari = adjusted_rand_score(lab18, cut_h(Z, robust, h))
    print(f"height {name} = {h:.6f}: ARI vs k=18 on full tree {ari:.6f}")
print(f"k=18 interval [{h_lo:.6f}, {h_hi:.6f}), width {h_hi - h_lo:.6f}; "
      f"top merges: " + ", ".join(f"{x:.5f}" for x in Z[-25:, 2][::-1]))

# ---- tree diagnostic ------------------------------------------------------------
parent, members = {}, {i: [i] for i in range(n)}
for j, (a, b, h, c) in enumerate(Z):
    node = n + j
    a, b = int(a), int(b)
    parent[a] = parent[b] = (node, h)
    members[node] = members[a] + members[b]
height = {i: 0.0 for i in range(n)} | {n + j: Z[j, 2] for j in range(len(Z))}
pos = {s: i for i, s in enumerate(robust)}
lab18_by_pos = lab18.values
tree_rows = []
for pid, code in CODES.items():
    leaves = sorted(pos[s] for s in final.index[final == pid])
    node = leaves[0]
    while len(members[node]) < len(leaves):
        node = parent[node][0]
    assert sorted(members[node]) == leaves, code
    par, h_par = parent[node]
    own = set(leaves)
    sib = [x for x in members[par] if x not in own]
    sib_lab = pd.Series(lab18_by_pos[sib]).map(lambda c: CODES.get(c, f"dropped{c}"))
    tree_rows.append({"province": code, "n": len(leaves), "root_height": height[node],
                      "join_height": h_par, "join_minus_cut_mid": h_par - heights["mid"],
                      "sibling_n": len(sib),
                      "sibling": "; ".join(f"{k} {v}" for k, v in sib_lab.value_counts().items())})
tree = pd.DataFrame(tree_rows).sort_values("join_height")
tree.to_csv(outdir / "tree_joins.tsv", sep="\t", index=False, float_format="%.6f")

# ---- paired resamples -----------------------------------------------------------
rng = np.random.default_rng(seed)
m = int(round(0.8 * n_1487))
thr = 20 * 0.8
runs, jac = [], []
for b in range(B):
    s = np.sort(rng.choice(n_1487, size=m, replace=False))
    idx = robust[s]
    Zs = upgma(d1487.iloc[s, s])
    cuts = {"k18": cut(Zs, idx, 18)} | {f"h_{k}": cut_h(Zs, idx, h) for k, h in heights.items()}
    orig_in_s = final.index.intersection(idx)
    for cname, lb in cuts.items():
        vc = lb.value_counts()
        kept = vc[vc > thr].index
        lb_kept = lb[lb.isin(kept)]
        both = lb_kept.index.intersection(final.index)
        runs.append({"resample": b, "cut": cname, "n_clusters_total": lb.nunique(),
                     "n_clusters_kept": len(kept), "n_kept": len(lb_kept),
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
            jac.append({"resample": b, "cut": cname, "province": code, "n_in_sub": len(p),
                        "jaccard": best,
                        "best_cluster_size": len(new_sets.get(best_c, ()))})
runs = pd.DataFrame(runs)
jac = pd.DataFrame(jac)
runs.to_csv(outdir / "height_resamples.tsv", sep="\t", index=False, float_format="%.5f")
jac.to_csv(outdir / "height_jaccard_long.tsv", sep="\t", index=False, float_format="%.5f")

# check the k18 rows against the earlier run
prev = HUB.parent / "mhrz_revision/revision/results/r1_6/stability_resamples.tsv"
if prev.exists():
    p = pd.read_csv(prev, sep="\t")
    k18 = runs[runs["cut"] == "k18"].reset_index(drop=True)
    print(f"k18 rows match earlier run: max |dARI| "
          f"{np.abs(k18['ari'].values - p['ari'].values).max():.2e}")

agg = runs.groupby("cut").agg(
    ari_mean=("ari", "mean"), ari_median=("ari", "median"),
    ari_q05=("ari", lambda s: s.quantile(0.05)), ari_min=("ari", "min"),
    clusters_kept_median=("n_clusters_kept", "median"),
    frac_10_kept=("n_clusters_kept", lambda s: (s == 10).mean()),
    frac_orig_kept=("frac_orig_kept", "mean"))
by_prov = (jac.groupby(["province", "cut"])
           .agg(jaccard_mean=("jaccard", "mean"),
                frac_ge_0_75=("jaccard", lambda s: (s >= 0.75).mean()),
                best_size_ratio_median=("best_cluster_size", "median"))
           .reset_index())
n_sub = jac.groupby("province")["n_in_sub"].median()
by_prov["best_size_ratio_median"] /= by_prov["province"].map(n_sub)
wide = by_prov.pivot(index="province", columns="cut")
wide = wide.loc[prov.value_counts().index]
agg.to_csv(outdir / "height_summary.tsv", sep="\t", float_format="%.4f")
wide.to_csv(outdir / "height_by_province.tsv", sep="\t", float_format="%.4f")
pd.set_option("display.width", 200)
print("\nper cut\n", agg.round(3).to_string())
print("\nper province, mean best-match Jaccard\n",
      wide["jaccard_mean"].round(3).to_string())
print("\nper province, share of resamples with Jaccard >= 0.75\n",
      wide["frac_ge_0_75"].round(2).to_string())
print("\nper province, median best-cluster size / own size\n",
      wide["best_size_ratio_median"].round(2).to_string())
print("\ntree joins (full 1,487 tree)\n", tree.round(5).to_string(index=False))
