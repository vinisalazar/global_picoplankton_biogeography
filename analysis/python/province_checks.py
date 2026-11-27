"""Checks behind the statements on size-fraction protocol and on SGYR and STEM.

All on the published labels and the published distance matrix. About a minute on one core.

  A  province x size-fraction protocol: cross-tab, Cramer's V (chi-square without continuity
     correction, V = sqrt(chi2 / (n (min(r, c) - 1)))), MTEM by region and protocol, and mean
     1 - Jaccard from the whole-water MTEM samples to prefiltered MTEM, to STEM and to OTEM.
  B  random forest with the Supplementary Figure 4 protocol (9 folds x 10 repeats, same
     hyperparameters): confusion of SGYR and STEM with their sister provinces, for ten classes
     and for eight (SGYR in TRLO, STEM in MTEM).
  C  the final tree (1,487 samples) cut at k = 8..24, keeping clusters with more than 20
     samples: which provinces stay separate at each k.
  D  silhouette widths and 100 x 80% resampling (keep > 16) for ten and for eight provinces.

Usage: python province_checks.py <outdir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, confusion_matrix, silhouette_samples
from sklearn.model_selection import RepeatedStratifiedKFold

DATA = Path("/local/path/to/data")
META = DATA / "metadata_2132.csv"
DIST = DATA / "distances/sourmash.csv"
SAVED = DATA / "clustering/sourmash_k_10_1487_25m.csv"
MD1454 = DATA / "metadata_1454_cluster_labels.csv"
S1 = Path("/local/path/to/File_S1_sample_metadata.xlsx")  # revised File S1 (Figshare), with the Size fraction column
LABEL = "sourmash_k_10_1487_25m"
CODES = {0: "APLR", 2: "OTEM", 3: "STEM", 5: "SGYR", 7: "MTEM", 9: "TRLO",
         10: "CTEM", 11: "TRHI", 14: "BPLR", 16: "BALT"}
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
ENV = ("Salinity Nitrate OceanTemperature DissolvedMolecularOxygen Silicate pH DissolvedIron "
       "Phosphate SeaIceCover Chlorophyll").split()
ORDER = ["BPLR", "BALT", "CTEM", "OTEM", "STEM", "MTEM", "SGYR", "TRHI", "TRLO", "APLR"]
MED_RE = "Mediterranean|Adriatic|Ionian|Aegean|Tyrrhenian|Ligurian|Alboran|Balearic"
MERGE8 = {"SGYR": "TRLO", "STEM": "MTEM"}
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.append(s)


def upgma(d):
    return linkage(squareform(d.values, checks=False), method="average")


def cascade(df, md):
    """analysis/ipynb/clustering.ipynb, cells 33-49: depth < 25 m, k = 6 (drop clusters < 10),
    tropical subtree at k = 14 (drop < 10). Returns the 1,487 samples and their UPGMA tree."""
    shallow = md.index[md["depth"] < 25].intersection(df.index)
    d = df.loc[shallow, shallow]
    lb = pd.Series(cut_tree(upgma(d), 6)[:, 0], index=d.index)
    vc = lb.value_counts()
    lb[lb.isin(vc[vc < 10].index)] = 99
    tid = lb[lb != 99].value_counts().idxmax()
    sub = lb.index[lb == tid]
    lb.loc[sub] = pd.Series(cut_tree(upgma(d.loc[sub, sub]), 14)[:, 0], index=sub) + 20
    vc = lb.value_counts()
    robust = lb.index[lb.isin(vc[vc >= 10].index)]
    return robust, upgma(df.loc[robust, robust])


def cut(Z, index, k, keep_gt=20):
    """Cut the tree at k and keep clusters with more than keep_gt samples."""
    lb = pd.Series(cut_tree(Z, k)[:, 0], index=index)
    vc = lb.value_counts()
    return lb[lb.isin(vc[vc > keep_gt].index)]


def cramers_v(ct):
    chi = chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1))))


# ------------------------------------------------------------------ A size fraction
s1 = pd.read_excel(S1, sheet_name=0)
f = s1[s1["Included in final analysis"] == True].copy()  # noqa: E712
assert len(f) == 1454
known = f[f["Size fraction"].isin(["whole water", "fractionated"])]
ct = pd.crosstab(known["Proposed province code"], known["Size fraction"]).reindex(ORDER)
ct.to_csv(OUT / "province_by_size_fraction.tsv", sep="\t")
say("A. province x size fraction (1453 samples with a documented protocol)")
say(ct.to_string())
say(f"   Cramer's V = {cramers_v(ct):.3f}")
temp = ct.loc[["CTEM", "MTEM", "OTEM", "STEM"]]
say(f"   temperate provinces only: V = {cramers_v(temp):.3f}")
mt = f[f["Proposed province code"] == "MTEM"].copy()
mt["region"] = np.where(mt["IHO Sea"].astype(str).str.contains(MED_RE), "Mediterranean", "outside")
say("   MTEM by region and fraction:")
say(pd.crosstab(mt["region"], mt["Size fraction"]).to_string())
say("   MTEM whole-water samples by BioProject:",
    mt[mt["Size fraction"] == "whole water"]["BioProject"].value_counts().to_dict())

md = pd.read_csv(META, index_col=0)
pub = pd.read_csv(SAVED, index_col=0)[LABEL].map(CODES)
D = pd.read_csv(DIST, index_col=0)
n2i = pd.Series(md.index, index=md["sample_name"])
name_col = "Sample name"
ids = n2i.reindex(f[name_col].values)
if ids.isna().any():  # File S1 may carry accessions in another column
    say("   (sample names not all matched to the matrix index:", int(ids.isna().sum()), "missing)")
f["mid"] = ids.values
fm = f.dropna(subset=["mid"]).set_index("mid")
ww_mtem = fm.index[(fm["Proposed province code"] == "MTEM") & (fm["Size fraction"] == "whole water")]
pf_mtem = fm.index[(fm["Proposed province code"] == "MTEM") & (fm["Size fraction"] == "fractionated")]
stem = fm.index[fm["Proposed province code"] == "STEM"]
otem = fm.index[fm["Proposed province code"] == "OTEM"]
if len(ww_mtem):
    to_pf = D.loc[ww_mtem, pf_mtem].mean(axis=1)
    to_stem = D.loc[ww_mtem, stem].mean(axis=1)
    to_otem = D.loc[ww_mtem, otem].mean(axis=1)
    say(f"   {len(ww_mtem)} whole-water MTEM samples: mean 1 - J to prefiltered MTEM {to_pf.mean():.4f}, "
        f"to STEM (all whole water) {to_stem.mean():.4f}, to OTEM (all whole water) {to_otem.mean():.4f}; "
        f"closer to prefiltered MTEM than to STEM in {(to_pf < to_stem).sum()} of {len(ww_mtem)}")

# ------------------------------------------------------------------ B random forest
md1454 = pd.read_csv(MD1454, index_col=0)
d = md1454.drop_duplicates("coords")
X, y10 = d[ENV], d[LABEL].map(CODES)
RF = dict(n_estimators=100, random_state=100, max_depth=10, min_samples_split=5,
          min_samples_leaf=2, max_samples=0.75)


def cv_confusion(X, y, labels):
    cm = np.zeros((len(labels), len(labels)))
    acc = []
    for tr, te in RepeatedStratifiedKFold(n_splits=9, n_repeats=10, random_state=100).split(X, y):
        p = RandomForestClassifier(**RF, n_jobs=1).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        cm += confusion_matrix(y.iloc[te], p, labels=labels)
        acc.append((p == y.iloc[te].values).mean())
    return pd.DataFrame(cm, index=labels, columns=labels), np.array(acc)


cm10, acc10 = cv_confusion(X, y10, ORDER)
rec10 = cm10.div(cm10.sum(axis=1), axis=0)
rec10.round(3).to_csv(OUT / "rf_cv_recall_10.tsv", sep="\t")
say(f"\nB. random forest, Supp Fig 4 protocol, {len(X)} stations")
say(f"   ten provinces: accuracy {acc10.mean():.4f} +- {acc10.std():.4f}")
say("   recall per province:", {p: round(float(rec10.loc[p, p]), 3) for p in ORDER})
for a, b in MERGE8.items():
    say(f"   {a}: stations {int(cm10.loc[a].sum() / 10)}, predicted as {a} {rec10.loc[a, a]:.3f}, "
        f"as {b} {rec10.loc[a, b]:.3f}; {b} predicted as {a} {rec10.loc[b, a]:.3f}")
    two = cm10.loc[[a, b], [a, b]]
    say(f"      within the pair {a}/{b}: {np.trace(two.values) / two.values.sum():.3f} assigned to the right one")
y8 = y10.replace(MERGE8)
o8 = [p for p in ORDER if p not in MERGE8]
cm8, acc8 = cv_confusion(X, y8, o8)
say(f"   eight provinces: accuracy {acc8.mean():.4f} +- {acc8.std():.4f}")

# ------------------------------------------------------------------ C tree cuts
robust, Z = cascade(D, md)
assert len(robust) == 1487
say("\nC. published final tree (1487 samples), keep > 20")
rows = []
for k in range(8, 25):
    kept = cut(Z, robust, k)
    both = kept.index.intersection(pub.index)
    tab = pd.crosstab(kept.loc[both], pub.loc[both])
    groups = sorted("+".join(sorted(tab.columns[tab.loc[cl] > 0], key=ORDER.index)) for cl in tab.index)
    rows.append({"k": k, "clusters_kept": kept.nunique(), "n_kept": len(kept), "groups": "; ".join(groups)})
    say(f"   k = {k:2d}: {kept.nunique():2d} clusters, {len(kept)} samples: {'; '.join(groups)}")
pd.DataFrame(rows).to_csv(OUT / "tree_cuts_k8_24.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ D silhouette and resampling, ten and eight provinces
lab10 = pub.loc[pub.index.intersection(robust)]
lab8 = lab10.replace(MERGE8)
Dk = D.loc[lab10.index, lab10.index].values
for name, lab in (("ten", lab10), ("eight", lab8)):
    s = pd.Series(silhouette_samples(Dk, lab.values, metric="precomputed"), index=lab.index)
    say(f"\nD. {name} provinces: mean silhouette {s.mean():.4f}, negative {100 * (s < 0).mean():.1f}%;"
        f" by province {s.groupby(lab).mean().round(3).to_dict()}")

rng = np.random.default_rng(20261127)
n = len(robust)
res = {8: {"ari": [], "jac": [], "ncl": []}, 10: {"ari": [], "jac": [], "ncl": []}}
Dr = D.loc[robust, robust]
for _ in range(100):
    idx = robust[np.sort(rng.choice(n, int(0.8 * n), replace=False))]
    Zs = upgma(Dr.loc[idx, idx])
    for nprov, lab, k in ((10, lab10, 18), (8, lab8, 16)):
        kept = cut(Zs, idx, k, keep_gt=16)
        both = kept.index.intersection(lab.index)
        res[nprov]["ari"].append(adjusted_rand_score(lab.loc[both], kept.loc[both]))
        res[nprov]["ncl"].append(kept.nunique())
        jac = {}
        for p in lab.unique():
            mem = set(lab.index[lab == p]) & set(idx)
            jac[p] = max(len(mem & set(kept.index[kept == cl])) / len(mem | set(kept.index[kept == cl]))
                         for cl in kept.unique())
        res[nprov]["jac"].append(jac)
for nprov, k in ((10, 18), (8, 16)):
    J = pd.DataFrame(res[nprov]["jac"])
    ncl = np.array(res[nprov]["ncl"])
    say(f"   resampling, {nprov} provinces (resample cut at k = {k}, keep > 16): mean ARI "
        f"{np.mean(res[nprov]['ari']):.3f} (5th pct {np.percentile(res[nprov]['ari'], 5):.3f}); exactly {nprov} "
        f"clusters in {100 * (ncl == nprov).mean():.0f}%; recovered (Jaccard > 0.5) "
        f"{(J > 0.5).mean().round(2).to_dict()}; mean Jaccard {J.mean().round(2).to_dict()}")

(OUT / "province_checks.txt").write_text("\n".join(log) + "\n")
