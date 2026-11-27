"""Fig 3: variance per PC, number of variables, and a check of the transform.

The published Fig 3 (figures/fig_env_profile.py) applies scipy's Yeo-Johnson to raw
x + 1 for each of the 10 variables, standardises, and fits PCA with the `pca`
package. The MLE lambdas saturate for several variables (oxygen, iron, sea ice,
chlorophyll, phosphate), whose transformed values collapse to near-constants at
floating-point resolution; the `pca` package re-normalises and so scales that noise
to unit variance. This script documents that, reproduces the published numbers,
and compares two corrected preprocessings:

  published          Yeo-Johnson(x + 1) on raw values, z-score, `pca` package
  zscore             z-score only
  zscore_yeojohnson  z-score, then Yeo-Johnson (sklearn PowerTransformer, standardised)

Outputs per variant: scree (eigenvalues, ratios, cumulative, broken-stick), loadings,
and |Spearman| between its PC1-3 scores and the published ones.

Usage: python env_pca_scree.py <outdir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, yeojohnson
from sklearn.decomposition import PCA
from sklearn.preprocessing import PowerTransformer, StandardScaler

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from pca import pca  # noqa: E402

META = "/local/path/to/data/metadata_1454_cluster_labels.csv"
ENV = ["Salinity", "pH", "Nitrate", "OceanTemperature", "DissolvedMolecularOxygen",
       "Silicate", "DissolvedIron", "Phosphate", "SeaIceCover", "Chlorophyll"]
outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
p = len(ENV)
broken_stick = np.array([sum(1 / k for k in range(i, p + 1)) / p for i in range(1, p + 1)])

md = pd.read_csv(META, index_col=0)
n_samples = len(md)
md = md.drop_duplicates(subset=ENV)
data = md[ENV].values.astype(float)

# ---- published preprocessing, with diagnostics ---------------------------------
diag, cols = [], []
for i, c in enumerate(ENV):
    t, lam = yeojohnson(data[:, i] + 1)
    cols.append(t)
    diag.append({"variable": c, "lambda": lam, "raw_min": data[:, i].min(),
                 "raw_max": data[:, i].max(), "transformed_mean": t.mean(),
                 "transformed_sd": t.std(), "relative_sd": t.std() / abs(t.mean()),
                 "distinct_transformed": len(np.unique(t)),
                 "spearman_raw_vs_transformed": spearmanr(data[:, i], t)[0]})
diag = pd.DataFrame(diag).set_index("variable")
diag.to_csv(outdir / "fig3_published_transform_diagnostics.tsv", sep="\t", float_format="%.4g")
X_pub = StandardScaler().fit_transform(np.column_stack(cols))

m_pub = pca(n_components=p, normalize=True, verbose=0)
r_pub = m_pub.fit_transform(X_pub, col_labels=ENV, verbose=0)
m3 = pca(n_components=3, normalize=True, verbose=0)
r3 = m3.fit_transform(X_pub, col_labels=ENV, verbose=0)
scores_pub = r3["PC"].iloc[:, :3].to_numpy()

variants = {"published": (np.asarray(m_pub.results["variance_ratio"]), None,
                          r_pub["loadings"].T, r_pub["PC"].iloc[:, :3].to_numpy())}

Xz = StandardScaler().fit_transform(data)
Xzy = PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(Xz)
for name, X in [("zscore", Xz), ("zscore_yeojohnson", Xzy)]:
    sk = PCA().fit(X)
    load = pd.DataFrame(sk.components_.T, index=ENV, columns=[f"PC{i+1}" for i in range(p)])
    variants[name] = (sk.explained_variance_ratio_, None, load, sk.transform(X)[:, :3])

rows, loads = [], {}
for name, (vr, _, load, sc) in variants.items():
    vr = np.asarray(vr, dtype=float)
    load = pd.DataFrame(load)
    load.columns = [f"PC{i+1}" for i in range(load.shape[1])]
    loads[name] = load
    match = [abs(spearmanr(sc[:, j], scores_pub[:, j])[0]) for j in range(3)]
    for i in range(p):
        rows.append({"variant": name, "pc": f"PC{i+1}", "variance_ratio": vr[i],
                     "cumulative": vr[: i + 1].sum(), "broken_stick": broken_stick[i],
                     "above_broken_stick": vr[i] > broken_stick[i],
                     "abs_spearman_vs_published": match[i] if i < 3 else np.nan})
scree = pd.DataFrame(rows)
scree.to_csv(outdir / "fig3_pca_scree.tsv", sep="\t", index=False, float_format="%.4f")
with pd.ExcelWriter(outdir / "fig3_pca_loadings.xlsx") as xw:
    for name, load in loads.items():
        load.to_excel(xw, sheet_name=name)

pd.set_option("display.width", 200)
print(f"samples {n_samples}; unique environmental profiles {len(md)}; variables {p}")
print(f"published 3-PC fit, variance ratios: {np.round(m3.results['variance_ratio'], 4)}")
print("\npublished transform diagnostics\n", diag.round(4).to_string())
print("\nscree\n", scree.pivot(index="pc", columns="variant", values="variance_ratio")
      .reindex([f"PC{i+1}" for i in range(p)]).round(4).to_string())
print("\ncumulative\n", scree.pivot(index="pc", columns="variant", values="cumulative")
      .reindex([f"PC{i+1}" for i in range(p)]).round(4).to_string())
print("\n|Spearman| of PC1-3 scores with the published fit\n",
      scree[scree["pc"].isin(["PC1", "PC2", "PC3"])]
      .pivot(index="pc", columns="variant", values="abs_spearman_vs_published").round(3).to_string())
for name, load in loads.items():
    print(f"\nloadings PC1-PC3, {name}\n", load.iloc[:, :3].round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
x = np.arange(1, p + 1)
for ax, (name, (vr, *_)) in zip(axes, variants.items()):
    vr = np.asarray(vr, dtype=float)
    ax.bar(x, 100 * vr, color="#7f7f7f", label="Explained variance")
    ax.plot(x, 100 * np.cumsum(vr), "o-", color="k", ms=3, lw=1, label="Cumulative")
    ax.plot(x, 100 * broken_stick, "--", color="#d62728", lw=1, label="Broken-stick")
    ax.set_title(name.replace("_", " + "), fontsize=10)
    ax.set_xticks(x)
    ax.set_xlabel("Principal component")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Variance explained (%)")
axes[0].set_ylim(0, 100)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(outdir / f"fig3_pca_scree.{ext}", dpi=600)
