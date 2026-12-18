"""Figure 1 for the revision, from the saved 16,270,117-point RF prediction.

Reuses plot_models() from the repo's figures/fig_world_atlas.py (built copy with
Spartan paths), so the dendrogram, sample markers, currents and legend are drawn as
in the published figure. Fixes: SGYR for TGYR, MTEM count 82 (both in plotting_utils).

Variants
  fixes    published style: point alpha = p^2 of the predicted province
  hatched  full-opacity colour; diagonal hatching where the predicted province has
           p < THRESH (fewer than half the trees agree). Avoids the low-alpha dark
           shade being read as its light tab20 partner (TRLO/SGYR, BPLR/APLR,
           OTEM/STEM), which the reviewer's opacity comment points at.
  hatched_print  as hatched, with hatching sized for the journal page: the PDF is about
           33 in wide and is reduced about 4.7x to page width, so '////' at 0.8 pt
           (about 5 pt spacing) would print as a faint grey tint; '//' at 3 pt prints at
           about 2 pt spacing with 0.6 pt lines.

Also writes the share of ocean cells below THRESH per predicted province (cos-lat
weighted), for the response.

Usage: python fig1_world_atlas_rev.py <build> <outdir> <variant> [fmt[,fmt...]] [dpi]
  fmt defaults to pdf and dpi to 300 (rasterised layers in the PDF, pixels in a PNG).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

build, outdir, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
fmt = sys.argv[4] if len(sys.argv) > 4 else "pdf"
dpi = int(sys.argv[5]) if len(sys.argv) > 5 else 300
sys.path.insert(0, str(build / "scripts"))
sys.path.insert(0, str(build / "figures"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import fig_world_atlas as fwa  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from plotting_utils import palettes  # noqa: E402

HUB = Path("/data/gpfs/projects/punim1989/biogo-hub")
XFILE = HUB / "data/models/model_data/sourmash_k_10_1487_25m_not_scaled_16270117_points_X_test.csv"
META = HUB / "provinces_final/data/metadata_1454_cluster_labels.csv"
COLUMN = "sourmash_k_10_1487_25m"
THRESH = 0.5
outdir.mkdir(parents=True, exist_ok=True)

pal = palettes["k_10"]
labels = [v["label"] for v in pal.values()]
smd = pd.read_csv(META, index_col=0)
smd[COLUMN] = smd[COLUMN].map({k: v["label"] for k, v in pal.items()})
assert smd[COLUMN].notna().all()

fwa.print_with_timestamp("Loading predictions.")
cols = ["latitude", "longitude", "province"] + [("TGYR" if l == "SGYR" else l) for l in labels]
X = pd.read_csv(XFILE, usecols=cols).rename(columns={"TGYR": "SGYR"})
X["province"] = X["province"].replace({"TGYR": "SGYR"})
P = X[labels].to_numpy()
X["p_pred"] = P[np.arange(len(X)), [labels.index(p) for p in X["province"]]]
assert np.allclose(X["p_pred"], P.max(axis=1)), "predicted class is not the argmax"
X["color"] = X["province"].map({v["label"]: v["color"] for v in pal.values()})
fwa.print_with_timestamp(f"{len(X)} cells; predicted p < {THRESH}: {(X['p_pred'] < THRESH).mean():.3%}")

# share of low-confidence ocean area per predicted province (cos-lat weighted)
w = np.cos(np.deg2rad(X["latitude"]))
low = X["p_pred"] < THRESH
tab = pd.DataFrame({"province": X["province"], "w": w, "w_low": w * low})
tab = tab.groupby("province")[["w", "w_low"]].sum()
tab["area_share"] = tab["w"] / tab["w"].sum()
tab["low_conf_share"] = tab["w_low"] / tab["w"]
tab = tab.drop(columns=["w", "w_low"]).sort_values("area_share", ascending=False)
tab.loc["all"] = [1.0, (w * low).sum() / w.sum()]
tab.to_csv(outdir / "fig1_prediction_confidence.tsv", sep="\t", float_format="%.4f")
print(tab.round(4).to_string())

X["alpha"] = X["p_pred"] ** 2 if variant == "fixes" else 1.0

# draw with the repo function but keep the figure open to add the hatching layer
saved = {}
plt_show, plt_tight = plt.show, plt.tight_layout
plt.show = lambda *a, **k: saved.setdefault("fig", plt.gcf())
plt.tight_layout = lambda *a, **k: None
fwa.plot_models(model_data=X, model_name=f"fig1_{variant}", sample_metadata=smd,
                col_name=COLUMN, markersize=0.02, alpha=0.5, central_longitude=0,
                save=False, sample_plot=0, figsize=(40, 40), color_category="province",
                add_gridlines=True, markersize_sample=20, currents=True)
plt.show, plt.tight_layout = plt_show, plt_tight
fig = saved["fig"]
ax_map = [a for a in fig.axes if hasattr(a, "projection")][0]

HATCH = {"hatched": ("////", 0.8), "hatched_print": ("//", 3.0)}
if variant in HATCH:
    hatch, hatch_lw = HATCH[variant]
    fwa.print_with_timestamp("Adding low-confidence hatching.")
    lat_u, lat_i = np.unique(X["latitude"].to_numpy(), return_inverse=True)
    lon_u, lon_i = np.unique(X["longitude"].to_numpy(), return_inverse=True)
    grid = np.zeros((len(lat_u), len(lon_u)), dtype=np.float32)
    grid[lat_i, lon_i] = low.to_numpy().astype(np.float32)
    plt.rcParams["hatch.linewidth"] = hatch_lw
    plt.rcParams["hatch.color"] = "#3a3a3a"
    cs = ax_map.contourf(lon_u, lat_u, grid, levels=[0.5, 1.5], colors="none",
                         hatches=[hatch], transform=ccrs.PlateCarree(), zorder=1)
    cs.set_rasterized(True)
    leg = ax_map.legend(handles=[Patch(facecolor="white", edgecolor="#3a3a3a", hatch=hatch,
                                       label=f"Predicted with $p < {THRESH}$")],
                        loc="lower left", fontsize=30, framealpha=1)
    leg.set_zorder(5)

for ext in fmt.split(","):
    outfile = outdir / f"fig1_worldmap_{variant}.{ext}"
    fwa.print_with_timestamp(f"Saving {outfile} at {dpi} dpi.")
    fig.savefig(outfile, dpi=dpi, bbox_inches="tight")
