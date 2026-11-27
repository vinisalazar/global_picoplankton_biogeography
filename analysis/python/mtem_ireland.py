"""Is the MTEM patch west of Ireland in Fig 1 backed by samples?

1. Training samples (unique coordinates, as the RF used them) in a NE Atlantic box,
   with their provinces.
2. Predicted provinces in the box (cos-lat weighted share) and the confidence of
   the MTEM-predicted cells there.
3. The MTEM training stations nearest to that patch (great-circle km).
4. Where the 82 MTEM samples come from (IHO sea and project), for the
   'true Mediterranean vs transitional' comment.

Usage: python mtem_ireland.py <outdir> [lat_min lat_max lon_min lon_max]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HUB = Path("/local/path/to")
XFILE = HUB / "data/models/model_data/sourmash_k_10_1487_25m_not_scaled_16270117_points_X_test.csv"
META = HUB / "data/metadata_1454_cluster_labels.csv"
COLUMN = "sourmash_k_10_1487_25m"
CODES = {0: "APLR", 2: "OTEM", 3: "STEM", 5: "SGYR", 7: "MTEM", 9: "TRLO",
         10: "CTEM", 11: "TRHI", 14: "BPLR", 16: "BALT"}
outdir = Path(sys.argv[1])
box = [float(x) for x in sys.argv[2:6]] if len(sys.argv) > 5 else [45, 62, -35, -5]
lat0, lat1, lon0, lon1 = box
outdir.mkdir(parents=True, exist_ok=True)


def haversine(lat1_, lon1_, lat2_, lon2_):
    p = np.pi / 180
    a = (np.sin((lat2_ - lat1_) * p / 2) ** 2
         + np.cos(lat1_ * p) * np.cos(lat2_ * p) * np.sin((lon2_ - lon1_) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


smd = pd.read_csv(META, index_col=0)
smd["prov"] = smd[COLUMN].map(CODES)
inbox = lambda d: d["latitude"].between(lat0, lat1) & d["longitude"].between(lon0, lon1)

st = smd.drop_duplicates("coords")
s_box = smd[inbox(smd)]
print(f"box lat {lat0}..{lat1}, lon {lon0}..{lon1}")
print(f"samples in box: {len(s_box)} ({s_box['coords'].nunique()} stations)")
print(s_box.groupby("prov").agg(samples=("coords", "size"), stations=("coords", "nunique")).to_string())
cols = ["sample_name", "prov", "latitude", "longitude", "depth", "collection_date",
        "subdivision", "IHO_Sea", "OceanTemperature", "Salinity", "Nitrate"]
cols = [c for c in cols if c in smd.columns]
s_box[cols].sort_values(["prov", "latitude"]).to_csv(outdir / "mtem_box_samples.tsv", sep="\t")

X = pd.read_csv(XFILE, usecols=["latitude", "longitude", "province", "MTEM",
                                "OceanTemperature", "Salinity", "Nitrate"])
X["province"] = X["province"].replace({"TGYR": "SGYR"})
xb = X[inbox(X)].copy()
xb["w"] = np.cos(np.deg2rad(xb["latitude"]))
share = xb.groupby("province")["w"].sum() / xb["w"].sum()
print("\npredicted share of box area\n", share.sort_values(ascending=False).round(3).to_string())
m = xb[xb["province"] == "MTEM"]
print(f"\nMTEM-predicted cells in box: {len(m)}; p(MTEM) median {m['MTEM'].median():.2f}, "
      f"IQR {m['MTEM'].quantile(.25):.2f}-{m['MTEM'].quantile(.75):.2f}; "
      f"share with p < 0.5: {(m['MTEM'] < 0.5).mean():.2f}")
print(f"MTEM cells span lat {m['latitude'].min():.1f}..{m['latitude'].max():.1f}, "
      f"lon {m['longitude'].min():.1f}..{m['longitude'].max():.1f}")

clat, clon = m["latitude"].mean(), m["longitude"].mean()
mt = st[st["prov"] == "MTEM"].copy()
mt["km_to_patch_centroid"] = haversine(clat, clon, mt["latitude"], mt["longitude"])
d_all = np.array([haversine(m["latitude"].to_numpy(), m["longitude"].to_numpy(), a, b).min()
                  for a, b in zip(mt["latitude"], mt["longitude"])]) if len(m) else np.nan
mt["km_to_nearest_patch_cell"] = d_all
near = mt.sort_values("km_to_nearest_patch_cell")[cols + ["km_to_patch_centroid", "km_to_nearest_patch_cell"]]
near.head(15).to_csv(outdir / "mtem_nearest_stations.tsv", sep="\t", float_format="%.1f")
print(f"\npatch centroid {clat:.2f}, {clon:.2f}; nearest MTEM stations\n",
      near.head(8)[["sample_name", "latitude", "longitude", "subdivision", "km_to_nearest_patch_cell"]].round(1).to_string())

env = pd.DataFrame({
    "MTEM patch cells (box)": m[["OceanTemperature", "Salinity", "Nitrate"]].median(),
    "MTEM training stations": mt[["OceanTemperature", "Salinity", "Nitrate"]].median(),
    "other cells in box": xb[xb["province"] != "MTEM"][["OceanTemperature", "Salinity", "Nitrate"]].median()})
print("\nmedian environment\n", env.round(3).to_string())
env.to_csv(outdir / "mtem_env_medians.tsv", sep="\t", float_format="%.3f")

src = smd[smd["prov"] == "MTEM"]
print("\nMTEM samples by IHO sea\n", src["IHO_Sea"].value_counts().to_string())
print("\nMTEM samples by subdivision\n", src["subdivision"].value_counts().to_string())
pd.crosstab(src["IHO_Sea"], src["subdivision"]).to_csv(outdir / "mtem_sources.tsv", sep="\t")
