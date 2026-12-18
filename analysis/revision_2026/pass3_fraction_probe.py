"""Pass 3 probe (28 Nov): is the CTEM boundary a size-fraction effect?

Mean 1 - Jaccard between province x protocol groups, within-province protocol contrasts,
cophenetic heights between provinces, and the projects behind CTEM (Tara splits between
CTEM and MTEM under one protocol). Published labels and matrix. Light, one core.
Usage (from the project root): python revision/scripts/pass3_fraction_probe.py > revision/results/pass3/fraction_probe.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
sys.path.insert(0, "revision/scripts")
import k25_common as kc
ORDER = ["BPLR", "BALT", "CTEM", "OTEM", "STEM", "MTEM", "SGYR", "TRHI", "TRLO", "APLR"]
s1 = pd.read_excel("manuscript/Review/current_pass3/File_S1_sample_metadata_rev.xlsx", sheet_name=0)
f = s1[s1["Included in final analysis"] == True].copy()
md = kc.metadata(); D = kc.load_matrix("v1", md)
n2i = pd.Series(md.index, index=md["sample_name"])
f["mid"] = n2i.reindex(f["Sample name"].values).values
f = f.dropna(subset=["mid"]).set_index("mid")
print(len(f), "samples;", [c for c in f.columns][:40])
P = f["Proposed province code"]; F = f["Size fraction"]
Dm = D.loc[f.index, f.index]
def mean_d(a, b):
    m = Dm.loc[a, b].values
    if a is b or (len(a) == len(b) and (a == b).all()):
        iu = np.triu_indices(len(a), 1); return m[iu].mean() if len(a) > 1 else np.nan
    return m.mean()
grp = {}
for p in ORDER:
    for fr, tag in [("fractionated", "pf"), ("whole water", "ww")]:
        ix = f.index[(P == p) & (F == fr)]
        if len(ix) >= 4: grp[f"{p}.{tag}"] = ix
names = list(grp)
M = pd.DataFrame([[mean_d(grp[a], grp[b]) for b in names] for a in names], index=names, columns=names)
pd.set_option("display.width", 250)
print("\nmean 1-J between province x protocol groups (n>=4); diagonal = within")
print(M.round(4).to_string())
print("\ngroup sizes", {k: len(v) for k, v in grp.items()})
# protocol effect within provinces holding both
print("\nwithin-province protocol contrast: between-protocol minus mean of the two within")
for p in ORDER:
    a, b = f"{p}.pf", f"{p}.ww"
    if a in grp and b in grp:
        print(f"  {p}: pf-pf {M.loc[a,a]:.4f}  ww-ww {M.loc[b,b]:.4f}  pf-ww {M.loc[a,b]:.4f}  excess {M.loc[a,b]-(M.loc[a,a]+M.loc[b,b])/2:.4f}")
print("\nbetween-province contrasts (excess over mean within):")
for a, b in [("CTEM.pf","OTEM.ww"),("CTEM.pf","STEM.ww"),("OTEM.ww","STEM.ww"),("CTEM.pf","MTEM.pf"),("CTEM.pf","MTEM.ww"),
             ("OTEM.ww","MTEM.ww"),("OTEM.ww","MTEM.pf"),("STEM.ww","MTEM.ww"),("STEM.ww","MTEM.pf"),("CTEM.pf","BALT.pf"),("CTEM.pf","BALT.ww"),
             ("CTEM.pf","BPLR.pf"),("OTEM.ww","BPLR.ww"),("OTEM.ww","BPLR.pf")]:
    if a in grp and b in grp:
        print(f"  {a} vs {b}: {M.loc[a,b]:.4f}  excess {M.loc[a,b]-(M.loc[a,a]+M.loc[b,b])/2:.4f}")
# tree: cophenetic height between provinces
Z = linkage(squareform(Dm.values, checks=False), "average")
C = pd.DataFrame(squareform(cophenet(Z)), index=f.index, columns=f.index)
pc = pd.DataFrame([[np.median(C.loc[f.index[P==a], f.index[P==b]].values) for b in ORDER] for a in ORDER], index=ORDER, columns=ORDER)
print("\nmedian cophenetic height between provinces (UPGMA, 1454):")
print(pc.round(4).to_string())
# the minority-protocol samples
for p, fr in [("CTEM","whole water"),("SGYR","fractionated"),("APLR","fractionated")]:
    ix = f.index[(P==p)&(F==fr)]
    print(f"\n{p} {fr}:", f.loc[ix, [c for c in ["Sample name","BioProject","IHO Sea","Latitude","Longitude"] if c in f.columns]].to_string())
# prefiltered samples outside CTEM in temperate zone; whole water vs prefilter by BioProject for temperate provinces
t = f[P.isin(["CTEM","OTEM","STEM","MTEM"])]
print("\ntemperate provinces: BioProject x province x fraction")
print(pd.crosstab([t["BioProject"], t["Size fraction"]], t["Proposed province code"]).to_string())
print("\nIHO Sea x province (temperate, top)")
print(pd.crosstab(t["IHO Sea"], [t["Proposed province code"], t["Size fraction"]]).to_string())
P = "Proposed province code"; f = s1[s1["Included in final analysis"] == True].copy()
tara = f[f["BioProject"].isin(["PRJEB1787", "PRJEB1788", "PRJEB9740"])]
print(pd.crosstab(tara["BioProject"], tara[P]).to_string())
c = tara[tara[P].isin(["CTEM", "MTEM"])]
print(c[["Sample name", "BioProject", P, "IHO Sea", "Latitude", "Longitude", "Size fraction"]].sort_values([P, "Latitude"]).to_string())
ct = f[f[P] == "CTEM"].copy()
ct["proj"] = ct["BioProject"].str.replace(r"\d{3}$", "xxx", regex=True)
print(ct.groupby(["proj", "IHO Sea"]).agg(n=("Sample name", "size"), lat=("Latitude", "median"), lon=("Longitude", "median")).to_string())
for col in ["Division", "Subdivision"]:
    print(pd.crosstab(f[f[P].isin(["CTEM","OTEM","STEM","MTEM"])][col], f[P]).loc[:, ["CTEM","OTEM","STEM","MTEM"]].to_string())
p = f[f["BioProject"] == "PRJEB22997"]
print(pd.crosstab(p[P], p["Size fraction"]).to_string())
