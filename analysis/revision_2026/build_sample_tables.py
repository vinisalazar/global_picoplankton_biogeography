"""Build per-sample sequencing depth, the outlier table, and confounder cross-tabs.

Inputs
------
argv[1]  File_S1_sample_metadata.xlsx (submitted Table S1, 2,132 rows)
argv[2]  revision/data/ena_runs_by_project.tsv (ENA filereport, one row per run)
argv[3]  revision/data/flagstat_summary.tsv (name, primary, primary_mapped, paired)
argv[4]  output directory

Outputs
-------
sample_depth.tsv     one row per Table S1 sample: runs, layout, raw read pairs/bases,
                     mean read length, post-QC reads (flagstat), percent mapped; and the
                     runs actually analysed (from the flagstat totals) with their depth
outliers_58.tsv      the <25 m samples removed during iterative clustering
crosstabs.xlsx       province against project, instrument, layout, year, season
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

s1_path, ena_path, flag_path, outdir = map(Path, sys.argv[1:5])
outdir.mkdir(parents=True, exist_ok=True)

PROVINCE_CODES = {
    "Broad Tropical": "TRLO",
    "Subtropical oceanic gyres": "SGYR",
    "Coastal temperate/Upwelling areas": "CTEM",
    "Mediterranean-like": "MTEM",
    "Pacific Equatorial divergence/countercurrent": "TRHI",
    "Baltic Sea": "BALT",
    "Subantarctic-like": "OTEM",
    "Arctic/Boreal polar": "BPLR",
    "North Atlantic Drift-like": "STEM",
    "Antarctic polar": "APLR",
}
PROVINCE_CATEGORY = {
    "APLR": "Polar", "BPLR": "Polar",
    "CTEM": "Temperate", "OTEM": "Temperate", "STEM": "Temperate", "MTEM": "Temperate",
    "TRLO": "Tropical", "TRHI": "Tropical", "SGYR": "Tropical",
    "BALT": "Baltic Sea",
}

s1 = pd.read_excel(s1_path)
ena = pd.read_csv(ena_path, sep="\t", low_memory=False)
ena = ena[ena["library_strategy"].ne("AMPLICON")]
# PRJNA588686 (HKU polar) deposited each mate file as its own run; run_alias is the original
# file name (..._R1_001.fastq.gz / ..._R2_001.fastq.gz), so the two runs of a pair share its stem
MATE_FILE = re.compile(r"_R[12]_001\.fastq\.gz$")
ena["alias_stem"] = ena["run_alias"].astype(str).str.replace(MATE_FILE, "", regex=True)
ena["split_mate"] = ena["run_alias"].astype(str).str.contains(MATE_FILE)
flag = pd.read_csv(flag_path, sep="\t", header=None,
                   names=["name", "primary", "primary_mapped", "paired"])

by_exp = ena.groupby("experiment_accession")
by_sec = ena.groupby("secondary_sample_accession")
by_alias = ena.groupby("sample_alias")
by_run = ena.set_index("run_accession")


def runs_for(sample, listed_run):
    """Return the ENA rows for every run pooled into a Table S1 sample."""
    if re.match(r"^[SED]RX\d+$", sample) and sample in by_exp.groups:
        rows = by_exp.get_group(sample)
    elif re.match(r"^[SED]RS\d+$", sample) and sample in by_sec.groups:
        rows = by_sec.get_group(sample)
    elif sample in by_alias.groups:
        rows = by_alias.get_group(sample)
    elif listed_run in by_run.index:
        rows = by_run.loc[[listed_run]].reset_index()
        if rows["split_mate"].iloc[0]:  # add the partner run holding the other mate
            r = rows.iloc[0]
            rows = ena[(ena["alias_stem"] == r["alias_stem"]) & (ena["study_accession"] == r["study_accession"])]
    else:
        return None, "not found in ENA"
    return rows, "ok"


flag_names = set(flag["name"])
flag_idx = flag.set_index("name")

# Run audit, 27 Nov 2026 (notes/mhrz-revision.md, "Run audit"): cases the flagstat
# matching below cannot resolve on its own.
RUN_OVERRIDE = {
    # every maple task used the four runs of the sister filter ERS492814 (TARA_124, 5 m)
    "ERS492821": ("ERR599036,ERR599069,ERR599080,ERR599151",
                  "analysed from the runs of sister filter ERS492814 (SAMEA2622759)"),
}
RUN_NOTE = {
    "ERS488119": "flagstat covers ERR594288 only; the traces show a second mapping (T2) "
                 "without flagstat, so the signature may include ERR594316 or ERR594317",
}
QC_FIT = (0.80, 1.005)  # post-QC reads / raw reads for a file to be assigned to a run


def postqc_for(sample, rows, listed):
    """Post-QC reads from flagstat, and the runs they came from.

    Files are {sample}_T<n> (one maple row for the sample) and {sample}_{run}_T<n> (one row
    per run). Rules, from the survey of every included sample with more than one file:
      - identical totals are the same reads mapped twice: count once;
      - split-mate runs (PRJNA588686): a file above 1.5x the per-mate read count holds both
        mates and makes any single-mate file redundant; otherwise distinct single-mate
        files are the two mates and are summed;
      - otherwise distinct files are distinct runs and are summed.
    Each sample-level file is assigned to the unclaimed run whose raw reads it fits
    (post-QC / raw in QC_FIT).
    Returns (post-QC reads, mapped reads, source, runs analysed, files used).
    """
    pat = re.compile(rf"{re.escape(sample)}(?:_([SED]RR\d+))?_T\d+")
    files = sorted(n for n in flag_names if pat.fullmatch(n))
    if not files:
        return np.nan, np.nan, "missing", None, ""
    seen, used = set(), []
    for n in files:  # run-level names sort before _T<n>, so a duplicate keeps its run name
        t = flag_idx.at[n, "primary"]
        if t not in seen:
            seen.add(t)
            used.append(n)
    split = rows is not None and bool(rows["split_mate"].all())
    runs = set()
    if split:
        per_mate = rows["read_count"].max()
        pooled = [n for n in used if flag_idx.at[n, "primary"] > 1.5 * per_mate]
        if pooled:
            used = pooled[:1]
        if pooled or len(used) >= 2:
            runs = set(rows["run_accession"])
        else:  # one mate only: the run named in the file, else the listed run
            runs = {pat.fullmatch(used[0]).group(1) or listed}
    elif rows is not None:
        mates = (rows["library_layout"] == "PAIRED").map({True: 2, False: 1})
        expected = dict(zip(rows["run_accession"], rows["read_count"] * mates))
        for n in used:
            run = pat.fullmatch(n).group(1)
            if run:
                runs.add(run)
        for n in used:
            if pat.fullmatch(n).group(1):
                continue
            t = flag_idx.at[n, "primary"]
            fits = {r: t / e for r, e in expected.items()
                    if r not in runs and QC_FIT[0] < t / e <= QC_FIT[1]}
            if not fits and len(expected) == 1:  # one run: the floor is not needed
                r, e = next(iter(expected.items()))
                if r not in runs and t / e <= QC_FIT[1]:
                    fits = {r: t / e}
            if fits:
                runs.add(max(fits, key=fits.get))
            else:
                runs = None
                break
    else:
        runs = None
    sub = flag_idx.loc[used]
    source ="+".join(sorted({"run" if pat.fullmatch(n).group(1) else "sample" for n in used}))
    return (sub["primary"].sum(), sub["primary_mapped"].sum(), source,
            runs, ",".join(n[len(sample):] for n in used))


records = []
for _, row in s1.iterrows():
    sample, listed = str(row["Sample name"]), str(row["SRA run"])
    rows, status = runs_for(sample, listed)
    postqc, mapped, flag_source, analysed, flag_files = postqc_for(sample, rows, listed)
    note = RUN_NOTE.get(sample, "")
    if sample in RUN_OVERRIDE:
        analysed, note = set(RUN_OVERRIDE[sample][0].split(",")), RUN_OVERRIDE[sample][1]
    rec = {
        "Sample name": sample,
        "Listed SRA run": listed,
        "ENA status": status,
        "Post-QC reads (flagstat)": postqc,
        "Percent mapped": 100 * mapped / postqc if postqc and postqc == postqc else np.nan,
        "Flagstat source": flag_source,
        "Flagstat files": flag_files,
    }
    if analysed:
        a = ena[ena["run_accession"].isin(analysed)]
        a_mates = (a["library_layout"] == "PAIRED").map({True: 2, False: 1})
        a_reads = a["read_count"].sum()
        if a["split_mate"].all():
            a_mates, a_reads = 1, (a["read_count"].max() if len(a) == 2 else a_reads)
            if len(a) == 1:
                note = note or "one mate only"
        a_bases = a["base_count"].sum()
        a_len = a_bases / (a["read_count"] * a_mates).sum()
        if len(a) != len(analysed):
            note = (note + "; " if note else "") + "analysed run missing from ENA table"
        if listed not in analysed and sample not in RUN_OVERRIDE:
            note = (note + "; " if note else "") + f"listed run {listed} not analysed"
        rec.update({
            "Runs analysed": ",".join(sorted(analysed)),
            "Number of runs analysed": len(analysed),
            "Raw reads or read pairs analysed": a_reads,
            "Raw bases analysed": a_bases,
            "Mean read length analysed (bp)": a_len,
        })
    rec["Run note"] = note
    if rows is not None:
        layout = "/".join(sorted(set(rows["library_layout"].astype(str))))
        mates = 2 if layout == "PAIRED" else 1
        reads = rows["read_count"].sum()
        bases = rows["base_count"].sum()
        if rows["split_mate"].all() and len(rows) == 2:  # one run per mate: read_count is per mate
            layout, reads = "PAIRED (one run per mate)", rows["read_count"].max()
        rec.update({
            "Runs pooled": ",".join(rows["run_accession"].astype(str)),
            "Number of runs": len(rows),
            "Library layout": layout,
            "ENA instrument": "/".join(sorted(set(rows["instrument_model"].astype(str)))),
            "Raw reads or read pairs (ENA)": reads,
            "Raw bases (ENA)": bases,
            "Mean read length (bp)": bases / (reads * mates) if reads else np.nan,
        })
    records.append(rec)

depth = pd.DataFrame.from_records(records)
s1["Province code"] = s1["Proposed province description"].map(PROVINCE_CODES)
s1["Province category"] = s1["Province code"].map(PROVINCE_CATEGORY)
full = s1.merge(depth, on="Sample name", how="left")
full.to_csv(outdir / "sample_depth.tsv", sep="\t", index=False)

inc = full[full["Included in final analysis"]]
print("Province counts (included):")
print(inc["Province code"].value_counts().to_string())
print("Sum:", inc["Province code"].notna().sum())
print("\nENA status:", full["ENA status"].value_counts().to_dict())
print("Flagstat source:", full["Flagstat source"].value_counts().to_dict())
print("Included without runs analysed:",
      inc.loc[inc["Runs analysed"].isna(), "Sample name"].tolist())
fewer = inc[inc["Number of runs analysed"] < inc["Number of runs"]]
print(f"Included with fewer runs analysed than in ENA: {len(fewer)}")
print(fewer[["Sample name", "Division", "Runs pooled", "Runs analysed"]].to_string(index=False))
print("Run notes (included):")
print(inc.loc[inc["Run note"].ne(""), ["Sample name", "Run note"]].to_string(index=False))
print("\nRaw bases analysed per included sample (Gbp):")
print((inc["Raw bases analysed"] / 1e9).describe().round(2).to_string())
print("Layout (included):", inc["Library layout"].value_counts(dropna=False).to_dict())

print("\nRaw bases per included sample (Gbp):")
print((inc["Raw bases (ENA)"] / 1e9).describe().round(2).to_string())
print("Total raw bases, all 2,132 samples (Tbp):", round(full["Raw bases (ENA)"].sum() / 1e12, 2))
print("Total raw bases, 1,454 included (Tbp):", round(inc["Raw bases (ENA)"].sum() / 1e12, 2))

groups = [g["Raw bases (ENA)"].dropna().values for _, g in inc.groupby("Province code")]
kw = stats.kruskal(*groups)
print(f"\nKruskal-Wallis, raw bases by province: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
print((inc.groupby("Province code")["Raw bases (ENA)"].median() / 1e9).round(2).to_string())

# The 58 samples shallower than 25 m that were removed as clustering outliers
shallow = full[full["Depth"] < 25]
outliers = shallow[~shallow["Included in final analysis"]]
print(f"\nShallower than 25 m: {len(shallow)}; removed as outliers: {len(outliers)}")
out_cols = ["Sample name", "Listed SRA run", "Division", "Subdivision", "BioProject", "Latitude",
            "Longitude", "Collection date", "Depth", "Instrument", "Library layout",
            "Raw reads or read pairs (ENA)", "Raw bases (ENA)", "Mean read length (bp)",
            "Post-QC reads (flagstat)", "Percent mapped", "Longhurst province code"]
outliers[out_cols].to_csv(outdir / "outliers_58.tsv", sep="\t", index=False)
print(outliers["Division"].value_counts().to_string())
print("Outlier raw bases (Gbp) vs included:")
print(pd.DataFrame({
    "outliers": (outliers["Raw bases (ENA)"] / 1e9).describe(),
    "included": (inc["Raw bases (ENA)"] / 1e9).describe(),
}).round(2).to_string())
mw = stats.mannwhitneyu(outliers["Raw bases (ENA)"].dropna(), inc["Raw bases (ENA)"].dropna())
print(f"Mann-Whitney outliers vs included raw bases: p = {mw.pvalue:.2e}")

# Confounder cross-tabs
dates = pd.to_datetime(inc["Collection date"], errors="coerce")
inc = inc.assign(Year=dates.dt.year)
month = dates.dt.month
south = inc["Latitude"] < 0
season_n = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
flip = {"Winter": "Summer", "Summer": "Winter", "Spring": "Autumn", "Autumn": "Spring"}
season = month.map(season_n)
season = season.where(~south, season.map(flip))
inc = inc.assign(Season=season)
with pd.ExcelWriter(outdir / "crosstabs.xlsx") as xl:
    for col in ["Division", "Instrument", "Library layout", "Year", "Season"]:
        ct = pd.crosstab(inc[col].fillna("unknown"), inc["Province code"], margins=True)
        ct.to_excel(xl, sheet_name=col.replace(" ", "_"))
        if col in ("Division", "Instrument"):
            chi2, p, dof, _ = stats.chi2_contingency(ct.iloc[:-1, :-1])
            v = np.sqrt(chi2 / (ct.iloc[:-1, :-1].values.sum() * (min(ct.shape) - 2)))
            print(f"{col}: Cramer's V = {v:.2f}")
        print(f"{col}: provinces with samples from >1 level:",
              int((pd.crosstab(inc[col], inc["Province code"]) > 0).sum(axis=0).gt(1).sum()), "of 10")
