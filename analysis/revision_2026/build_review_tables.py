#!/usr/bin/env python
"""Revised tables for the MHRZ-D-26-00003 revision (R1 #4, #7, #10, #11; R2 confounders).

Writes, under manuscript/Review/archive/pass2/ (pass 2; pass3_tables.py derives current_pass3/ from it):

  Table_1_provinces_description_rev.xlsx   R1 #10 (MTEM 82), R1 #11 (BPLR), R2 (SGYR),
                                           Proj. Area area-weighted (verified error)
  File_S1_sample_metadata_rev.xlsx         Table S1: R1 #11 codes, names and categories,
                                           R1 #4 depth columns, run-audit corrections,
                                           size fraction
  Table_outliers_58_rev.xlsx               R1 #7
  Table_confounders_crosstabs_rev.xlsx     R2 confounders
  tables_change_log_rev.tsv                every changed cell in Table 1 and File S1

Rule (Vini, 27 Nov): minimal edits. The original workbooks are loaded with openpyxl and
edited in memory, so layout, column order, styling and wording are kept; only cells that a
reviewer point or a verified error needs are changed, and new File S1 columns are appended
after the last original column. Every change-log row names the point it answers.

Size fraction: revision/data/size_fraction.tsv (columns sample, fraction_category,
size_range_um, source) is used for every sample it lists. Samples it does not list, or all
samples if the file does not exist yet, get the project-level facts in size_fraction_fallback()
or "to verify". Rerunning picks the file up with no edits.

Usage: python revision/scripts/build_review_tables.py
"""
import re
from copy import copy
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from scipy import stats

ROOT = Path("/data/gpfs/projects/punim1989/mhrz_revision")
FILES = ROOT / "manuscript/Files"
REVIEW = ROOT / "manuscript/Review/archive/pass2"
DATA = ROOT / "revision/data"
CLUST = Path("/data/gpfs/projects/punim1989/biogo-hub/provinces_final/data/clustering")

T1_SRC = FILES / "Table_1_provinces_description.xlsx"
S1_SRC = FILES / "File_S1_sample_metadata.xlsx"
DEPTH = DATA / "sample_depth.tsv"
OUTLIERS = DATA / "outliers_58.tsv"
CROSSTABS = DATA / "crosstabs.xlsx"
ENA = DATA / "ena_runs_by_project.tsv"
FLAGSTAT = DATA / "flagstat_summary.tsv"
SIZE_FRACTION = DATA / "size_fraction.tsv"
K6_LABELS = CLUST / "sourmash_k_6_1512_25m.csv"      # 1,510 kept after the k = 6 cut
FINAL_LABELS = CLUST / "sourmash_k_10_1487_25m.csv"  # the 1,454 in ten provinces

T1_OUT = REVIEW / "Table_1_provinces_description_rev.xlsx"
S1_OUT = REVIEW / "File_S1_sample_metadata_rev.xlsx"
OUT58 = REVIEW / "Table_outliers_58_rev.xlsx"
CONF_OUT = REVIEW / "Table_confounders_crosstabs_rev.xlsx"
LOG_OUT = REVIEW / "tables_change_log_rev.tsv"

# Counts from the clustering labels (HANDOFF, "Tables"); the script checks Table S1 against them
EXPECTED = {"TRLO": 818, "SGYR": 161, "CTEM": 139, "MTEM": 82, "TRHI": 54, "BALT": 51,
            "OTEM": 43, "BPLR": 42, "STEM": 34, "APLR": 30}
CODE_FIX = {
    "BPRL": ("BPLR", "R1 #11", "typo; the text, the table footnote and Figure 1 use BPLR"),
    "TGYR": ("SGYR", "R2 (TGYR to SGYR)", "renamed to SGYR to reflect its subtropical nature"),
}
# Descriptions in the submitted Table S1, mapped to codes (R1 #11 lists the five uncoded ones)
S1_DESCRIPTION_TO_CODE = {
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
# Table 1 gives BALT the category "–"; its caption, the SI and Supp Fig 3 name Baltic Sea as
# the fourth category, so Table S1 uses that (Table 1 left as submitted; decision for Vini)
BALT_CATEGORY = "Baltic Sea"

# Run audit, 27 Nov (notes/mhrz-revision.md, "Run audit"): ERS492821 was analysed entirely
# from the four runs of its sister filter ERS492814 (TARA_124, 5 m, 0.22-3 um). Vini, 27 Nov:
# keep the sample name, BioSample and BioProject as submitted (the name joins with the v1
# matrix and cluster labels); correct only the run fields and say so in the run note.
SISTER = {"ERS492821": "ERS492814"}
ERS492821_FLAGSTAT = re.compile(r"ERS492821_ERS492814_ERR\d+_T\d+")

# Collection dates that disagree with the BioSample, mostly day/month swaps from a day-first
# parse (other agent, 27 Nov); the BioSample date wins. Rows without a corrected date (the
# HKU placeholders) stay as submitted.
DATE_FIX = DATA / "collection_date_fix.tsv"
PROJ_AREA = DATA / "proj_area_check.tsv"  # Proj. Area recount for Table 1 (other agent)

LARKIN = "doi:10.1038/s41597-021-00889-9"  # Larkin et al. 2021, Bio-GO-SHIP
BILLER = "doi:10.1038/sdata.2018.176"      # Biller et al. 2018, bioGEOTRACES, HOT/BATS
TO_VERIFY = "to verify"

S1_NEW_COLUMNS = {
    "Runs analysed": "SRA/ENA runs whose reads entered the k-mer sketches and the mapping, "
                     "taken from the mapping logs (samtools flagstat totals matched to runs).",
    "Library layout": "Layout of the runs analysed. PAIRED (one run per mate): PRJNA588686 "
                      "deposited each mate file of a pair as its own SRA run.",
    "Raw read pairs analysed": "Read pairs (ENA read_count) in the runs analysed. For the "
                               "PRJNA588686 samples, the count per mate.",
    "Raw bases analysed": "Bases (ENA base_count) in the runs analysed, both mates.",
    "Mean read length (bp)": "Raw bases analysed divided by the number of reads (pairs times "
                             "two mates).",
    "Post-QC reads": "Reads after fastp 0.23.2 (--detect_adapter_for_pe --length_required 50), "
                     "each mate counted as one read (samtools flagstat primary reads).",
    "Run note": "Corrections to the runs listed in the submitted table, and other run-level "
                "notes.",
    "Size fraction": "Whole water (no prefilter) or fractionated. Given for the 1,454 samples "
                     "in the final analysis, and for other samples only where the whole project "
                     "used one documented protocol (Bio-GO-SHIP; bioGEOTRACES and HOT/BATS).",
    "Size fraction range (µm)": "Whole water: >pore size of the collection filter. "
                                "Fractionated: collection filter to prefilter pore size.",
    "Size fraction source": "Publication (DOI) or BioSample record the size fraction is taken "
                            "from.",
}

changes = []


def log(file, sample, column, old, new, point, reason):
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)
    changes.append({"file": file, "sample": sample, "column": column, "old": fmt(old),
                    "new": fmt(new), "point": point, "reason": reason})


def blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v == "")


# ------------------------------------------------------------------ inputs
s1 = pd.read_excel(S1_SRC)
depth = pd.read_csv(DEPTH, sep="\t", low_memory=False).set_index("Sample name")
assert len(s1) == 2132 and s1["Sample name"].is_unique
assert set(depth.index) == set(s1["Sample name"]), "sample_depth.tsv and Table S1 disagree"
assert "SRX8571772" not in set(s1["Sample name"])  # 2,133rd matrix entry, not in Table S1

ena = pd.read_csv(ENA, sep="\t", low_memory=False)
ena = ena[ena["library_strategy"].ne("AMPLICON")]
ena["split_mate"] = ena["run_alias"].astype(str).str.contains(r"_R[12]_001\.fastq\.gz$")
ena = ena.drop_duplicates("run_accession").set_index("run_accession")
flag = pd.read_csv(FLAGSTAT, sep="\t", header=None,
                   names=["name", "primary", "primary_mapped", "paired"])

inc_mask = s1["Included in final analysis"].astype(bool)
s1_codes = s1["Proposed province description"].map(S1_DESCRIPTION_TO_CODE)
assert s1_codes[inc_mask].notna().all(), "an included sample has an unknown description"
assert s1_codes[~inc_mask].isna().all()
counts = s1_codes[inc_mask].value_counts().to_dict()
assert counts == EXPECTED, f"Table S1 province counts differ from the labels: {counts}"
assert sum(counts.values()) == 1454

# ------------------------------------------------------------------ Table 1
wb1 = openpyxl.load_workbook(T1_SRC)
ws1 = wb1.active
h1 = {c.value: c.column for c in ws1[1]}
C_CODE, C_DESC, C_CAT, C_N = (h1["Province"], h1["Description"], h1["Category"], h1["No. S."])
t1 = {}           # code -> (description, category) as printed in Table 1
t1_order = []
for r in range(2, ws1.max_row + 1):
    a = ws1.cell(r, C_CODE)
    if ws1.cell(r, C_DESC).value is None:  # footnote row
        continue
    old = a.value
    code = old.strip()
    if code in CODE_FIX:
        code, point, why = CODE_FIX[code]
        a.value = code
        log("Table 1", old, "Province", old, code, point, why)
    n_cell = ws1.cell(r, C_N)
    if n_cell.value != counts[code]:
        why = (f"159 is the merged temperate group (MTEM 82 + STEM 34 + OTEM 43); Table S1 and "
               f"the clustering labels have {counts[code]}" if code == "MTEM"
               else f"Table S1 has {counts[code]}")
        log("Table 1", code, "No. S.", n_cell.value, counts[code], "R1 #10", why)
        n_cell.value = counts[code]
    t1[code] = (ws1.cell(r, C_DESC).value.strip(), ws1.cell(r, C_CAT).value.strip())
    t1_order.append(code)
# old codes anywhere else in the sheet (the footnote already says BPLR)
for row in ws1.iter_rows():
    for c in row:
        if c.column == C_CODE and c.value in t1:
            continue
        if isinstance(c.value, str) and re.search(r"\b(BPRL|TGYR)\b", c.value):
            new = re.sub(r"\bBPRL\b", "BPLR", re.sub(r"\bTGYR\b", "SGYR", c.value))
            log("Table 1", c.coordinate, ws1.cell(1, c.column).value, c.value, new,
                "R1 #11 / R2 (SGYR)", "old province code")
            c.value = new
assert set(t1) == set(EXPECTED)
assert sum(ws1.cell(r, C_N).value for r in range(2, ws1.max_row + 1)
           if isinstance(ws1.cell(r, C_N).value, (int, float))) == 1454

# Proj. Area: the recount (other agent, 27 Nov) confirmed the submitted values are unweighted
# grid-cell shares; Vini: correct, since confirmed. Area-weighted (cos latitude) shares of the
# Fig 1 prediction. The cell number format (0.00%) is kept. Projected Latitude is not changed.
pa = pd.read_csv(PROJ_AREA, sep="\t").set_index("province")
assert set(pa.index) == set(EXPECTED) and abs(pa["area_weighted_share"].sum() - 1) < 1e-3
C_AREA = h1["Proj. Area (%)"]
for r in range(2, ws1.max_row + 1):
    code = ws1.cell(r, C_CODE).value
    if code not in pa.index:
        continue
    c = ws1.cell(r, C_AREA)
    assert abs(c.value - pa.at[code, "table1_value"]) < 1e-9, f"proj_area_check.tsv stale: {code}"
    new = float(pa.at[code, "area_weighted_share"])
    if c.value != new:
        log("Table 1", code, "Proj. Area (%)", f"{100 * c.value:.2f}%", f"{100 * new:.2f}%",
            "verified error: Proj. Area",
            "verified error: Proj. Area was an unweighted grid-cell share; now area-weighted "
            "(cos latitude) on the Fig 1 prediction")
        c.value = new
wb1.save(T1_OUT)

# consistency checks on cells left as submitted
area = sum(ws1.cell(r, C_AREA).value for r in range(2, ws1.max_row + 1)
           if isinstance(ws1.cell(r, C_AREA).value, float))
print(f"Table 1: Proj. Area now sums to {100 * area:.2f}%")
for row in ws1.iter_rows(min_row=2):
    for c in row:
        if isinstance(c.value, str) and re.search(r"[  ]+(\n|$)", c.value):
            print(f"Table 1: trailing space in {c.coordinate} {c.value!r} (left as submitted)")
print(f"Table 1: BALT category {t1['BALT'][1]!r}; Table S1 uses {BALT_CATEGORY!r}")

category = {code: (BALT_CATEGORY if code == "BALT" else cat) for code, (_, cat) in t1.items()}
description = {code: desc for code, (desc, _) in t1.items()}

# ------------------------------------------------------------------ File S1: per-sample values


def analysed_runs(sample):
    v = depth.at[sample, "Runs analysed"]
    return [] if blank(v) else str(v).split(",")


def layout_of(runs, sample):
    if not runs:
        return depth.at[sample, "Library layout"]
    rows = ena.loc[runs]
    if rows["split_mate"].all():
        return "PAIRED (one run per mate)"
    return "/".join(sorted(set(rows["library_layout"].astype(str))))


def ers492821_postqc():
    """Post-QC reads for ERS492821: its four per-run flagstat files are named after both
    samples (ERS492821_ERS492814_<run>_T1), which sample_depth.tsv's file pattern misses; it
    counted only _T1 and _T2, which repeat two of the four runs."""
    f = flag[flag["name"].str.fullmatch(ERS492821_FLAGSTAT)]
    per_run = set(f["primary"])
    dup = flag.loc[flag["name"].isin(["ERS492821_T1", "ERS492821_T2"]), "primary"]
    assert len(f) == 4 and len(per_run) == 4 and set(dup) <= per_run
    return int(sum(per_run))


def size_fraction_fallback(row):
    """Samples that size_fraction.tsv does not list (the excluded 678 once it exists).

    Project-level facts only (HANDOFF, "Size fraction"), written in the tsv's conventions:
    Bio-GO-SHIP and bioGEOTRACES/HOT/BATS used one whole-water protocol for every sample.
    Other excluded samples are left blank; included samples without the tsv are "to verify".
    """
    sub, div, inc = row["Subdivision"], row["Division"], bool(row["Included in final analysis"])
    if sub == "SRP278138":  # Bio-GO-SHIP, PRJNA656268
        return "whole water", ">0.22", LARKIN
    if sub in ("PRJNA385854", "PRJNA385855"):  # bioGEOTRACES, HOT/BATS
        return "whole water", ">0.2", BILLER
    if not inc:
        return "", "", ""
    if row["Sample name"] == "ERS492821":  # protocol label BACT_NUC-RNA(10L-or-10min)_W0.22-3
        return "fractionated", "0.22-3", "ENA sample metadata (ERS492814)"
    if str(div).startswith("Tara"):
        return "fractionated", "0.22-1.6 or 0.22-3 (per sample to verify)", \
            "Tara Oceans sample metadata"
    return TO_VERIFY, "", ""


sf = None
if SIZE_FRACTION.exists():
    sf = pd.read_csv(SIZE_FRACTION, sep="\t", dtype=str).fillna("")
    # keyed by the submitted sample names; accept the sister filter's name for ERS492821 too
    sf["sample"] = sf["sample"].replace({v: k for k, v in SISTER.items()})
    need = {"sample", "fraction_category", "size_range_um", "source"}
    assert need <= set(sf.columns), f"size_fraction.tsv lacks {need - set(sf.columns)}"
    assert sf["sample"].is_unique
    unknown = set(sf["sample"]) - set(s1["Sample name"])
    assert not unknown, f"size_fraction.tsv has samples not in Table S1: {sorted(unknown)[:5]}"
    sf = sf.set_index("sample")
    print(f"size_fraction.tsv: {len(sf)} samples")
else:
    print("size_fraction.tsv not found: project-level fallback only")

new_vals, sra_fix, notes_used = {}, {}, {}
for _, row in s1.iterrows():
    s = row["Sample name"]
    listed = row["SRA run"]
    runs = analysed_runs(s)
    pooled = [] if blank(depth.at[s, "Runs pooled"]) else str(depth.at[s, "Runs pooled"]).split(",")
    split = bool(runs) and bool(ena.loc[runs, "split_mate"].all())
    note = []
    # SRA run: list what was analysed where the submitted run was not, and both mates for
    # PRJNA588686 (one run per mate file)
    new_run = None
    if s in SISTER:
        new_run = ",".join(runs)
        note.append("The analysed data are the four runs of sister filter ERS492814 "
                    "(SAMEA2622759, PRJEB1787), from the same TARA_124 event (5 m, 0.22–3 µm); "
                    "the listed run ERR588857 was not analysed.")
    elif split:
        new_run = ",".join(runs)
        if len(runs) == 1:
            note.append(f"One mate analysed (run {runs[0]}); the listed run {listed}, holding "
                        f"the other mate, was not analysed.")
    elif runs and listed not in runs:
        new_run = ",".join(runs)
        note.append(f"SRA run corrected: {listed}, listed in the submitted table, was not "
                    f"analysed.")
    if new_run is not None and new_run != listed:
        sra_fix[s] = new_run
    if runs and not split and s not in SISTER and len(runs) < len(pooled):
        note.append(f"{len(runs)} of the {len(pooled)} ENA runs for this sample analysed.")
    if s == "ERS488119":
        note.append("Mapping logs cover ERR594288 only; the pipeline traces show a second "
                    "mapping without a log, so the signature may also include ERR594316 or "
                    "ERR594317.")
    if not runs:
        note.append("Runs analysed could not be matched from the mapping logs; depth not given.")
    postqc = depth.at[s, "Post-QC reads (flagstat)"]
    if s == "ERS492821":
        postqc = ers492821_postqc()
    if sf is not None and s in sf.index:
        frac = tuple(sf.loc[s, ["fraction_category", "size_range_um", "source"]])
    else:
        frac = size_fraction_fallback(row)
    v = {
        "Runs analysed": ",".join(runs) if runs else None,
        "Library layout": layout_of(runs, s),
        "Raw read pairs analysed": depth.at[s, "Raw reads or read pairs analysed"] if runs else None,
        "Raw bases analysed": depth.at[s, "Raw bases analysed"] if runs else None,
        "Mean read length (bp)": round(float(depth.at[s, "Mean read length analysed (bp)"]), 1)
        if runs else None,
        "Post-QC reads": postqc if runs else None,
        "Run note": " ".join(note) or None,
        "Size fraction": frac[0] or None,
        "Size fraction range (µm)": frac[1] or None,
        "Size fraction source": frac[2] or None,
    }
    for k in ("Raw read pairs analysed", "Raw bases analysed", "Post-QC reads"):
        if v[k] is not None and not blank(v[k]):
            v[k] = int(v[k])
    new_vals[s] = v

# ------------------------------------------------------------------ collection dates
date_fix = pd.read_csv(DATE_FIX, sep="\t", dtype=str).fillna("")
assert date_fix["sample"].is_unique and set(date_fix["sample"]) <= set(s1["Sample name"])
date_fix = date_fix.set_index("sample")
assert date_fix["corrected_date"].str.fullmatch(r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|)").all()
print(f"collection_date_fix.tsv: {len(date_fix)} rows, "
      f"{(date_fix['corrected_date'] != '').sum()} with a corrected date")

# ------------------------------------------------------------------ File S1: write
wb = openpyxl.load_workbook(S1_SRC)
ws = wb.active
hdr = [c.value for c in ws[1]]
col = {h: i + 1 for i, h in enumerate(hdr)}
assert ws.max_row == len(s1) + 1 and hdr == list(s1.columns)


def set_cell(r, name, new, sample, point, reason):
    c = ws.cell(r, col[name])
    if c.value == new:
        return
    log("File S1", sample, name, c.value, new, point, reason)
    c.value = new


for i, row in s1.iterrows():
    r = i + 2
    s = row["Sample name"]
    assert ws.cell(r, col["Sample name"]).value == s
    inc = bool(row["Included in final analysis"])
    code = s1_codes[i]
    if inc:
        old_code = ws.cell(r, col["Proposed province code"]).value
        if old_code == "TGYR":
            set_cell(r, "Proposed province code", code, s, "R2 (TGYR to SGYR)",
                     "province renamed SGYR")
        else:
            set_cell(r, "Proposed province code", code, s, "R1 #11",
                     "code missing for this province in the submitted table")
        set_cell(r, "Proposed province description", description[code], s, "R1 #11",
                 "one name per province, as in Table 1")
        set_cell(r, "Proposed province category", category[code], s, "R1 #11",
                 "category column was empty; categories as in Table 1"
                 + (" (BALT: Baltic Sea, the fourth category named in the Table 1 caption)"
                    if code == "BALT" else ""))
    if s in sra_fix:
        if s in SISTER:
            why, point = "analysed from the four runs of sister filter ERS492814", "run audit"
        elif ena.loc[sra_fix[s].split(","), "split_mate"].all():
            if "," in sra_fix[s]:
                why, point = ("PRJNA588686 deposited each mate file as its own run; both "
                              "mates analysed, both runs listed"), "run audit (HKU mates)"
            else:
                why, point = ("one mate analysed; the listed run holds the other mate"),\
                    "run audit (HKU mates)"
        else:
            why, point = ("the listed run was not analysed (mapping logs)"
                          + ("" if row["Included in final analysis"] else
                             "; sample not in the final analysis")), "run audit"
        set_cell(r, "SRA run", sra_fix[s], s, point, why)
    if s in date_fix.index:
        fx = date_fix.loc[s]
        assert (ws.cell(r, col["Collection date"]).value or "") == fx["file_s1_date"], \
            f"collection_date_fix.tsv is stale for {s}"
        if fx["corrected_date"]:
            set_cell(r, "Collection date", fx["corrected_date"], s,
                     "verified error: collection date",
                     f"verified error: collection date; BioSample date taken ({fx['status']})")

# append the new columns after the last original column, header styled like the original
c0 = ws.max_column
head = ws.cell(1, 1)
num_fmt = {"Raw read pairs analysed": "#,##0", "Raw bases analysed": "#,##0",
           "Post-QC reads": "#,##0", "Mean read length (bp)": "0.0"}
for j, name in enumerate(S1_NEW_COLUMNS, start=1):
    h = ws.cell(1, c0 + j, name)
    h.font, h.alignment, h.border, h.fill = (copy(head.font), copy(head.alignment),
                                             copy(head.border), copy(head.fill))
    for i, s in enumerate(s1["Sample name"]):
        val = new_vals[s][name]
        if val is not None:
            c = ws.cell(i + 2, c0 + j, val)
            if name in num_fmt:
                c.number_format = num_fmt[name]
    point = {"Size fraction": "size fraction (verified error: Methods L117-118)",
             "Size fraction range (µm)": "size fraction (verified error: Methods L117-118)",
             "Size fraction source": "size fraction (verified error: Methods L117-118)",
             "Run note": "R1 #4 / run audit"}.get(name, "R1 #4")
    log("File S1", "(all 2,132 rows)", name, "(column not in submitted table)", "column added",
        point, S1_NEW_COLUMNS[name])

notes_ws = wb.create_sheet("Notes on added columns")
notes_ws["A1"] = "Columns added in the revision (after Chlorophyll); all other columns as submitted."
notes_ws["A1"].font = Font(bold=True)
notes_ws.append([])
notes_ws.append(["Column", "Description"])
for c in notes_ws[3]:
    c.font = Font(bold=True)
for name, desc in S1_NEW_COLUMNS.items():
    notes_ws.append([name, desc])
notes_ws.column_dimensions["A"].width = 28
notes_ws.column_dimensions["B"].width = 110
wb.save(S1_OUT)

# ------------------------------------------------------------------ frame of the revised S1
rev = pd.read_excel(S1_OUT, sheet_name=0)
rev["Original sample name"] = s1["Sample name"].values
inc = rev[rev["Included in final analysis"].astype(bool)].copy()
CODE = "Proposed province code"

# ------------------------------------------------------------------ outliers (R1 #7)
out = pd.read_csv(OUTLIERS, sep="\t")
shallow = s1.loc[s1["Depth"] < 25, "Sample name"]
removed = set(shallow) - set(s1.loc[inc_mask, "Sample name"])
assert len(shallow) == 1512 and set(out["Sample name"]) == removed and len(out) == 58

k6 = pd.read_csv(K6_LABELS, index_col=0).set_index("sample_name")["sourmash_k_6_1512_25m"]
final = pd.read_csv(FINAL_LABELS, index_col=0).set_index("sample_name")
assert set(final.index) == set(inc["Original sample name"]) and set(k6.index) <= set(shallow)
code_of = dict(zip(inc["Original sample name"], inc[CODE]))
group_of_label = {}
for lab, idx in k6.groupby(k6).groups.items():
    cats = {category[code_of[s]] for s in idx if s in code_of}
    assert len(cats) == 1, f"k = 6 label {lab} spans {cats}"
    group_of_label[lab] = cats.pop()
tropical = [lab for lab, g in group_of_label.items() if g == "Tropical"]
assert len(tropical) == 1


def removal_round(s):
    if s not in k6.index:
        return "k = 6 cut of the 1,512 (cluster < 10)"
    if k6[s] == tropical[0]:
        return "k = 14 cut of the tropical subtree (cluster < 10)"
    return "k = 18 cut of the 1,487 (cluster ≤ 20)"


o = rev[rev["Original sample name"].isin(removed)].copy()
o["Removed at"] = o["Original sample name"].map(removal_round)
o["Group at the k = 6 cut"] = o["Original sample name"].map(
    lambda s: group_of_label[k6[s]] if s in k6.index else "–")
o["Reads mapped to catalogue (%)"] = o["Original sample name"].map(
    depth["Percent mapped"]).round(1)
o["Raw bases analysed (Gbp)"] = (o["Raw bases analysed"] / 1e9).round(2)
rounds = o["Removed at"].value_counts()
print("Outliers by removal round:", rounds.to_dict())
assert rounds.sum() == 58
round_order = ["k = 6 cut of the 1,512 (cluster < 10)",
               "k = 14 cut of the tropical subtree (cluster < 10)",
               "k = 18 cut of the 1,487 (cluster ≤ 20)"]
o["_r"] = o["Removed at"].map(round_order.index)
o = o.sort_values(["_r", "Division", "Sample name"])
out_cols = {
    "Sample name": "Sample name", "SRA run": "SRA run", "Division": "Project",
    "BioProject": "BioProject", "Latitude": "Latitude", "Longitude": "Longitude",
    "Collection date": "Collection date", "Depth": "Depth (m)",
    "Longhurst province code": "Longhurst province", "Instrument": "Instrument",
    "Library layout": "Library layout", "Runs analysed": "Runs analysed",
    "Raw read pairs analysed": "Raw read pairs analysed",
    "Raw bases analysed (Gbp)": "Raw bases analysed (Gbp)",
    "Mean read length (bp)": "Mean read length (bp)", "Post-QC reads": "Post-QC reads",
    "Reads mapped to catalogue (%)": "Reads mapped to catalogue (%)",
    "Size fraction": "Size fraction", "Group at the k = 6 cut": "Group at the k = 6 cut",
    "Removed at": "Removed at",
}
o_tab = o[list(out_cols)].rename(columns=out_cols)
o_tab["Size fraction"] = o_tab["Size fraction"].fillna("not checked")

OUT_TITLE = "Samples removed as clustering outliers (58)"
OUT_NOTE = (
    "Of the 2,132 samples, 1,512 were collected shallower than 25 m. Provinces were defined by "
    "iterative UPGMA clustering of 1 − Jaccard k-mer distances (analysis/ipynb/clustering.ipynb). "
    "Outliers were defined by cluster size alone: samples in clusters of fewer than 10 at the "
    "k = 6 cut of the 1,512 (2 samples) and at the k = 14 cut of the tropical subtree "
    "(23 samples), and samples in clusters of 20 or fewer at the final k = 18 cut of the "
    "remaining 1,487 (33 samples). No sequencing or quality metric entered the definition. "
    "Depth columns are as in Table S1; 'Group at the k = 6 cut' is the broad group the sample "
    "fell in before removal.")


def write_df(ws, df, r0, c0=1, index=False, fmt=None, bold_index=False):
    """Write a DataFrame at (r0, c0) with a bold header; returns the next free row."""
    fmt = fmt or {}
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    for j, h in enumerate(cols):
        c = ws.cell(r0, c0 + j, h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, (idx, vals) in enumerate(df.iterrows(), start=1):
        items = ([idx] if index else []) + list(vals)
        for j, v in enumerate(items):
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                v = None
            elif isinstance(v, np.integer):
                v = int(v)
            elif isinstance(v, np.floating):
                v = float(v)
            c = ws.cell(r0 + i, c0 + j, v)
            name = cols[j]
            if name in fmt:
                c.number_format = fmt[name]
            if index and j == 0 and bold_index:
                c.font = Font(bold=True)
    return r0 + len(df) + 1


def note_rows(ws, title, note, width_cols):
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=12)
    ws["A2"] = note
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=width_cols)
    ws.row_dimensions[2].height = 15 * max(2, len(note) // 150 + 1)


wbo = openpyxl.Workbook()
wso = wbo.active
wso.title = "Outliers"
note_rows(wso, OUT_TITLE, OUT_NOTE, 12)
write_df(wso, o_tab, 4, fmt={"Raw read pairs analysed": "#,##0", "Post-QC reads": "#,##0",
                             "Raw bases analysed (Gbp)": "0.00", "Mean read length (bp)": "0.0",
                             "Reads mapped to catalogue (%)": "0.0"})
wso.freeze_panes = "B5"
widths = {"Sample name": 14, "SRA run": 26, "Project": 13, "BioProject": 13,
          "Collection date": 12, "Instrument": 20, "Library layout": 14, "Runs analysed": 26,
          "Removed at": 40, "Size fraction": 13, "Group at the k = 6 cut": 12}
for j, name in enumerate(o_tab.columns, start=1):
    wso.column_dimensions[get_column_letter(j)].width = widths.get(name, 11)

# summary of the outliers against the retained samples
wss = wbo.create_sheet("Summary")
wss["A1"] = "Outliers against the retained samples"
wss["A1"].font = Font(bold=True, size=12)
by_proj = pd.DataFrame({
    "Samples < 25 m": s1.loc[s1["Depth"] < 25].groupby("Division").size(),
    "Outliers": o.groupby("Division").size(),
}).fillna(0).astype(int)
by_proj = by_proj[by_proj["Outliers"] > 0].sort_values("Outliers", ascending=False)
by_proj["Outliers (% of project)"] = (100 * by_proj["Outliers"] / by_proj["Samples < 25 m"]).round(1)
by_proj.index.name = "Project"
r = write_df(wss, by_proj, 3, index=True) + 1
by_round = o.groupby(["Removed at", "Division"]).size().unstack(fill_value=0)
by_round = by_round.loc[[x for x in round_order if x in by_round.index]]
by_round.index.name = "Removed at"
r = write_df(wss, by_round, r, index=True) + 1
by_inst = pd.crosstab(o["Instrument"], o["Removed at"]).reindex(columns=round_order, fill_value=0)
by_inst.index.name = "Instrument"
r = write_df(wss, by_inst, r, index=True) + 1
cmp_rows = []
for label, frame in (("Outliers", o), ("Retained", inc)):
    gb = frame["Raw bases analysed"].dropna() / 1e9
    pq = frame["Post-QC reads"].dropna() / 1e6
    cmp_rows.append({"Set": label, "n": len(frame),
                     "Raw bases analysed, median (Gbp)": gb.median(),
                     "Raw bases, Q1 (Gbp)": gb.quantile(0.25),
                     "Raw bases, Q3 (Gbp)": gb.quantile(0.75),
                     "Post-QC reads, median (M)": pq.median(),
                     "Post-QC reads, Q1 (M)": pq.quantile(0.25),
                     "Post-QC reads, Q3 (M)": pq.quantile(0.75)})
cmp_df = pd.DataFrame(cmp_rows).set_index("Set")
mw_b = stats.mannwhitneyu(o["Raw bases analysed"].dropna(), inc["Raw bases analysed"].dropna())
mw_q = stats.mannwhitneyu(o["Post-QC reads"].dropna(), inc["Post-QC reads"].dropna())
r = write_df(wss, cmp_df.round(2), r, index=True)
wss.cell(r, 1, f"Mann–Whitney U, outliers against retained: raw bases analysed p = "
               f"{mw_b.pvalue:.3f}; post-QC reads p = {mw_q.pvalue:.3f}.")
wss.column_dimensions["A"].width = 44
for j in range(2, 14):
    wss.column_dimensions[get_column_letter(j)].width = 14
wbo.save(OUT58)
print(cmp_df.round(2).to_string())
print(f"Mann-Whitney outliers vs retained: bases p = {mw_b.pvalue:.3g}, "
      f"post-QC p = {mw_q.pvalue:.3g}")

# ------------------------------------------------------------------ confounders (R2)
SEASON_N = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
FLIP = {"Winter": "Summer", "Summer": "Winter", "Spring": "Autumn", "Autumn": "Spring"}


def year_season(date_str, lat):
    """Year and hemisphere-adjusted meteorological season; ISO dates, month-only allowed."""
    dates = pd.to_datetime(date_str, format="ISO8601", errors="coerce")
    assert dates.isna().sum() == date_str.isna().sum(), "unparsed collection dates"
    season = dates.dt.month.map(SEASON_N)
    season = season.where(lat >= 0, season.map(FLIP))
    year = dates.dt.year.astype("Int64").astype(str).replace("<NA>", "unknown")
    return year, season.fillna("unknown")


inc["Year"], inc["Season"] = year_season(inc["Collection date"], inc["Latitude"])
# the same from the submitted dates, to report how much the date fix moves V
sub_inc = s1.loc[inc_mask].set_index("Sample name").loc[inc["Original sample name"]]
sub_year, sub_season = year_season(sub_inc["Collection date"].reset_index(drop=True),
                                   sub_inc["Latitude"].reset_index(drop=True))
v_submitted = {}
for name, lv in (("Year", sub_year), ("Season", sub_season)):
    ct0 = pd.crosstab(lv.values, inc[CODE].values)
    ct0 = ct0.drop(index="unknown", errors="ignore")
    ct0 = ct0.loc[:, ct0.sum() > 0]
    chi2_0 = stats.chi2_contingency(ct0)[0]
    n0 = ct0.values.sum()
    v_submitted[name] = np.sqrt(chi2_0 / (n0 * (min(ct0.shape) - 1)))
moved = (inc["Season"].values != sub_season.values).sum()
print(f"Date fix: {moved} included samples change season, "
      f"{(inc['Year'].values != sub_year.values).sum()} change year")
FACTORS = {  # sheet name -> (column, title, note)
    "Project": ("Division", "Province against project",
                "Project as in the Table S1 Division column (Bio-GO-SHIP cruises listed "
                "separately)."),
    "Instrument": ("Instrument", "Province against sequencing instrument",
                   "Instrument as in Table S1."),
    "Layout": ("Library layout", "Province against library layout",
               "Layout of the runs analysed. PAIRED (one run per mate): PRJNA588686, where each "
               "mate file is its own SRA run; these were processed as single reads, both mates "
               "pooled."),
    "Year": ("Year", "Province against sampling year",
             "Year of the Table S1 collection date; unknown where no date is given (PRJNA588686)."),
    "Season": ("Season", "Province against sampling season",
               "Meteorological season of the collection date (December to February is northern "
               "winter), reversed for southern-hemisphere samples. Seasons carry little meaning "
               "near the equator."),
}
LEVEL_ORDER = {"Season": ["Spring", "Summer", "Autumn", "Winter"]}


def cramers_v(table):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.values.sum()
    r_, k_ = table.shape
    v = np.sqrt(chi2 / (n * (min(r_, k_) - 1)))
    phi2 = max(0.0, chi2 / n - (k_ - 1) * (r_ - 1) / (n - 1))  # Bergsma 2013 correction
    rc, kc = r_ - (r_ - 1) ** 2 / (n - 1), k_ - (k_ - 1) ** 2 / (n - 1)
    v_bc = np.sqrt(phi2 / min(kc - 1, rc - 1))
    return chi2, dof, p, v, v_bc, int(n)


prov_order = t1_order  # Table 1 order
summary = []
wbc = openpyxl.Workbook()
wsum = wbc.active
wsum.title = "Summary"
old_ct = pd.read_excel(CROSSTABS, sheet_name=None, index_col=0)
for sheet, (colname, title, note) in FACTORS.items():
    ct = pd.crosstab(inc[colname].fillna("unknown").astype(str), inc[CODE])
    ct = ct.reindex(columns=prov_order, fill_value=0)
    levels = [lv for lv in ct.index if lv != "unknown"]
    if sheet in LEVEL_ORDER:
        levels = [lv for lv in LEVEL_ORDER[sheet] if lv in levels]
    elif sheet == "Year":
        levels = sorted(levels)
    else:
        levels = list(ct.loc[levels].sum(axis=1).sort_values(ascending=False).index)
    ct = ct.loc[levels + (["unknown"] if "unknown" in ct.index else [])]
    known = ct.loc[levels]
    known = known.loc[:, known.sum() > 0]
    chi2, dof, p, v, v_bc, n = cramers_v(known)
    share = ct.loc[levels].div(ct.loc[levels].sum(axis=0), axis=1)
    top = share.max(axis=0)
    multi = int((ct.loc[levels] > 0).sum(axis=0).gt(1).sum())
    dominated = [f"{pv} ({share[pv].idxmax()}, {100 * top[pv]:.0f}%)"
                 for pv in prov_order if top[pv] > 0.6]
    summary.append({
        "Factor": sheet, "Levels": len(levels), "Samples with a value": n,
        "Unknown": int(ct.loc["unknown"].sum()) if "unknown" in ct.index else 0,
        "Chi-square": round(chi2, 1), "df": int(dof),
        "p": f"{p:.1e}" if p > 1e-300 else "< 1e-300",
        "Cramér's V": round(v, 2), "Cramér's V, bias-corrected": round(v_bc, 2),
        "Provinces with more than one level": multi,
        "Provinces with more than 60% from one level": len(dominated),
        "Which": ("; ".join(dominated) if len(dominated) <= 4 else
                  "all ten" if len(dominated) == len(prov_order) else
                  f"all but {', '.join(pv for pv in prov_order if top[pv] <= 0.6)}"),
    })
    # check against revision/data/crosstabs.xlsx (layout differs by design: analysed runs)
    old_sheet = {"Project": "Division", "Layout": "Library_layout"}.get(sheet, sheet)
    if old_sheet in old_ct:
        oc = old_ct[old_sheet].drop(index="All", columns="All").rename(columns={"TGYR": "SGYR"})
        oc.index = oc.index.astype(str).str.replace(r"\.0$", "", regex=True)
        mine = ct.reindex(index=oc.index, columns=oc.columns)
        same = mine.shape == oc.shape and bool((mine.fillna(-1).values == oc.values).all())
        why = {"Layout": " (expected: layout of the runs analysed)",
               "Year": " (expected after the date fix)",
               "Season": " (expected after the date fix)"}.get(sheet, "") if not same else ""
        print(f"{sheet}: matches crosstabs.xlsx: {same}{why}")
    if sheet in v_submitted:
        print(f"{sheet}: Cramér's V {v_submitted[sheet]:.3f} with the submitted dates, "
              f"{v:.3f} with the corrected dates")
    tab = ct.copy()
    tab["Total"] = tab.sum(axis=1)
    tab.loc["Total"] = tab.sum(axis=0)
    tab.index.name = colname if sheet != "Project" else "Project"
    pct = (100 * ct.div(ct.sum(axis=0), axis=1)).round(1)
    pct.index.name = tab.index.name
    wsx = wbc.create_sheet(sheet)
    note_rows(wsx, title, note + f" Cramér's V = {v:.2f} (bias-corrected {v_bc:.2f}), "
              f"n = {n} with a known value.", 12)
    wsx.cell(4, 1, "Samples").font = Font(bold=True, italic=True)
    rr = write_df(wsx, tab, 5, index=True, bold_index=False) + 1
    wsx.cell(rr, 1, "Percent of each province").font = Font(bold=True, italic=True)
    write_df(wsx, pct, rr + 1, index=True, fmt={c: "0.0" for c in pct.columns})
    wsx.column_dimensions["A"].width = 30
    wsx.freeze_panes = "B6"
    assert int(tab.loc["Total", "Total"]) == 1454
    assert tab.loc["Total", prov_order].to_dict() == {k: EXPECTED[k] for k in prov_order}

# sequencing depth by province (R2 asks about depth; R1 #4)
gb = inc["Raw bases analysed"] / 1e9
dep = gb.groupby(inc[CODE]).describe()[["count", "min", "25%", "50%", "75%", "max"]]
dep = dep.reindex(prov_order)
dep.columns = ["n", "Min", "Q1", "Median", "Q3", "Max"]
dep["Post-QC reads, median (M)"] = (inc["Post-QC reads"] / 1e6).groupby(inc[CODE]).median()
dep["n"] = dep["n"].astype(int)
dep.index.name = "Province"
kw = stats.kruskal(*[g.dropna().values for _, g in gb.groupby(inc[CODE])])
wsd = wbc.create_sheet("Sequencing depth")
note_rows(wsd, "Sequencing depth by province",
          f"Raw bases analysed per sample (Gbp), from Table S1. Kruskal–Wallis across provinces: "
          f"H = {kw.statistic:.0f}, p = {kw.pvalue:.1g}. Sampling depth is not tabulated: every "
          f"sample was collected shallower than 25 m.", 8)
write_df(wsd, dep.round(2), 4, index=True, fmt={c: "0.00" for c in dep.columns if c != "n"})
wsd.column_dimensions["A"].width = 12
for j in range(2, 9):
    wsd.column_dimensions[get_column_letter(j)].width = 13
print(f"Depth: median {gb.median():.2f} Gbp, IQR {gb.quantile(.25):.2f}-{gb.quantile(.75):.2f}, "
      f"range {gb.min():.2f}-{gb.max():.2f}; KW H = {kw.statistic:.1f}, p = {kw.pvalue:.2g}")

summ = pd.DataFrame(summary).set_index("Factor")
note_rows(wsum, "Province against potential confounders (1,454 samples)",
          "Cramér's V on each province-by-factor table, samples with an unknown value left out; "
          "bias-corrected V after Bergsma (2013). Chi-square p values are approximate where "
          "many cells are small. One sheet per factor gives the counts and the share of each "
          "province.", 11)
write_df(wsum, summ, 4, index=True)
wsum.column_dimensions["A"].width = 12
for j in range(2, 13):
    wsum.column_dimensions[get_column_letter(j)].width = 14
wsum.column_dimensions["M"].width = 60
wbc.save(CONF_OUT)
print(summ.to_string())

# ------------------------------------------------------------------ change log
cl = pd.DataFrame(changes, columns=["file", "sample", "column", "old", "new", "point", "reason"])
cl.to_csv(LOG_OUT, sep="\t", index=False)
print("\nChange log:", len(cl), "rows")
print(cl.groupby(["file", "column", "point"]).size().to_string())

# ------------------------------------------------------------------ verification
# Table 1
t = pd.read_excel(T1_OUT)
t = t[t["Description"].notna()]
assert sorted(t["Province"]) == sorted(EXPECTED)
assert dict(zip(t["Province"], t["No. S."])) == EXPECTED and t["No. S."].sum() == 1454
t_orig = pd.read_excel(T1_SRC)
for c in t_orig.columns:
    diff = (t_orig[c].astype(str) != pd.read_excel(T1_OUT)[c].astype(str))
    logged = {(x["sample"], x["column"]) for x in changes if x["file"] == "Table 1"}
    assert diff.sum() == sum(1 for k in logged if k[1] == c), f"Table 1 {c}: unlogged change"

# File S1: same rows and original columns; every difference is logged; nothing lost
r2 = pd.read_excel(S1_OUT, sheet_name=0)
assert len(r2) == 2132 and list(r2.columns[:len(s1.columns)]) == list(s1.columns)
assert list(r2.columns[len(s1.columns):]) == list(S1_NEW_COLUMNS)
logged = {(x["sample"], x["column"]) for x in changes if x["file"] == "File S1"}
n_diff = 0
for c in s1.columns:
    a, b = s1[c], r2[c]
    same = (a == b) | (a.isna() & b.isna())
    for i in np.flatnonzero(~same.values):
        n_diff += 1
        assert (s1.at[i, "Sample name"], c) in logged, f"unlogged change {s1.at[i, 'Sample name']} {c}"
        assert not (a.notna()[i] and b.isna()[i]), f"data lost: {s1.at[i, 'Sample name']} {c}"
assert n_diff == sum(1 for k in logged if k[0] != "(all 2,132 rows)")
r2inc = r2[r2["Included in final analysis"].astype(bool)]
assert r2inc[CODE].value_counts().to_dict() == EXPECTED
assert r2inc[["Proposed province code", "Proposed province description",
              "Proposed province category", "Runs analysed", "Raw bases analysed",
              "Post-QC reads", "Size fraction"]].notna().all().all()
assert "SRX8571772" not in set(r2["Sample name"])
assert list(r2["Sample name"]) == list(s1["Sample name"])  # names join with the v1 matrix
e21 = r2.loc[r2["Sample name"] == "ERS492821"].iloc[0]
o21 = s1.loc[s1["Sample name"] == "ERS492821"].iloc[0]
assert e21["BioSample"] == o21["BioSample"] and e21["BioProject"] == o21["BioProject"]
assert e21["SRA run"] == "ERR599036,ERR599069,ERR599080,ERR599151"
# every corrected date applied; the unresolved ones left as submitted
fixed = date_fix[date_fix["corrected_date"] != ""]
got = r2.set_index("Sample name").loc[fixed.index, "Collection date"].astype(str)
assert (got == fixed["corrected_date"]).all()
unres = date_fix[date_fix["corrected_date"] == ""].index
assert r2.set_index("Sample name").loc[unres, "Collection date"].isna().all()
# outliers and confounders
assert len(pd.read_excel(OUT58, sheet_name="Outliers", header=3)) == 58
for sheet in FACTORS:
    x = pd.read_excel(CONF_OUT, sheet_name=sheet, header=4, index_col=0)
    assert int(x.loc["Total", "Total"]) == 1454
# no em-dashes in anything written
for f in (T1_OUT, S1_OUT, OUT58, CONF_OUT):
    for wsx in openpyxl.load_workbook(f).worksheets:
        for row in wsx.iter_rows(values_only=True):
            assert not any(isinstance(v, str) and chr(0x2014) in v for v in row), f"em-dash in {f}"
assert not LOG_OUT.read_text().count(chr(0x2014))

frac = r2inc["Size fraction"].value_counts()
print("\nSize fraction, 1,454 included:", frac.to_dict())
print("SRA run corrected:", sum(1 for x in changes if x["column"] == "SRA run"),
      "rows; included:", sum(1 for x in changes if x["column"] == "SRA run"
                              and x["sample"] in set(s1.loc[inc_mask, "Sample name"])))
print("Verification passed. Outputs in", REVIEW)
