"""Pass 3 tables (28 Nov): copy the pass 2 tables (manuscript/Review/archive/pass2/) to
manuscript/Review/current_pass3/ and change two.

  File S8 (Table_confounders_crosstabs_rev.xlsx): adds size fraction as a sixth factor, with the
      same statistics and layout as the pass 2 factors (build_review_tables.py, cramers_v and the
      per-factor sheet). Why: the revision itself discloses that 77% of the samples are whole
      water (R1-8), and File S1 now carries a size-fraction column, so the association is one a
      reviewer will compute; pass 2 reported project, instrument, layout, year and season only.
  Table 1 (Table_1_provinces_description_rev.xlsx): Projected Latitude recomputed on the
      published Fig 1 prediction by the rule that reconstructs the submitted column, and the
      footnote rewritten to state that rule. Why: the submitted footnote's rule misses the
      submitted cells by up to 19.7 degrees (archive/trial_k25/notes/facts/tables.md). Values are the
      control rebuild of 27 Nov (archive/trial_k25/.../control_extras/projected_latitude_table1.tsv).

The pass 2 files in manuscript/Review/archive/pass2/ are not touched. Run with the mhrz-analysis env python.
Usage: python revision/scripts/pass3_tables.py
"""
import csv
import re
import shutil
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "manuscript/Review/archive/pass2"
P3 = ROOT / "manuscript/Review/current_pass3"
P3.mkdir(exist_ok=True)
LAT = ROOT / "archive/trial_k25/revision/results/tables/control_extras/projected_latitude_table1.tsv"
ORDER = ["BPLR", "BALT", "CTEM", "OTEM", "STEM", "MTEM", "SGYR", "TRHI", "TRLO", "APLR"]
EXPECTED = dict(zip(ORDER, [42, 51, 139, 43, 34, 82, 161, 54, 818, 30]))
LAT_NOTE = ("*Projected latitude shows, for each hemisphere, the range from the lowest latitude at "
            "which the province is predicted to the 0.9 percentile of the absolute latitude of its "
            "predicted area; for TRHI and TRLO, which span the equator, the range between the 0.9 "
            "percentiles of the two hemispheres; and for the BPLR, BALT, and APLR provinces, the "
            "range between the 0.1 percentile and the maximum in the hemisphere that holds most of "
            "their predicted area.")
LEVELS = {"whole water": "Whole water (no prefiltration)", "fractionated": "Prefiltered"}

for name in ["File_S1_sample_metadata_rev.xlsx", "Table_outliers_58_rev.xlsx", "tables_change_log_rev.tsv",
             "Table_confounders_crosstabs_rev.xlsx", "Table_1_provinces_description_rev.xlsx"]:
    shutil.copy2(P2 / name, P3 / name)
log_rows = []

# ------------------------------------------------------------------ File S8: size fraction
s1 = pd.read_excel(P2 / "File_S1_sample_metadata_rev.xlsx", sheet_name=0)
inc = s1[s1["Proposed province code"].notna()]
assert len(inc) == 1454
frac = inc["Size fraction"].map(LEVELS).fillna("unknown")
ct = pd.crosstab(frac, inc["Proposed province code"]).reindex(columns=ORDER, fill_value=0)
levels = list(ct.drop(index="unknown").sum(axis=1).sort_values(ascending=False).index)
ct = ct.loc[levels + ["unknown"]]
known = ct.loc[levels]
chi2, p, dof, _ = stats.chi2_contingency(known)
n = int(known.values.sum())
r_, k_ = known.shape
v = np.sqrt(chi2 / (n * (min(r_, k_) - 1)))
phi2 = max(0.0, chi2 / n - (k_ - 1) * (r_ - 1) / (n - 1))
v_bc = np.sqrt(phi2 / min(k_ - (k_ - 1) ** 2 / (n - 1) - 1, r_ - (r_ - 1) ** 2 / (n - 1) - 1))
share = known.div(known.sum(axis=0), axis=1)
top = share.max(axis=0)
multi = int((known > 0).sum(axis=0).gt(1).sum())
dominated = [pv for pv in ORDER if top[pv] > 0.6]
which = ("all ten" if len(dominated) == 10 else f"all but {', '.join(pv for pv in ORDER if top[pv] <= 0.6)}")
row = ["Size fraction", len(levels), n, int(ct.loc["unknown"].sum()), round(chi2, 1), int(dof),
       f"{p:.1e}" if p > 1e-300 else "< 1e-300", round(v, 2), round(v_bc, 2), multi, len(dominated), which]
print("File S8 summary row:", row)

wb = openpyxl.load_workbook(P3 / "Table_confounders_crosstabs_rev.xlsx")
ws = wb["Summary"]
head = [c.value for c in ws[4]]
assert head[0] == "Factor" and head[7] == "Cramér's V", head
r_new = ws.max_row + 1
for j, val in enumerate(row, start=1):
    ws.cell(r_new, j, val)
wsx = wb.create_sheet("Size fraction", index=wb.sheetnames.index("Layout") + 1)
note = ("Size-fraction protocol of each sample, from the Size fraction column of Table S1: whole "
        "seawater collected on 0.2–0.22 µm filters without prefiltration, or prefiltered through "
        "0.45–5 µm before collection. The protocol follows the project (two of the 23 projects of the "
        "Project sheet hold both), so this table largely restates that sheet. "
        f"Cramér's V = {v:.2f} (bias-corrected {v_bc:.2f}), n = {n} with a known value.")
wsx["A1"] = "Province against size-fraction protocol"
wsx["A1"].font = Font(bold=True, size=12)
wsx["A2"] = note
wsx["A2"].alignment = Alignment(wrap_text=True, vertical="top")
wsx.merge_cells(start_row=2, start_column=1, end_row=2, end_column=12)
wsx.row_dimensions[2].height = 15 * max(2, len(note) // 150 + 1)


def write_df(ws_, df, r0, fmt=None):
    cols = [df.index.name] + [str(c) for c in df.columns]
    for j, h in enumerate(cols, start=1):
        c = ws_.cell(r0, j, h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, (idx, vals) in enumerate(df.iterrows(), start=1):
        for j, val in enumerate([idx] + list(vals), start=1):
            if isinstance(val, (float, np.floating)) and np.isnan(val):
                val = None
            elif isinstance(val, np.integer):
                val = int(val)
            elif isinstance(val, np.floating):
                val = float(val)
            c = ws_.cell(r0 + i, j, val)
            if fmt and j > 1:
                c.number_format = fmt
    return r0 + len(df) + 1


tab = ct.copy()
tab["Total"] = tab.sum(axis=1)
tab.loc["Total"] = tab.sum(axis=0)
tab.index.name = "Size fraction"
assert int(tab.loc["Total", "Total"]) == 1454
assert tab.loc["Total", ORDER].to_dict() == EXPECTED
pct = (100 * ct.div(ct.sum(axis=0), axis=1)).round(1)
pct.index.name = "Size fraction"
wsx.cell(4, 1, "Samples").font = Font(bold=True, italic=True)
rr = write_df(wsx, tab, 5) + 1
wsx.cell(rr, 1, "Percent of each province").font = Font(bold=True, italic=True)
write_df(wsx, pct, rr + 1, fmt="0.0")
wsx.column_dimensions["A"].width = 30
wsx.freeze_panes = "B6"
wb.save(P3 / "Table_confounders_crosstabs_rev.xlsx")
log_rows.append(["File S8", "Summary", "Size fraction", "", f"Cramér's V = {v:.2f}", "R1 #8; R2 confounders (pass 3)",
                 "size-fraction protocol added as a sixth factor, with its own sheet; the revision discloses "
                 "that 77% of the samples are whole water, and the association with province was not tabulated"])

# ------------------------------------------------------------------ Table 1: Projected Latitude
lat = {r["province"]: r for r in csv.DictReader(open(LAT), delimiter="\t")}
wb1 = openpyxl.load_workbook(P3 / "Table_1_provinces_description_rev.xlsx")
ws1 = wb1.active
hdr = [c.value for c in ws1[1]]
c_lat = hdr.index("Projected Latitude*") + 1
lat_edits = []  # (code, old number, new number) for the docx cell edits
for r in range(2, 12):
    code = ws1.cell(r, 1).value
    old = ws1.cell(r, c_lat).value
    assert old.replace("\xa0", " ") == lat[code]["submitted"], (code, old, lat[code]["submitted"])
    new_nums = re.findall(r"\d+\.\d+", lat[code]["new"])
    old_nums = re.findall(r"\d+\.\d+", old)
    assert len(new_nums) == len(old_nums)
    it = iter(new_nums)
    new = re.sub(r"\d+\.\d+", lambda m: next(it), old)   # keeps the submitted layout and spaces
    for a, b in zip(old_nums, new_nums):
        if a != b:
            lat_edits.append((r - 1, code, a, b))
    if new != old:
        ws1.cell(r, c_lat).value = new
        log_rows.append(["Table 1", code, "Projected Latitude*", old, new, "verified error (pass 3)",
                         "recomputed on the published Fig 1 prediction (unweighted grid cells) by the rule now "
                         "stated in the footnote; the submitted values came from an earlier prediction"])
foot = ws1.cell(12, 1)
assert foot.value.startswith("*Projected latitude")
log_rows.append(["Table 1", "A12", "Province", foot.value, LAT_NOTE, "verified error (pass 3)",
                 "the submitted footnote does not describe how the column was computed (it misses the submitted "
                 "cells by up to 19.7 degrees); it now states the rule used"])
foot.value = LAT_NOTE
wb1.save(P3 / "Table_1_provinces_description_rev.xlsx")
with open(P3 / "tables_change_log_rev.tsv", "a", newline="") as f:
    csv.writer(f, delimiter="\t", lineterminator="\n").writerows(log_rows)
out = ROOT / "revision/results/pass3"
out.mkdir(parents=True, exist_ok=True)
with open(out / "table1_latitude_edits.tsv", "w", newline="") as f:
    wtr = csv.writer(f, delimiter="\t", lineterminator="\n")
    wtr.writerow(["table_row", "province", "old", "new"])
    wtr.writerows(lat_edits)
print(f"Table 1: {len(lat_edits)} numbers change in {len({e[1] for e in lat_edits})} provinces; "
      f"change log +{len(log_rows)} rows")
