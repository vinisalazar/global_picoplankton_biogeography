"""Supp Fig 6 (reads mapped per province) for the revision, with SGYR in place of TGYR.

The submitted Supp Fig 6 is byte-identical to
biogo-hub/provinces_final/figures/review/drafts/mapping_percentages.png, the inline
output of cell 9 of review/mapping_percentages.ipynb (5 x 2 grid, 12 x 15 in). This
repeats cells 1-9 unchanged except for the paths, the SGYR label, and the panel order:
panels keep their submitted positions (sorted as if SGYR were still TGYR), so the only
visible change is the label. Saves a PDF and a 600 dpi PNG.

Usage: python suppfig6_mapping_rev.py <outdir>
"""
import re
import sys
from collections import defaultdict
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
HUB = "/data/gpfs/projects/punim1989/biogo-hub"

df = pd.read_csv(f"{HUB}/provinces_final/data/sourmash_k_10_1487_25m.csv", index_col=0)
colors = {16: '#8c564b', 11: '#9467bd', 5: '#aec7e8', 9: '#1f77b4', 0: '#c7c7c7', 14: '#7f7f7f', 10: '#2ca02c', 2: '#d62728', 3: '#ff9896', 7: '#dbdb8d'}
labels = {16: 'BALT', 11: 'TRHI', 5: 'SGYR', 9: 'TRLO', 0: 'APLR', 14: 'BPLR', 10: 'CTEM', 2: 'OTEM', 3: 'STEM', 7: 'MTEM'}


def parse_samtools_flagstat(filename, dataframe=False):
    regex_to_stat = {
        r'(\d+) \+ (\d+) in total': 'in_total',
        r'(\d+) \+ (\d+) secondary': 'secondary',
        r'(\d+) \+ (\d+) supplementary': 'supplementary',
        r'(\d+) \+ (\d+) duplicates': 'duplicates',
        r'(\d+) \+ (\d+) mapped': 'mapped',
        r'(\d+) \+ (\d+) paired': 'paired',
        r'(\d+) \+ (\d+) properly paired': 'properly_paired',
        r'(\d+) \+ (\d+) singletons': 'singletons',
        r'(\d+) \+ (\d+) with mate mapped': 'with_mate_mapped',
        r'(\d+) \+ (\d+) with mate mapped to a different chr': 'with_mate_mapped_to_diff_chr',
    }
    flagstats = {}
    with open(filename, 'r') as file:
        for line in file:
            for regex, stat_key in regex_to_stat.items():
                m = re.match(regex, line)
                if m:
                    flagstats[stat_key] = int(m.group(1))
    return flagstats


def average_dicts(file_list):
    if not file_list:
        return {}
    aggregate = defaultdict(int)
    count = 0
    for path in file_list:
        for key, value in parse_samtools_flagstat(path).items():
            aggregate[key] += value
        count += 1
    return {key: aggregate[key] // count for key in aggregate}


df["flagstat_files"] = df["sample_name"].apply(lambda run: glob(f"{HUB}/data/misc/flagstat/*{run}*"))
df["flagstat_dicts"] = df["flagstat_files"].apply(average_dicts)
df["pct_mapped"] = df["flagstat_dicts"].apply(lambda value: value["mapped"] / value["in_total"] * 100)
print(df["pct_mapped"].describe())
df["label"] = df["sourmash_k_10_1487_25m"].map(labels)
df["color"] = df["sourmash_k_10_1487_25m"].map(colors)
print(df["label"].value_counts().to_string(), "\ntotal", len(df))

label_color_map = df.groupby("label")["color"].first().to_dict()
fig, axes = plt.subplots(5, 2, figsize=(12, 15), sharex=True, sharey=True)
axes = axes.flatten()
order = sorted(df["label"].unique(), key=lambda l: "TGYR" if l == "SGYR" else l)
for ax, label in zip(axes, order):
    subset = df[df["label"] == label]
    color = label_color_map[label]
    sns.histplot(data=df, x="pct_mapped", bins=30, color="lightgray", alpha=0.3, ax=ax, stat='density')
    sns.histplot(data=subset, x="pct_mapped", bins=30, color=color, ax=ax, stat='density')
    ax.set_title(f"{label}")
    ax.set_xlabel("")
    ax.xaxis.set_ticks([i * 10 for i in range(0, 10)])
    ax.set_axisbelow(True)
    ax.xaxis.grid(color='lightgray', linestyle='dashed')
fig.suptitle("Reads mapped per province", fontsize=16)
fig.supxlabel("Percentage of reads mapped (%)")
plt.tight_layout(rect=[0, 0, 1, 0.98])
for name in ("SuppFig6.pdf", "SuppFig6_600dpi.png"):
    fig.savefig(outdir / name, dpi=600, bbox_inches="tight")
    print("wrote", outdir / name)
