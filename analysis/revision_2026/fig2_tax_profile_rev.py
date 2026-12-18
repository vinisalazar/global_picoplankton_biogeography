"""Fig 2 for the revision, with SGYR in place of TGYR.

The submitted Fig 2 (manuscript/Files/Figure_2.pdf) is byte-identical to
biogo-hub/provinces_final/figures/review/drafts/tax-profile-draft.pdf, the output of
review/review_fig_tax_profile.py (rendered on the Mac with matplotlib 3.10.3). That
script is not in the repo. This runs it as it is, with only these substitutions:

  - paths: biogo-hub on Spartan, plotting_utils from the repo build copy (SGYR, MTEM 82)
  - SGYR for TGYR in the hard-coded province order (four places)
  - output: PDF and a 600 dpi PNG in <outdir>, instead of drafts/tax-profile-draft.svg

Usage: python fig2_tax_profile_rev.py <build> <outdir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

build, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
HUB = "/data/gpfs/projects/punim1989/biogo-hub"
SRC = Path(HUB) / "provinces_final/figures/review/review_fig_tax_profile.py"

src = SRC.read_text()
SUBS = [
    ('wd = "/Users/vwsalazar/Bio/phd/biogo-hub/" if env == "local" else "/home/viniws/biogo-hub/"',
     f'wd = "{HUB}/"'),
    ('sys.path.insert(0, f"{wd}/scripts/")', f'sys.path.insert(0, "{build}/scripts")'),
    ('"APLR BPLR BALT CTEM OTEM STEM MTEM TGYR TRHI TRLO"',
     '"APLR BPLR BALT CTEM OTEM STEM MTEM SGYR TRHI TRLO"'),
    ('plt.savefig("drafts/tax-profile-draft.svg", bbox_inches="tight", dpi=400)',
     'for _ext in ("pdf", "png"):\n'
     f'    plt.savefig(f"{outdir}/fig2_tax_profile.{{_ext}}", bbox_inches="tight", dpi=600)'),
]
for old, new in SUBS:
    n = src.count(old)
    assert n >= 1, f"substitution not found: {old[:60]}"
    print(f"{n} x {old[:70]!r}")
    src = src.replace(old, new)
assert "TGYR" not in src
exec(compile(src, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
print(f"wrote {outdir}/fig2_tax_profile.pdf and .png")
