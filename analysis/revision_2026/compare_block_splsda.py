"""Compare rerun block sPLS-DA outputs with published ones where both exist (polar keepX5).

Usage: python compare_block_splsda.py <published dir> <rerun dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pub, new = Path(sys.argv[1]), Path(sys.argv[2])
for f in sorted(new.glob("block_splsda_*.csv")):
    g = pub / f.name
    if not g.exists():
        print(f"{f.name}: no published counterpart")
        continue
    a, b = pd.read_csv(g, index_col=0), pd.read_csv(f, index_col=0)
    same_shape = a.shape == b.shape
    same_index = same_shape and list(a.index) == list(b.index)
    same_cols = same_shape and list(a.columns) == list(b.columns)
    num = a.select_dtypes("number").columns.intersection(b.select_dtypes("number").columns)
    diff = np.nan
    if same_shape and len(num):
        bb = b.loc[a.index, num] if set(a.index) == set(b.index) else b[num]
        diff = float(np.nanmax(np.abs(a[num].to_numpy() - bb.to_numpy())))
    txt = a.select_dtypes(exclude="number").columns
    txt_equal = same_shape and bool((a[txt].astype(str).values == b[txt].astype(str).values).all())
    print(f"{f.name}: shape {a.shape} vs {b.shape}; index equal {same_index}; columns equal "
          f"{same_cols}; max |numeric diff| {diff:.3g}; text columns equal {txt_equal}")
