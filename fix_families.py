"""Apply the version 2.2.1 Holm-family correction to the temporal contrast files of a 2.2.0 results folder.

    python fix_families.py <results_dir>

Only the family label of the spend D5/D7 comparisons and the Holm-adjusted p-values change; estimates,
intervals and unadjusted p-values are untouched. The original files are kept as *_v220.csv.
"""
import glob
import os
import shutil
import sys

import pandas as pd

from sme_dq_ml.v21_analysis import refamily

root = sys.argv[1]
for f in sorted(glob.glob(os.path.join(root, "*", "*_contrasts.csv"))):
    if "cv21" in f or "positive_spend" in f:
        continue
    d = pd.read_csv(f)
    if "family" not in d or "task" not in d:
        continue
    keep = f[:-4] + "_v220.csv"
    if not os.path.exists(keep):
        shutil.copy(f, keep)
    old = pd.read_csv(keep)
    new = refamily(old)
    new.to_csv(f, index=False)
    moved = ((old.family != new.family)).sum()
    changed = (old.p_holm.round(6) != new.p_holm.round(6)).sum()
    print(f"{os.path.relpath(f, root)}: {moved} rows moved to secondary, {changed} adjusted p-values changed")
