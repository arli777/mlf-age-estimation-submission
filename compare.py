"""How far are the new predictions from the submitted files?   python compare.py predictions"""
import os
import sys

import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "predictions"
for name in ("submission_18", "submission_19"):
    new, old = (pd.read_csv(os.path.join(d, name + ".csv"), dtype={"row_id": str}).set_index("row_id").pred_age for d in (folder, "submitted"))
    d = (new - old.loc[new.index]).abs()
    print(f"{name}: {(d > 1e-6).sum()} of {len(d)} rows differ, mean difference {d.mean():.5f} years, largest {d.max():.2f} years")
