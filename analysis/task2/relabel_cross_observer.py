# relabel_cross_observer.py
# Re-check result: DINOv2 pairs from DIFFERENT observers that were labelled A/B are set to C
# (they share only a generic background: sky, water, grass, branches).
# Keeps a backup of the original file and prints every changed pair.
#
# Usage (inside the kit folder):
#   python relabel_cross_observer.py            # show what would change, change nothing
#   python relabel_cross_observer.py --apply    # write the change (backup: dino_labels_before_recheck.csv)
#   python relabel_cross_observer.py --apply --keep img_01234:img_05678   # leave specific pairs as they are

import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="dup_check_output/dino_labels.csv")
ap.add_argument("--apply", action="store_true")
ap.add_argument("--keep", nargs="*", default=[], help="pairs val:train to leave unchanged")
a = ap.parse_args()

path = Path(a.file)
d = pd.read_csv(path, dtype={"val_image": str, "train_image": str})
keep = {tuple(k.split(":")) for k in a.keep}

other = d.same_observer.astype(int) == 0
dup = d.label.isin(["A", "B"])
pair = list(zip(d.val_image, d.train_image))
change = other & dup & pd.Series([p not in keep for p in pair], index=d.index)

print(f"cross-observer pairs labelled A/B: {int((other & dup).sum())} | to change to C: {int(change.sum())}")
print(d.loc[change, ["val_image", "train_image", "sim", "label", "same_species", "same_date"]].to_string(index=False))

if not a.apply:
    print("\nnothing written (run again with --apply)")
else:
    backup = path.with_name(path.stem + "_before_recheck.csv")
    if not backup.exists():
        shutil.copy(path, backup)
    d.loc[change, "label"] = "C"
    d.loc[change, "is_duplicate"] = 0
    d.loc[change, "remove_image"] = ""
    d.to_csv(path, index=False)
    print(f"\nwritten {path} (backup: {backup})")
    print("next: python compare_dup_methods.py  then  python split.py --mode drop_train --duplicates_only")
