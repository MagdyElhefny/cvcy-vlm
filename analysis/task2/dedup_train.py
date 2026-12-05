# dedup_train.py
# Removes exact copies INSIDE the training set (pHash distance <= 0 by default), keeping one image per group.
# Not leakage (both copies are in train), but a duplicated photo counts twice in training.
#
# Uses dup_check_output/within_train_near_duplicates.csv from the pHash script.
# Rewrites splits/train.txt (backup: splits/train_before_dedup.txt) and logs every removal.
#
# Usage (inside the kit folder, after split.py):
#   python dedup_train.py              # show what would be removed
#   python dedup_train.py --apply      # write splits/train.txt

import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--max_distance", type=int, default=0)
ap.add_argument("--apply", action="store_true")
a = ap.parse_args()

train_path = Path("splits/train.txt")
train = set(train_path.read_text().split())
d = pd.read_csv("dup_check_output/within_train_near_duplicates.csv", dtype={"img_a": str, "img_b": str})
d = d[(d.distance <= a.max_distance) & d.img_a.isin(train) & d.img_b.isin(train)]

# group copies with union-find, keep the lowest image_id of each group
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for r in d.itertuples():
    ra, rb = find(r.img_a), find(r.img_b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str, "observer_id": str}).set_index("image_id")
groups = {}
for x in parent:
    groups.setdefault(find(x), []).append(x)
rows = []
for root, members in groups.items():
    keep = min(members)
    for m in sorted(members):
        if m != keep:
            rows.append((m, "exact_duplicate_within_train", f"pHash distance <= {a.max_distance} to {keep} (kept)",
                         meta.loc[m, "species"], meta.loc[keep, "species"],
                         meta.loc[m, "observer_id"] == meta.loc[keep, "observer_id"]))
log = pd.DataFrame(rows, columns=["image_id", "issue", "evidence", "species", "kept_species", "same_observer"])

print(f"pairs with distance <= {a.max_distance} inside train: {len(d)}")
print(f"duplicate groups: {len(groups)} | images to remove: {len(log)} of {len(train)}")
if len(log):
    print(f"same observer: {int(log.same_observer.sum())} | different observer: {int((~log.same_observer).sum())}")
    diff = log[log.species != log.kept_species]
    print(f"copies with a DIFFERENT species label from the kept image: {len(diff)}")
    if len(diff):
        print(diff[["image_id", "species", "kept_species", "evidence"]].to_string(index=False))

if not a.apply:
    print("\nnothing written (run again with --apply)")
else:
    backup = train_path.with_name("train_before_dedup.txt")
    if not backup.exists():
        shutil.copy(train_path, backup)
    kept = sorted(train - set(log.image_id))
    train_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    log.to_csv("dup_check_output/train_dedup.csv", index=False)
    print(f"\nwritten {train_path}: {len(kept)} images (backup: {backup})")
    print("log: dup_check_output/train_dedup.csv")
