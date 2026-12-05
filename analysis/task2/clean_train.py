# clean_train.py
# Applies every manual cleaning decision to the training list, in one reproducible step.
# Run it right after split.py (split.py rewrites splits/train.txt).
#
# Removes from splits/train.txt (never from dev/test, never from disk):
#   1. images labelled "none" (no bird) or "hard" (bird too small/blurred to identify)
#      in dup_check_output/not_bird_labels.csv  (from the check_not_bird.py gallery)
#   2. images listed in dup_check_output/manual_remove.csv  (columns: image_id,reason)
#
# Usage (inside the kit folder):
#   python clean_train.py                 # show what would be removed
#   python clean_train.py --apply         # write splits/train.txt
#   python clean_train.py --apply --keep_hard    # remove only "none", keep "hard" images

import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--keep_hard", action="store_true")
a = ap.parse_args()

D = Path("dup_check_output")
train_path = Path("splits/train.txt")
train = set(train_path.read_text().split())
dev = set(Path("splits/dev.txt").read_text().split())
test = set(Path("splits/test.txt").read_text().split())
meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str}).set_index("image_id")

rows = []
nb = D / "not_bird_labels.csv"
if nb.exists():
    d = pd.read_csv(nb, dtype={"image_id": str})
    drop = {"none"} if a.keep_hard else {"none", "hard"}
    for r in d.itertuples():
        where = "train" if r.image_id in train else "dev" if r.image_id in dev else "test" if r.image_id in test else "out"
        reason = {"none": "no_bird_in_photo", "hard": "bird_too_small_or_blurred", "bird": "bird"}[r.label]
        rows.append((r.image_id, where, reason, f"labelled '{r.label}' by eye (CLIP p_bird {float(r.p_bird):.3f})",
                     where == "train" and r.label in drop))
else:
    print(f"note: {nb} not found (download it from the check_not_bird.py gallery)")

mr = D / "manual_remove.csv"
if mr.exists():
    d = pd.read_csv(mr, dtype={"image_id": str})
    for r in d.itertuples():
        where = "train" if r.image_id in train else "dev" if r.image_id in dev else "test" if r.image_id in test else "out"
        rows.append((r.image_id, where, "manual", str(r.reason), where == "train"))
else:
    print(f"note: {mr} not found")

log = pd.DataFrame(rows, columns=["image_id", "where", "issue", "evidence", "remove_from_train"])
log["species"] = log.image_id.map(meta.species)
print("\nlabelled / listed images by issue and split:")
print(pd.crosstab(log.issue, log["where"]).to_string() if len(log) else "(none)")
rm = log[log.remove_from_train]
print(f"\nto remove from training: {len(rm)} of {len(train)}")
if len(rm):
    print(rm.groupby("issue").size().to_string())
    print("\nby species:")
    print(rm.species.value_counts().to_string())

if not a.apply:
    print("\nnothing written (run again with --apply)")
else:
    kept = sorted(train - set(rm.image_id))
    train_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    log.to_csv(D / "clean_train_log.csv", index=False)
    print(f"\nwritten {train_path}: {len(kept)} images | log: {D / 'clean_train_log.csv'}")
    print("(dev and test are unchanged: no-bird photos stay there on purpose)")
