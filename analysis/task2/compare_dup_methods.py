# compare_dup_methods.py
# Compares the labelled duplicates from pHash and DINOv2.
#   - per method: labelled pairs, duplicates (A+B), precision, unique val images flagged
#   - overlap of the duplicate val images: both / pHash only / DINO only, with same vs other observer
#   - the union, saved as dup_check_output/duplicates_union.csv (input for data_issues.csv)
#
# Usage (inside the kit folder):
#   python compare_dup_methods.py
#   python compare_dup_methods.py --phash dup_check_output/phash_labels.csv --dino dup_check_output/dino_labels.csv

import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--phash", default="dup_check_output/phash_labels.csv")
ap.add_argument("--dino", default="dup_check_output/dino_labels.csv")
ap.add_argument("--out", default="dup_check_output/duplicates_union.csv")
ap.add_argument("--n_val", type=int, default=1161)
a = ap.parse_args()

ph = pd.read_csv(a.phash, dtype={"val_image": str, "train_image": str})
dn = pd.read_csv(a.dino, dtype={"val_image": str, "train_image": str})
for d in (ph, dn):
    d["dup"] = d.label.isin(["A", "B"])
    d["same_observer"] = d.same_observer.astype(int).astype(bool)

# ---------- 1. each method ----------
rows = []
for name, d in [("pHash", ph), ("DINOv2", dn)]:
    rows.append({
        "method": name, "labelled pairs": len(d), "duplicate pairs (A+B)": int(d.dup.sum()),
        "precision": round(d.dup.mean(), 3) if len(d) else None,
        "dup val images": d[d.dup].val_image.nunique(),
        "dup pairs, same observer": int((d.dup & d.same_observer).sum()),
        "dup pairs, other observer": int((d.dup & ~d.same_observer).sum()),
    })
print("===== 1. each method (labelled pairs only) =====")
print(pd.DataFrame(rows).to_string(index=False))

# precision by level
print("\npHash: duplicate rate per distance and observer")
print(ph.groupby(["distance", "same_observer"]).dup.agg(["size", "sum", "mean"]).round(3).to_string())
print("\nDINOv2: duplicate rate per band and observer")
print(dn.groupby(["band", "same_observer"]).dup.agg(["size", "sum", "mean"]).round(3)
      .sort_index(ascending=False).to_string())

# ---------- 2. overlap of duplicate val images ----------
P = set(ph[ph.dup].val_image)
D = set(dn[dn.dup].val_image)
print("\n===== 2. duplicate val images found by each method =====")
print(f"both:        {len(P & D)}")
print(f"pHash only:  {len(P - D)}")
print(f"DINOv2 only: {len(D - P)}")
print(f"union:       {len(P | D)}  ({len(P | D) / a.n_val:.1%} of {a.n_val} val images)")

other_obs_dino = dn[dn.dup & ~dn.same_observer]
print(f"\nDINOv2 duplicates from a DIFFERENT observer (not caught by an observer split): {len(other_obs_dino)} pairs")
if len(other_obs_dino):
    print(other_obs_dino[["val_image", "train_image", "sim", "label", "same_species"]].to_string(index=False))

only_dino = dn[dn.dup & dn.val_image.isin(D - P)]
if len(only_dino):
    print("\nexamples found by DINOv2 but not pHash:")
    print(only_dino[["val_image", "train_image", "sim", "same_observer", "label"]].head(10).to_string(index=False))

# ---------- 3. union file ----------
u = pd.concat([
    ph[ph.dup].assign(method="pHash", score=ph.distance.astype(str).radd("distance "))[
        ["val_image", "train_image", "method", "score", "same_observer", "label"]],
    dn[dn.dup].assign(method="DINOv2", score=dn.sim.map(lambda s: f"sim {s:.3f}"))[
        ["val_image", "train_image", "method", "score", "same_observer", "label"]],
], ignore_index=True)
u.to_csv(a.out, index=False)
print(f"\nsaved {len(u)} duplicate pairs ({u.val_image.nunique()} val images) -> {a.out}")
