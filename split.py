# split.py
# Builds a leakage-free split, reproducibly.
#
# Constraint: CLIP / specialist predictions exist only for the original `val` images, so the
# evaluation pool (dev + test) must come from `val`. `train` is used only to train our VLM.
#
# Steps
#   1. Link images that must stay on the same side:
#        - same observer_id
#        - near-duplicates: pHash distance <= --phash_dist, or DINOv2 sim >= --dino_sim,
#          or (DINOv2 sim >= --dino_sim_same_obs and same observer)
#      Linked images form groups (union-find).
#   2. Train pool = train images whose group contains NO val image (linked ones are dropped from training).
#   3. Inside the eval pool, exact copies (pHash distance <= --exact_dist) keep one image (lowest image_id).
#   4. Eval pool is split into dev / test by group (whole groups, never split), seeded.
#   5. Writes splits/*.txt, splits/groups.csv and dup_check_output/split_issues.csv (for data_issues.csv).
#
# Usage (inside the kit folder, after the pHash and DINOv2 scripts):
#   python split.py
#   python split.py --phash_dist 4 --dino_sim 0.95 --dino_sim_same_obs 0.90 --test_frac 0.5 --seed 0

import argparse
import hashlib
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/metadata.csv")
ap.add_argument("--dup_dir", default="dup_check_output")
ap.add_argument("--out", default="splits")
ap.add_argument("--phash_dist", type=int, default=4)
ap.add_argument("--exact_dist", type=int, default=0)
ap.add_argument("--dino_sim", type=float, default=0.95)
ap.add_argument("--dino_sim_same_obs", type=float, default=0.90)
ap.add_argument("--test_frac", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dup_labels", default="dup_check_output/duplicates_union.csv",
                help="pairs labelled A/B by eye; if this file exists it replaces the pHash/DINO threshold rule")
ap.add_argument("--duplicates_only", action="store_true",
                help="link images only by near-duplicates, not by shared observer")
ap.add_argument("--mode", choices=["drop_train", "drop_val"], default="drop_train",
                help="drop_train: linked train images leave training, all val is evaluated; "
                     "drop_val: linked val images leave evaluation, all train is kept")
a = ap.parse_args()

meta = pd.read_csv(a.meta, dtype={"image_id": str, "observer_id": str, "observation_id": str})
dup = Path(a.dup_dir)
out = Path(a.out)
out.mkdir(exist_ok=True)

# ---------- union-find ----------
parent = {i: i for i in meta.image_id}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(x, y, reason, links):
    if x in parent and y in parent:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
        links.append((x, y, reason))


links = []
# same observer (skipped with --duplicates_only)
if not a.duplicates_only:
    for _, g in meta.groupby("observer_id"):
        ids = sorted(g.image_id)
        for x in ids[1:]:
            union(ids[0], x, "same_observer", links)

# near-duplicates (val-train and within splits)
n_dup_links = 0
dup_source = "pHash/DINO threshold rule"
labelled = Path(a.dup_labels)
if labelled.exists():
    dup_source = f"labelled pairs ({labelled})"
    d = pd.read_csv(labelled, dtype={"val_image": str, "train_image": str})
    for r in d.itertuples():
        union(r.val_image, r.train_image, f"labelled_{r.label}_{r.method}_{str(r.score).replace(' ', '_')}", links)
        n_dup_links += 1
ph = dup / "val_train_near_duplicates.csv"
if ph.exists() and not labelled.exists():
    d = pd.read_csv(ph, dtype={"val_image": str, "train_image": str})
    for r in d[d.distance <= a.phash_dist].itertuples():
        union(r.val_image, r.train_image, f"phash_distance_{r.distance}", links); n_dup_links += 1
for name in ["within_val_near_duplicates.csv", "within_train_near_duplicates.csv"]:
    p = dup / name
    if p.exists() and not labelled.exists():   # unreviewed pairs are only used when no labels exist
        d = pd.read_csv(p, dtype={"img_a": str, "img_b": str})
        for r in d[d.distance <= a.phash_dist].itertuples():
            union(r.img_a, r.img_b, f"phash_distance_{r.distance}", links); n_dup_links += 1
dn = dup / "dino_pairs.csv"
if dn.exists() and not labelled.exists():
    d = pd.read_csv(dn, dtype={"val_image": str, "train_image": str})
    rule = (d.sim >= a.dino_sim) | ((d.sim >= a.dino_sim_same_obs) & d.same_observer)
    for r in d[rule].itertuples():
        union(r.val_image, r.train_image, f"dino_sim_{r.sim:.3f}", links); n_dup_links += 1
if n_dup_links == 0:
    print(f"WARNING: no near-duplicate files found in {dup}/ — grouping by observer only")

meta["group"] = meta.image_id.map(find)

# ---------- 2. train pool / eval pool, depending on --mode ----------
groups_with_val = set(meta.loc[meta.split == "val", "group"])
groups_with_train = set(meta.loc[meta.split == "train", "group"])
tr = meta[meta.split == "train"]
va_all = meta[meta.split == "val"].copy()
if a.mode == "drop_train":
    dropped_train = tr[tr.group.isin(groups_with_val)]
    train_pool = tr[~tr.group.isin(groups_with_val)]
    dropped_val = va_all.iloc[0:0]
    va = va_all
else:  # drop_val
    dropped_train = tr.iloc[0:0]
    train_pool = tr
    dropped_val = va_all[va_all.group.isin(groups_with_train)]
    va = va_all[~va_all.group.isin(groups_with_train)].copy()

# ---------- 3. exact copies inside the eval pool ----------
exact_drop = {}
p = dup / "within_val_near_duplicates.csv"
if p.exists():
    d = pd.read_csv(p, dtype={"img_a": str, "img_b": str})
    for r in d[d.distance <= a.exact_dist].itertuples():
        keep, drop = sorted([r.img_a, r.img_b])
        if keep not in exact_drop:
            exact_drop.setdefault(drop, keep)
exact_drop = {k: v for k, v in exact_drop.items() if k in set(va.image_id)}
eval_pool = va[~va.image_id.isin(exact_drop)]

# ---------- 4. dev / test by group (seeded hash) ----------
def h(gid):
    return int(hashlib.md5(f"{a.seed}:{gid}".encode()).hexdigest(), 16)


if a.duplicates_only:
    # train keeps shared observers, but dev and test never share one: link eval images by observer too
    eval_pool = eval_pool.copy()
    for _, g in eval_pool.groupby("observer_id"):
        ids = sorted(g.image_id)
        for x in ids[1:]:
            union(ids[0], x, "same_observer_eval", [])
    eval_pool["group"] = eval_pool.image_id.map(find)

gsize = eval_pool.groupby("group").size()
order = sorted(gsize.index, key=h)
test_groups, n_test, target = set(), 0, a.test_frac * len(eval_pool)
for gid in order:
    if n_test >= target:
        break
    test_groups.add(gid); n_test += gsize[gid]
test = eval_pool[eval_pool.group.isin(test_groups)]
dev = eval_pool[~eval_pool.group.isin(test_groups)]

# ---------- 5. write ----------
for name, df in [("train", train_pool), ("dev", dev), ("test", test)]:
    (out / f"{name}.txt").write_text("\n".join(sorted(df.image_id)) + "\n", encoding="utf-8")
meta[["image_id", "split", "observer_id", "group"]].to_csv(out / "groups.csv", index=False)

# issues for data_issues.csv
reason_by_id = {}
for x, y, r in links:
    if r != "same_observer":
        reason_by_id.setdefault(x, f"{r} with {y}")
        reason_by_id.setdefault(y, f"{r} with {x}")
val_obs = set(va_all.observer_id)
train_obs = set(tr.observer_id)
rows = []
for r in dropped_train.itertuples():
    if r.image_id in reason_by_id:
        rows.append((r.image_id, "near_duplicate_of_val_image", reason_by_id[r.image_id] + "; dropped from training"))
    elif r.observer_id in val_obs:
        rows.append((r.image_id, "observer_also_in_val", f"observer {r.observer_id}; dropped from training"))
    else:
        rows.append((r.image_id, "linked_to_val_group", f"group {r.group}; dropped from training"))
for r in dropped_val.itertuples():
    if r.image_id in reason_by_id:
        rows.append((r.image_id, "near_duplicate_of_train_image", reason_by_id[r.image_id] + "; dropped from evaluation"))
    elif r.observer_id in train_obs:
        rows.append((r.image_id, "observer_also_in_train", f"observer {r.observer_id}; dropped from evaluation"))
    else:
        rows.append((r.image_id, "linked_to_train_group", f"group {r.group}; dropped from evaluation"))
for drop, keep in exact_drop.items():
    rows.append((drop, "exact_duplicate_in_val", f"pHash distance <= {a.exact_dist} to {keep} (kept)"))
issues = pd.DataFrame(rows, columns=["image_id", "issue", "evidence"])
issues.to_csv(dup / "split_issues.csv", index=False)

# ---------- summary ----------
print(f"mode={a.mode} | grouping={'duplicates only' if a.duplicates_only else 'observer + duplicates'} | settings: phash<={a.phash_dist}, dino>={a.dino_sim} or (>={a.dino_sim_same_obs} & same observer), "
      f"exact<={a.exact_dist}, test_frac={a.test_frac}, seed={a.seed}")
print(f"near-duplicate links used: {n_dup_links} (source: {dup_source})")
print(f"train: {len(tr)} -> {len(train_pool)} kept, {len(dropped_train)} dropped (linked to a val image)")
print(f"val:   {len(va_all)} -> {len(va)} kept, {len(dropped_val)} dropped (linked to a train image)")
print(issues[issues.issue != "exact_duplicate_in_val"].issue.value_counts().to_string())
print(f"eval pool: {len(va)} -> {len(eval_pool)} after removing {len(exact_drop)} exact copies")
print(f"dev:   {len(dev)} images, {dev.group.nunique()} groups, {dev.observer_id.nunique()} observers")
print(f"test:  {len(test)} images, {test.group.nunique()} groups, {test.observer_id.nunique()} observers")
print(f"overlap checks -> observers dev&test: {len(set(dev.observer_id) & set(test.observer_id))}, "
      f"observers train&eval: {len(set(train_pool.observer_id) & set(eval_pool.observer_id))}, "
      f"groups dev&test: {len(set(dev.group) & set(test.group))}")
sp = pd.DataFrame({"train": train_pool.species.value_counts(), "dev": dev.species.value_counts(),
                   "test": test.species.value_counts()}).fillna(0).astype(int)
print("\nimages per species:")
print(sp.to_string())
print(f"\nwritten: {out}/train.txt, dev.txt, test.txt, groups.csv and {dup}/split_issues.csv")
