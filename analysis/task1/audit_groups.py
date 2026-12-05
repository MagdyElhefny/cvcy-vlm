# audit_groups.py
# 1) Group leakage between train and val (observation_id, observer_id) + date format check
# 2) Effect of each issue: scores every prediction file on full val and on "cleaned" val subsets
#
# Usage (from the folder that contains dup_check_output/):
#   python audit_groups.py --kit "C:\...\CVCY-VLM4" ^
#       --preds components/val_clip.jsonl components/val_specialist.jsonl ^
#               components/val_base_vlm.jsonl components/val_teammate_vlm.jsonl ^
#               fused_base.jsonl fused_teammate.jsonl
# (paths in --preds are relative to --kit unless absolute)
#
# To get the fused files first:
#   python fusion/fuse.py --vlm components/val_base_vlm.jsonl     --out fused_base.jsonl
#   python fusion/fuse.py --vlm components/val_teammate_vlm.jsonl --out fused_teammate.jsonl

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("dup_check_output")
N_BOOT = 1000
SEED = 0


def load_preds(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                rows.append({"image_id": str(d["image_id"]), "pred": d.get("species") or ""})
    return pd.DataFrame(rows).drop_duplicates("image_id").set_index("image_id")["pred"]


def scores(df):
    """df: columns species (truth), pred ('' = not sure), observer_id"""
    ans = df.pred != ""
    correct = ans & (df.pred == df.species)
    n, n_ans = len(df), int(ans.sum())
    return {
        "n": n,
        "accuracy": correct.mean() if n else np.nan,
        "coverage": ans.mean() if n else np.nan,
        "wrong_when_answering": (1 - correct[ans].mean()) if n_ans else np.nan,
    }


def cluster_ci(df, key="accuracy"):
    """95% CI by resampling observers (images from one observer are correlated)."""
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in df.groupby("observer_id")]
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(scores(pd.concat([groups[i] for i in pick]))[key])
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--dino_sim", type=float, default=0.95)
    ap.add_argument("--dino_sim_same_obs", type=float, default=0.90)
    ap.add_argument("--phash_dist", type=int, default=4)
    a = ap.parse_args()
    kit = Path(a.kit)
    OUT_DIR.mkdir(exist_ok=True)

    meta = pd.read_csv(kit / "data" / "metadata.csv", dtype={"image_id": str})
    tr, va = meta[meta.split == "train"], meta[meta.split == "val"]
    print(f"train images: {len(tr)} | val images: {len(va)}")

    # ---------- 1. group leakage ----------
    shared_obs_id = set(tr.observation_id) & set(va.observation_id)
    shared_observer = set(tr.observer_id) & set(va.observer_id)
    va_obs_leak = va[va.observation_id.isin(shared_obs_id)]
    va_observer_leak = va[va.observer_id.isin(shared_observer)]
    print("\n===== GROUP LEAKAGE =====")
    print(f"observation_ids in both splits: {len(shared_obs_id)} "
          f"-> {len(va_obs_leak)} val images ({len(va_obs_leak)/len(va):.1%})")
    print(f"observers in both splits: {len(shared_observer)} / {va.observer_id.nunique()} val observers "
          f"-> {len(va_observer_leak)} val images ({len(va_observer_leak)/len(va):.1%})")

    # label conflicts inside one observation
    n_sp = meta.groupby("observation_id").species.nunique()
    conflict = n_sp[n_sp > 1].index
    print(f"observations with >1 species label: {len(conflict)} "
          f"({meta.observation_id.isin(conflict).sum()} images)")

    # images per observer (a few heavy observers dominate?)
    top = va.observer_id.value_counts()
    print(f"val: top-5 observers hold {top.head(5).sum()/len(va):.1%} of val images")

    # ---------- 2. date formats ----------
    print("\n===== DATES =====")
    raw = meta.date.astype(str)
    pattern = (raw.str.replace(r"\d", "9", regex=True))
    print("date patterns (9 = digit):")
    print(pattern.value_counts().head(10).to_string())
    print("months (as parsed, check for season gaps):")
    month = pd.to_datetime(meta.date, format="mixed", errors="coerce").dt.month
    print(pd.crosstab(month, meta.split).to_string())

    # ---------- 3. near-duplicate sets from your earlier scripts ----------
    near_dup = set()
    ph_path, dino_path = OUT_DIR / "val_train_near_duplicates.csv", OUT_DIR / "dino_pairs.csv"
    if ph_path.exists():
        ph = pd.read_csv(ph_path, dtype={"val_image": str})
        near_dup |= set(ph.loc[ph.distance <= a.phash_dist, "val_image"])
    if dino_path.exists():
        dp = pd.read_csv(dino_path, dtype={"val_image": str})
        rule = (dp.sim >= a.dino_sim) | ((dp.sim >= a.dino_sim_same_obs) & dp.same_observer)
        near_dup |= set(dp.loc[rule, "val_image"])
    print(f"\nnear-duplicate val images (pHash<={a.phash_dist} or DINO rule): {len(near_dup)}")

    # ---------- 4. data_issues.csv (first version) ----------
    issues = []
    for iid in va_obs_leak.image_id:
        issues.append((iid, "observation_in_train_and_val", "same observation_id in train"))
    for iid in va_observer_leak.image_id:
        issues.append((iid, "observer_in_train_and_val", "same observer_id in train"))
    for iid in near_dup:
        issues.append((iid, "near_duplicate_of_train", "pHash/DINO rule"))
    for iid in meta[meta.observation_id.isin(conflict)].image_id:
        issues.append((iid, "label_conflict_in_observation", ">1 species in one observation_id"))
    pd.DataFrame(issues, columns=["image_id", "issue", "evidence"]).to_csv(
        OUT_DIR / "data_issues_draft.csv", index=False)
    print("saved:", (OUT_DIR / "data_issues_draft.csv").resolve())

    # ---------- 5. effect of each issue on every prediction file ----------
    if not a.preds:
        return
    subsets = {
        "full val": va,
        "- same observation": va[~va.image_id.isin(va_obs_leak.image_id)],
        "- near duplicates": va[~va.image_id.isin(near_dup)],
        "- shared observers": va[~va.image_id.isin(va_observer_leak.image_id)],
        "- all of the above": va[~va.image_id.isin(set(va_obs_leak.image_id) | near_dup
                                                   | set(va_observer_leak.image_id))],
    }
    rows = []
    for p in a.preds:
        path = Path(p) if Path(p).is_absolute() else kit / p
        pred = load_preds(path)
        for name, sub in subsets.items():
            df = sub[["image_id", "species", "observer_id"]].copy()
            df["pred"] = df.image_id.map(pred).fillna("")
            s = scores(df)
            lo, hi = cluster_ci(df) if len(df) else (np.nan, np.nan)
            rows.append({"preds": path.stem, "subset": name, **s, "acc_lo": lo, "acc_hi": hi})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n===== EFFECT OF EACH ISSUE (accuracy 95% CI = observer bootstrap) =====")
    print(res.round(3).to_string(index=False))
    res.to_csv(OUT_DIR / "effect_of_issues.csv", index=False)
    print("saved:", (OUT_DIR / "effect_of_issues.csv").resolve())


if __name__ == "__main__":
    main()
