# compare.py
# Fair comparison of old (base VLM) vs new (teammate VLM), components and systems.
# Run check_names.py first: it creates the *_mapped.jsonl files used here (canonical names).
#
# Usage (inside the kit folder):
#   python compare.py
#   python compare.py --subset new_observers     # only val images whose observer is NOT in train

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0


def read(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


def fuse_with_branch(clip, spec, vlm, ids):
    """Same rule as fusion/fuse.py, plus which step produced the answer."""
    pred, branch = {}, {}
    for i in ids:
        c, s, v = clip.get(i, ""), spec.get(i, ""), vlm.get(i, "")
        votes = [x for x in (c, s, v) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        if agreed:
            pred[i], branch[i] = agreed[0], "1 majority"
        elif v:
            pred[i], branch[i] = v, "2 VLM decides"
        elif s:
            pred[i], branch[i] = s, "3 specialist"
        elif c:
            pred[i], branch[i] = c, "3 CLIP"
        else:
            pred[i], branch[i] = "", "4 not sure"
    return pred, branch


def metrics(pred, y):
    """pred, y: numpy arrays of strings ('' = not sure)."""
    ans = pred != ""
    correct = ans & (pred == y)
    return {
        "n": len(y),
        "accuracy": correct.mean() if len(y) else np.nan,
        "coverage": ans.mean() if len(y) else np.nan,
        "wrong_when_answering": (1 - correct[ans].mean()) if ans.any() else np.nan,
    }


def paired_observer_bootstrap(pa, pb, y, groups):
    """CI of (a - b) for accuracy and wrong_when_answering, resampling observers."""
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    d_acc, d_wrong = [], []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        ma, mb = metrics(pa[idx], y[idx]), metrics(pb[idx], y[idx])
        d_acc.append(ma["accuracy"] - mb["accuracy"])
        d_wrong.append(ma["wrong_when_answering"] - mb["wrong_when_answering"])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    full_a, full_b = metrics(pa, y), metrics(pb, y)
    return {
        "acc_diff": round(full_a["accuracy"] - full_b["accuracy"], 4), "acc_ci95": q(d_acc),
        "wrong_diff": round(full_a["wrong_when_answering"] - full_b["wrong_when_answering"], 4),
        "wrong_ci95": q(d_wrong),
    }


def show(title, rows):
    print(f"\n===== {title} =====")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all",
                    choices=["all", "new_observers", "shared_observers", "near_dup", "no_near_dup", "clean"])
    ap.add_argument("--dup_dir", default="dup_check_output")
    ap.add_argument("--phash_dist", type=int, default=4)
    ap.add_argument("--dino_sim", type=float, default=0.95)
    ap.add_argument("--dino_sim_same_obs", type=float, default=0.90)
    a = ap.parse_args()

    meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str})
    train_obs = set(meta[meta.split == "train"].observer_id)
    val = meta[meta.split == "val"].copy()

    # near-duplicates of a train image, from the pHash and DINOv2 scripts
    near = set()
    labelled = Path(a.dup_dir) / "duplicates_union.csv"
    if a.subset in ("near_dup", "no_near_dup", "clean") and labelled.exists():
        d = pd.read_csv(labelled, dtype={"val_image": str})
        near = set(d.val_image)
        print(f"near-duplicates: {len(near)} val images labelled A/B by eye ({labelled})")
    elif a.subset in ("near_dup", "no_near_dup", "clean"):
        ph = Path(a.dup_dir) / "val_train_near_duplicates.csv"
        dn = Path(a.dup_dir) / "dino_pairs.csv"
        if not ph.exists() and not dn.exists():
            raise SystemExit(f"no pHash/DINO outputs in {a.dup_dir}/ — pass --dup_dir")
        if ph.exists():
            d = pd.read_csv(ph, dtype={"val_image": str})
            near |= set(d.loc[d.distance <= a.phash_dist, "val_image"])
        if dn.exists():
            d = pd.read_csv(dn, dtype={"val_image": str})
            rule = (d.sim >= a.dino_sim) | ((d.sim >= a.dino_sim_same_obs) & d.same_observer)
            near |= set(d.loc[rule, "val_image"])
        print(f"near-duplicate rule: pHash<={a.phash_dist} or DINO>={a.dino_sim} "
              f"or (DINO>={a.dino_sim_same_obs} and same observer) -> {len(near)} val images")

    if a.subset == "new_observers":
        val = val[~val.observer_id.isin(train_obs)]
    elif a.subset == "shared_observers":
        val = val[val.observer_id.isin(train_obs)]
    elif a.subset == "near_dup":
        val = val[val.image_id.isin(near)]
    elif a.subset == "no_near_dup":
        val = val[~val.image_id.isin(near)]
    elif a.subset == "clean":
        val = val[~val.observer_id.isin(train_obs) & ~val.image_id.isin(near)]
    ids = list(val.image_id)
    y = val.species.to_numpy()
    groups = val.observer_id.astype(str).to_numpy()
    print(f"subset = {a.subset} | images = {len(ids)} | observers = {len(set(groups))}")

    comp = {
        "CLIP": read("val_clip_mapped.jsonl"),
        "specialist": read("val_specialist_mapped.jsonl"),
        "VLM base": read("val_base_vlm_mapped.jsonl"),
        "VLM teammate": read("val_teammate_vlm_mapped.jsonl"),
    }
    arr = lambda d: np.array([d.get(i, "") for i in ids])

    # ---------- 1. each component alone ----------
    show("1. components alone (canonical names)",
         [{"model": k, **metrics(arr(v), y)} for k, v in comp.items()])

    # ---------- 2. systems ----------
    empty = {}
    sys_none, br_none = fuse_with_branch(comp["CLIP"], comp["specialist"], empty, ids)
    sys_base, br_base = fuse_with_branch(comp["CLIP"], comp["specialist"], comp["VLM base"], ids)
    sys_tm, br_tm = fuse_with_branch(comp["CLIP"], comp["specialist"], comp["VLM teammate"], ids)
    S = {"CLIP+specialist (no VLM)": sys_none, "system + base VLM": sys_base, "system + teammate VLM": sys_tm}
    show("2. systems (same rule as fuse.py)", [{"system": k, **metrics(arr(v), y)} for k, v in S.items()])

    # ---------- 3. matched coverage: where base VLM answered vs abstained ----------
    base_v, tm_v = arr(comp["VLM base"]), arr(comp["VLM teammate"])
    answered = base_v != ""
    rows = []
    for name, mask in [("base VLM ANSWERED", answered), ("base VLM said NOT SURE", ~answered)]:
        rows.append({"images": name, "who": "VLM base", **metrics(base_v[mask], y[mask])})
        rows.append({"images": name, "who": "VLM teammate", **metrics(tm_v[mask], y[mask])})
        rows.append({"images": name, "who": "specialist", **metrics(arr(comp['specialist'])[mask], y[mask])})
        rows.append({"images": name, "who": "CLIP", **metrics(arr(comp['CLIP'])[mask], y[mask])})
    show("3. same images: where the base VLM answered vs abstained", rows)

    # ---------- 4. which rule step produced the answer ----------
    rows = []
    for name, pred, br in [("base", sys_base, br_base), ("teammate", sys_tm, br_tm)]:
        p, b = arr(pred), np.array([br[i] for i in ids])
        for step in sorted(set(b)):
            m = b == step
            rows.append({"system": name, "step": step, "images": int(m.sum()),
                         "share": m.mean(), "correct_in_step": (p[m] == y[m]).mean()})
    show("4. rule step that produced the final answer", rows)

    # ---------- 5. paired differences with observer bootstrap ----------
    pairs = [
        ("teammate sys - base sys", arr(sys_tm), arr(sys_base)),
        ("base sys - no-VLM sys", arr(sys_base), arr(sys_none)),
        ("teammate sys - no-VLM sys", arr(sys_tm), arr(sys_none)),
    ]
    show("5. paired differences (95% CI, observer bootstrap)",
         [{"comparison": n, **paired_observer_bootstrap(pa, pb, y, groups)} for n, pa, pb in pairs])

    # ---------- 6. examples: base system right or abstained, teammate system wrong ----------
    pb_, pt_ = arr(sys_base), arr(sys_tm)
    bad = ((pb_ == y) | (pb_ == "")) & (pt_ != "") & (pt_ != y)
    ex = pd.DataFrame({"image_id": ids, "truth": y, "base_system": pb_, "teammate_system": pt_,
                       "teammate_vlm": tm_v, "specialist": arr(comp["specialist"]), "clip": arr(comp["CLIP"]),
                       "teammate_step": [br_tm[i] for i in ids]})[bad]
    out = Path(f"examples_regressions_{a.subset}.csv")
    ex.to_csv(out, index=False)
    print(f"\n{bad.sum()} images where the old system was right/abstained and the new one is wrong -> {out}")
    print(ex.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
