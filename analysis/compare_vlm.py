# compare_vlm.py
# Our fine-tuned VLM vs the teammate's VLM (and the base VLM), on the SAME dev images.
# Dev only: test is not touched here.
#
# Needs (run inside the kit folder):
#   data/metadata.csv, splits/dev.txt
#   components/val_teammate_vlm.jsonl, components/val_base_vlm.jsonl  (+ the *_mapped.jsonl from check_names.py)
#   preds/adapter_dev.jsonl          (from the Kaggle outputs.zip)
#   dup_check_output/duplicates_union.csv  (optional; for the "clean" subset)
#
# Usage:
#   python compare_vlm.py                      # all dev images
#   python compare_vlm.py --subset clean       # dev images with no train observer and no near-duplicate in train

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT, SEED = 2000, 0


def read_jsonl(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["image_id"] = df.image_id.astype(str)
    return df.set_index("image_id")


def auroc(score, correct):
    pos, neg = score[correct], score[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def selective_acc(score, correct, cov):
    """Accuracy on the `cov` fraction of images with the highest score (ties broken by order)."""
    k = max(1, int(round(cov * len(score))))
    keep = np.argsort(-score, kind="stable")[:k]
    return correct[keep].mean()


def boot_diff(a, b, groups):
    """95% CI of mean(a) - mean(b), resampling observers."""
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    d = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        d.append(a[pick].mean() - b[pick].mean())
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all", choices=["all", "clean", "new_observers", "no_near_dup"])
    ap.add_argument("--ours", default="preds/adapter_dev.jsonl")
    ap.add_argument("--dev", default="splits/dev.txt")
    ap.add_argument("--dups", default="dup_check_output/duplicates_union.csv")
    a = ap.parse_args()

    meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str}).set_index("image_id")
    train_obs = set(meta[meta.split == "train"].observer_id)
    ids = [l.strip() for l in Path(a.dev).read_text().splitlines() if l.strip()]
    near = set()
    if Path(a.dups).exists():
        near = set(pd.read_csv(a.dups, dtype={"val_image": str}).val_image)
    if a.subset in ("clean", "new_observers"):
        ids = [i for i in ids if meta.observer_id[i] not in train_obs]
    if a.subset in ("clean", "no_near_dup"):
        ids = [i for i in ids if i not in near]

    y = meta.species.reindex(ids).to_numpy()
    groups = meta.observer_id.reindex(ids).astype(str).to_numpy()
    print(f"subset = {a.subset} | dev images = {len(ids)} | observers = {len(set(groups))}\n")

    models = {}
    ours = read_jsonl(a.ours).reindex(ids)
    models["ours (adapter)"] = dict(pred=ours.species_top.fillna("").to_numpy(),
                                    tp=ours.token_prob.astype(float).to_numpy(), stated=None)
    for name, f in [("teammate", "val_teammate_vlm"), ("base", "val_base_vlm")]:
        raw = read_jsonl(f"components/{f}.jsonl").reindex(ids)
        mapped_path = Path(f"{f}_mapped.jsonl")
        sp = read_jsonl(mapped_path).reindex(ids).species if mapped_path.exists() else raw.species
        models[name] = dict(pred=sp.fillna("").to_numpy(),
                            tp=pd.to_numeric(raw.get("token_prob"), errors="coerce").fillna(0).to_numpy(),
                            stated=pd.to_numeric(raw.get("confidence"), errors="coerce").fillna(0).to_numpy())

    rows = []
    for name, m in models.items():
        correct = (m["pred"] == y) & (m["pred"] != "")
        m["correct"] = correct
        r = {"model": name,
             "top1 acc": correct.mean(),
             "answers": (m["pred"] != "").mean(),
             "AUROC token_prob": auroc(m["tp"], correct),
             "AUROC stated conf": auroc(m["stated"], correct) if m["stated"] is not None else np.nan}
        for cov in (0.5, 0.75, 0.9):
            r[f"acc @ top {int(cov*100)}% by token_prob"] = selective_acc(m["tp"], correct, cov)
        rows.append(r)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\npaired difference in top1 accuracy (95% CI, observer bootstrap):")
    for other in ("teammate", "base"):
        a_, b_ = models["ours (adapter)"]["correct"].astype(float), models[other]["correct"].astype(float)
        lo, hi = boot_diff(a_, b_, groups)
        print(f"  ours - {other:8s}: {a_.mean() - b_.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
