# check_conf.py
# Is the VLM's stated confidence informative, or a constant?
# Prints the fields in each VLM file, the confidence distribution, ECE,
# and whether confidence separates right from wrong answers (AUROC; 0.5 = useless).
#
# Usage (inside the kit folder):
#   python check_conf.py

import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ["components/val_base_vlm.jsonl", "components/val_teammate_vlm.jsonl"]

meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str})
labels = dict(zip(meta.image_id, meta.species))


def auroc(score, correct):
    """Probability that a random correct answer has higher confidence than a random wrong one."""
    pos, neg = score[correct], score[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


for f in FILES:
    rows = [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["image_id"] = df.image_id.astype(str)
    df["species"] = df.species.fillna("")
    print(f"\n===== {f} ({len(df)} lines) =====")
    print("fields:", list(df.columns))
    print("first 3 lines:")
    for r in rows[:3]:
        print("  ", json.dumps(r)[:200])

    num_cols = [c for c in df.columns if c not in ("image_id", "species")
                and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
    if not num_cols:
        print("no numeric confidence field in this file")
        continue

    for c in num_cols:
        conf = pd.to_numeric(df[c], errors="coerce")
        print(f"\nfield '{c}': {conf.notna().sum()} values")
        print("  distinct values:", conf.nunique())
        print("  most common:", conf.round(3).value_counts().head(5).to_dict())
        print("  quantiles 0/5/25/50/75/95/100%:",
              np.round(conf.quantile([0, .05, .25, .5, .75, .95, 1]).to_numpy(), 3).tolist())

        ans = (df.species != "") & conf.notna()
        y = df.image_id.map(labels)
        correct = (df.species == y)[ans].to_numpy()
        cf = conf[ans].to_numpy(dtype=float)
        print(f"  answered with a confidence: {ans.sum()} | accuracy on them: {correct.mean():.3f}")
        print(f"  mean confidence: {cf.mean():.3f} | ECE: {ece(cf, correct):.3f}")
        print(f"  AUROC (confidence separates right vs wrong; 0.5 = no information): {auroc(cf, correct):.3f}")
        for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
            m = cf >= t
            if m.any():
                print(f"  if abstain below {t:.2f}: keep {m.mean():.1%} | accuracy on kept {correct[m].mean():.3f}")
