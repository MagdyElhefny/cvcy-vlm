# fuse_drop.py
# Same rule as fusion/fuse.py, with one component removed (treated as "not sure" everywhere).
# Uses canonical names (*_mapped.jsonl from make_mapped.py) by default.
#
# Usage (inside the kit folder):
#   python fuse_drop.py --drop clip       --vlm val_teammate_vlm_mapped.jsonl --out tm_no_clip.jsonl
#   python fuse_drop.py --drop specialist --vlm val_teammate_vlm_mapped.jsonl --out tm_no_spec.jsonl
#   python fuse_drop.py --drop none       --vlm val_teammate_vlm_mapped.jsonl --out tm_all.jsonl
#   (use val_base_vlm_mapped.jsonl for the old VLM)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--drop", choices=["clip", "specialist", "none"], required=True)
ap.add_argument("--vlm", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--clip", default="val_clip_mapped.jsonl")
ap.add_argument("--spec", default="val_specialist_mapped.jsonl")
a = ap.parse_args()

clip = {} if a.drop == "clip" else read(a.clip)
spec = {} if a.drop == "specialist" else read(a.spec)
vlm = read(a.vlm)

meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str})
val = meta[meta.split == "val"]
labels = dict(zip(val.image_id, val.species))
ids = list(val.image_id)

fused, step = {}, {}
for i in ids:
    c, s, v = clip.get(i, ""), spec.get(i, ""), vlm.get(i, "")
    votes = [x for x in (c, s, v) if x]
    agreed = [x for x in set(votes) if votes.count(x) >= 2]
    if agreed:
        fused[i], step[i] = agreed[0], "1 majority"
    elif v:
        fused[i], step[i] = v, "2 VLM decides"
    elif s:
        fused[i], step[i] = s, "3 specialist"
    elif c:
        fused[i], step[i] = c, "3 CLIP"
    else:
        fused[i], step[i] = "", "4 not sure"

Path(a.out).write_text("".join(json.dumps({"image_id": i, "species": fused[i]}) + "\n" for i in ids),
                       encoding="utf-8")

p = np.array([fused[i] for i in ids])
y = np.array([labels[i] for i in ids])
ans = p != ""
ok = ans & (p == y)
print(f"dropped: {a.drop} | VLM: {a.vlm} | n = {len(ids)}")
print(f"accuracy = {ok.mean():.4f} | coverage = {ans.mean():.4f} | "
      f"wrong when answering = {1 - ok[ans].mean():.4f}")
print(f"identical to the VLM alone on {np.mean([fused[i] == vlm.get(i, '') for i in ids]):.1%} of images")

s = pd.Series(step)
tab = pd.DataFrame({"images": s.value_counts().sort_index()})
tab["correct_in_step"] = [np.mean([fused[i] == labels[i] for i in ids if step[i] == k]) for k in tab.index]
print(tab.round(3).to_string())
print("saved:", a.out)
