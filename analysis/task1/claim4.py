# claim4.py
# Claim 4: "CLIP is the weakest component, so we can drop it."
# 1) Each component alone, with raw names and with mapped names.
# 2) Leave-one-out: the same fusion rule with CLIP / specialist / VLM removed.
# 3) How often CLIP's vote decides a correct (or wrong) majority.
# Needs the *_mapped.jsonl files from make_mapped.py.
#
# Usage (inside the kit folder):
#   python claim4.py

import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0


def read(path):
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str})
val = meta[meta.split == "val"]
ids = list(val.image_id)
y = val.species.to_numpy()
groups = val.observer_id.astype(str).to_numpy()


def arr(d):
    return np.array([d.get(i, "") for i in ids])


def metrics(p):
    a = p != ""
    c = a & (p == y)
    return {"accuracy": c.mean(), "coverage": a.mean(),
            "wrong_when_answering": (1 - c[a].mean()) if a.any() else np.nan}


def fuse(clip, spec, vlm):
    """Same rule as fusion/fuse.py; a missing component = empty dict."""
    out = []
    for i in ids:
        c, s, v = clip.get(i, ""), spec.get(i, ""), vlm.get(i, "")
        votes = [x for x in (c, s, v) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        out.append(agreed[0] if agreed else v or s or c)
    return np.array(out)


def paired_ci(pa, pb):
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in uniq}
    da, dw = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([by_g[g] for g in rng.choice(uniq, len(uniq))])
        ma = metrics_sub(pa, idx)
        mb = metrics_sub(pb, idx)
        da.append(ma[0] - mb[0])
        dw.append(ma[1] - mb[1])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return q(da), q(dw)


def metrics_sub(p, idx):
    p, t = p[idx], y[idx]
    a = p != ""
    c = a & (p == t)
    return c.mean(), (1 - c[a].mean()) if a.any() else np.nan


raw = {"CLIP": read("components/val_clip.jsonl"), "specialist": read("components/val_specialist.jsonl"),
       "VLM base": read("components/val_base_vlm.jsonl"), "VLM teammate": read("components/val_teammate_vlm.jsonl")}
mp = {"CLIP": read("val_clip_mapped.jsonl"), "specialist": read("val_specialist_mapped.jsonl"),
      "VLM base": read("val_base_vlm_mapped.jsonl"), "VLM teammate": read("val_teammate_vlm_mapped.jsonl")}

pd.set_option("display.width", 220)

# ---------- 1. components alone ----------
rows = []
for k in raw:
    r, m = metrics(arr(raw[k])), metrics(arr(mp[k]))
    rows.append({"component": k,
                 "acc_raw_names": r["accuracy"], "wrong_raw_names": r["wrong_when_answering"],
                 "acc_mapped": m["accuracy"], "coverage": m["coverage"], "wrong_mapped": m["wrong_when_answering"]})
print("===== 1. each component alone =====")
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ---------- 2. leave-one-out ----------
E = {}
print("\n===== 2. leave-one-out: same rule, one component removed (mapped names) =====")
rows = []
for vlm_name in ["VLM base", "VLM teammate"]:
    full = fuse(mp["CLIP"], mp["specialist"], mp[vlm_name])
    variants = {
        "all three": full,
        "without CLIP": fuse(E, mp["specialist"], mp[vlm_name]),
        "without specialist": fuse(mp["CLIP"], E, mp[vlm_name]),
        "without VLM": fuse(mp["CLIP"], mp["specialist"], E),
    }
    for name, p in variants.items():
        row = {"VLM": vlm_name, "system": name, **metrics(p)}
        if name != "all three":
            ci_a, ci_w = paired_ci(p, full)
            m_full, m_p = metrics(full), metrics(p)
            row["acc_vs_all"] = m_p["accuracy"] - m_full["accuracy"]
            row["acc_ci95"] = ci_a
            row["wrong_vs_all"] = m_p["wrong_when_answering"] - m_full["wrong_when_answering"]
            row["wrong_ci95"] = ci_w
        rows.append(row)
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ---------- 3. CLIP's role in the deployed (teammate) system ----------
c, s, v = arr(mp["CLIP"]), arr(mp["specialist"]), arr(mp["VLM teammate"])
final = fuse(mp["CLIP"], mp["specialist"], mp["VLM teammate"])
no_clip = fuse(E, mp["specialist"], mp["VLM teammate"])
changed = final != no_clip
print("\n===== 3. images where removing CLIP changes the deployed system's answer =====")
print(f"changed: {changed.sum()} of {len(ids)}")
print(f"  with CLIP correct, without CLIP wrong: {((final == y) & (no_clip != y) & changed).sum()}")
print(f"  with CLIP wrong, without CLIP correct: {((final != y) & (no_clip == y) & changed).sum()}")
print(f"  both wrong:                            {((final != y) & (no_clip != y) & changed).sum()}")

ex = pd.DataFrame({"image_id": ids, "truth": y, "clip": c, "specialist": s, "vlm_teammate": v,
                   "with_clip": final, "without_clip": no_clip})[changed & (final == y)]
ex.to_csv("claim4_clip_helps.csv", index=False)
print("\nexamples where CLIP's vote fixes the answer -> claim4_clip_helps.csv")
print(ex.head(8).to_string(index=False))
