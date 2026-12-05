# reproduce_notes.py
# 1) Reproduce the teammate's numbers for the base VLM from the "raw" field:
#    top-1 accuracy (claimed 51.7%) and ECE of the STATED confidence (claimed 0.38).
# 2) Show which confidence carries information: stated "confidence" vs computed "token_prob".
# 3) Counterfactual: the same fusion rule, but the teammate VLM abstains when token_prob < t.
#    NOTE: this is exploratory on val. The final threshold must be chosen on a dev split (Task 4).
#
# Usage (inside the kit folder):
#   python reproduce_notes.py

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- name mapping (same as make_mapped.py) ----------
def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


tax = pd.read_csv("taxonomy.csv")
canon = set(tax.scientific_name.astype(str).str.strip())
lookup = {norm(s): s for s in canon}
for _, r in tax.iterrows():
    for c in ("common_name", "synonyms"):
        if pd.notna(r[c]):
            for alias in re.split(r"[;|,/]", str(r[c])):
                if alias.strip():
                    lookup.setdefault(norm(alias), str(r.scientific_name).strip())


def to_canon(name):
    """'Passer domesticus (House Sparrow)' -> 'Passer domesticus'; synonyms/common names mapped."""
    if not name:
        return ""
    name = str(name).strip()
    if norm(name) in lookup:
        return lookup[norm(name)]
    m = re.match(r"^(.*?)\s*\((.*?)\)\s*$", name)       # "sci (common)"
    if m:
        for part in m.groups():
            if norm(part) in lookup:
                return lookup[norm(part)]
    return name


def parse_raw(raw):
    """Extract species and stated confidence from the model's raw text."""
    txt = re.sub(r"```(json)?", "", str(raw)).strip()
    try:
        d = json.loads(txt)
        return d.get("species", ""), d.get("confidence", np.nan)
    except Exception:
        sp = re.search(r'"species"\s*:\s*"([^"]*)"', txt)
        cf = re.search(r'"confidence"\s*:\s*([0-9.]+)', txt)
        return (sp.group(1) if sp else ""), (float(cf.group(1)) if cf else np.nan)


def load_vlm(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["image_id"] = df.image_id.astype(str)
    parsed = df.raw.apply(parse_raw)
    df["raw_species"] = [to_canon(p[0]) for p in parsed]
    df["stated_conf"] = pd.to_numeric([p[1] for p in parsed], errors="coerce")
    df["species"] = df.species.fillna("").apply(to_canon)
    return df.set_index("image_id")


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if lo == 0:
            m |= conf == 0
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def auroc(score, correct):
    pos, neg = score[correct], score[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str})
val = meta[meta.split == "val"]
labels = dict(zip(val.image_id, val.species))
ids = list(val.image_id)
y = np.array([labels[i] for i in ids])

base = load_vlm("components/val_base_vlm.jsonl")
tm = load_vlm("components/val_teammate_vlm.jsonl")

# ---------- 1 + 2. top-1 from raw, stated confidence vs token_prob ----------
print("===== 1-2. VLM alone, forced top-1 (from 'raw'), all 1161 val images =====")
rows = []
for name, df in [("base", base), ("teammate", tm)]:
    pred = np.array([df.raw_species.get(i, "") for i in ids])
    correct = pred == y
    stated = np.array([df.stated_conf.get(i, np.nan) for i in ids], dtype=float)
    tp = np.array([df.token_prob.get(i, np.nan) for i in ids], dtype=float)
    ok_s, ok_t = ~np.isnan(stated), ~np.isnan(tp)
    rows.append({
        "model": name,
        "top1_accuracy": correct.mean(),
        "unparsed_raw": int((pred == "").sum()),
        "non_canonical_raw": int(((pred != "") & ~np.isin(pred, list(canon))).sum()),
        "stated_conf_distinct": int(pd.Series(stated[ok_s]).nunique()),
        "stated_conf_mean": np.nanmean(stated),
        "ECE_stated": ece(stated[ok_s], correct[ok_s]),
        "AUROC_stated": auroc(stated[ok_s], correct[ok_s]),
        "ECE_token_prob": ece(tp[ok_t], correct[ok_t]),
        "AUROC_token_prob": auroc(tp[ok_t], correct[ok_t]),
    })
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("Teammate's notes claim: base top-1 51.7%, teammate 83.7%; ECE 0.38 (base) vs 0.11 (teammate).")

# how the base abstained: token_prob of answered vs abstained
ans = base.species != ""
print(f"\nbase abstention: answered {ans.sum()} | min token_prob among answered "
      f"{base.token_prob[ans].min():.3f} | max token_prob among abstained {base.token_prob[~ans].max():.3f}")
print("   (if answered-min > abstained-max, the base used a token_prob threshold in between)")

# ---------- 3. counterfactual: teammate VLM abstains on token_prob ----------
def read(path):
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


clip = read("val_clip_mapped.jsonl")
spec = read("val_specialist_mapped.jsonl")


def fuse(vlm):
    out = []
    for i in ids:
        votes = [s for s in (clip.get(i, ""), spec.get(i, ""), vlm.get(i, "")) if s]
        agreed = [s for s in set(votes) if votes.count(s) >= 2]
        out.append(agreed[0] if agreed else vlm.get(i, "") or spec.get(i, "") or clip.get(i, ""))
    return np.array(out)


def metrics(p):
    a = p != ""
    c = a & (p == y)
    return {"accuracy": c.mean(), "coverage": a.mean(), "wrong_when_answering": 1 - c[a].mean()}


rows = [{"system": "old (base VLM, as deployed before)", **metrics(fuse(base.species.to_dict()))},
        {"system": "new (teammate VLM, stated conf >= 0.9)", **metrics(fuse(tm.species.to_dict()))}]
for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
    v = {i: (tm.species[i] if tm.token_prob[i] >= t else "") for i in ids}
    rows.append({"system": f"new, teammate VLM abstains if token_prob < {t}", **metrics(fuse(v))})
print("\n===== 3. same fusion rule; only the VLM's abstention changes (EXPLORATORY, on val) =====")
print(pd.DataFrame(rows).round(4).to_string(index=False))
