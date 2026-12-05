# check_names.py
# 1) Which predicted names are NOT canonical scientific names from taxonomy.csv?
# 2) Map them with synonyms / common names, then re-run the same fusion rule and compare.
#
# Usage (inside the kit folder):
#   python check_names.py

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(".")
COMP = ROOT / "components"
FILES = ["val_clip.jsonl", "val_specialist.jsonl", "val_base_vlm.jsonl", "val_teammate_vlm.jsonl"]


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def read(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


# ---------- taxonomy -> lookup table ----------
tax = pd.read_csv(ROOT / "taxonomy.csv")
print("taxonomy columns:", list(tax.columns))
print(tax.head(3).to_string(), "\n")

sci_col = next(c for c in tax.columns if "scien" in c.lower())
other_cols = [c for c in tax.columns if c != sci_col]

canon = set(tax[sci_col].astype(str).str.strip())
lookup = {norm(s): s for s in canon}
for _, r in tax.iterrows():
    target = str(r[sci_col]).strip()
    for c in other_cols:
        if pd.isna(r[c]):
            continue
        for alias in re.split(r"[;|,/]", str(r[c])):
            if alias.strip():
                lookup.setdefault(norm(alias), target)


def to_canon(s):
    if s == "":
        return ""
    return lookup.get(norm(s), s)  # unknown names stay as they are


# ---------- 1. non-canonical names per component ----------
preds = {f: read(COMP / f) for f in FILES}
for f, p in preds.items():
    vals = pd.Series(list(p.values()))
    answered = vals[vals != ""]
    bad = answered[~answered.isin(canon)]
    print(f"===== {f}: {len(p)} images | answered {len(answered)} | NON-canonical {len(bad)} "
          f"({len(bad) / max(len(answered), 1):.1%})")
    if len(bad):
        vc = bad.value_counts()
        for name, n in vc.head(15).items():
            mapped = to_canon(name)
            tag = f"-> {mapped}" if mapped != name else "-> (no mapping found)"
            print(f"   {n:4d}  {name!r:45s} {tag}")
    print()


# ---------- 2. same fusion rule, before vs after name mapping ----------
def fuse(clip, spec, vlm):
    out = {}
    for i in vlm:
        votes = [s for s in (clip.get(i, ""), spec.get(i, ""), vlm[i]) if s]
        agreed = [s for s in set(votes) if votes.count(s) >= 2]
        out[i] = agreed[0] if agreed else vlm[i] or spec.get(i, "") or clip.get(i, "")
    return out


meta = pd.read_csv(ROOT / "data" / "metadata.csv", dtype={"image_id": str})
labels = dict(zip(meta.image_id, meta.species))


def evaluate(pred):
    ids = [i for i in pred if i in labels]
    ans = [i for i in ids if pred[i] != ""]
    acc = sum(pred[i] == labels[i] for i in ids) / len(ids)
    wrong = sum(pred[i] != labels[i] for i in ans) / max(len(ans), 1)
    return f"n={len(ids)} acc={acc:.4f} coverage={len(ans) / len(ids):.4f} wrong_when_answering={wrong:.4f}"


mapped = {f: {i: to_canon(s) for i, s in p.items()} for f, p in preds.items()}
print("===== each component ALONE: raw names vs mapped names =====")
for f in FILES:
    print(f"{f:26s} raw:    {evaluate(preds[f])}")
    print(f"{'':26s} mapped: {evaluate(mapped[f])}")

print("\n===== FUSED: raw names vs mapped names =====")
for vlm in ["val_base_vlm.jsonl", "val_teammate_vlm.jsonl"]:
    raw = fuse(preds["val_clip.jsonl"], preds["val_specialist.jsonl"], preds[vlm])
    fixed = fuse(mapped["val_clip.jsonl"], mapped["val_specialist.jsonl"], mapped[vlm])
    print(f"{vlm:26s} raw:    {evaluate(raw)}")
    print(f"{'':26s} mapped: {evaluate(fixed)}")
    out = Path(f"fused_{vlm.replace('val_', '').replace('.jsonl', '')}_mapped.jsonl")
    out.write_text("".join(json.dumps({"image_id": i, "species": s}) + "\n" for i, s in fixed.items()),
                   encoding="utf-8")
    print(f"{'':26s} saved: {out}")

# mapped component files too (so later scripts use canonical names)
for f in FILES:
    out = Path(f.replace(".jsonl", "_mapped.jsonl"))
    out.write_text("".join(json.dumps({"image_id": i, "species": s}) + "\n" for i, s in mapped[f].items()),
                   encoding="utf-8")
print("saved mapped component files: *_mapped.jsonl")
