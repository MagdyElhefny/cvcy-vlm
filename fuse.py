"""Fusion rule we ship (Task 4).

    python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
    python fuse.py --components components --vlm preds/adapter_test.jsonl --out final_test.jsonl \
                   --ids splits/test.txt --labels data/metadata.csv        # also prints metrics

DIR holds <prefix>_clip.jsonl and <prefix>_specialist.jsonl (e.g. hidden_clip.jsonl).
Writes one line {"image_id", "species"} per image seen in any input; "" means "not sure".

Rule (chosen on dev only, app-weighted, objective = correct - wrong; see README):
  1. all names are mapped to the scientific name in taxonomy.csv (synonyms, common names, "Name (Latin)")
  2. if 2+ components agree -> that species,
       unless the VLM names a different species with token_prob >= U  -> not sure
  3. else the VLM's species if its token_prob >= T                      -> else not sure
  4. a gull (genus Larus) is only given if the VLM names that same gull with token_prob >= G
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = {"T": 0.6, "U": 0.95, "G": 0.0}


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def load_taxonomy(path):
    lookup = {}
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        lookup[norm(r["scientific_name"])] = r["scientific_name"]
    for r in rows:
        names = [r.get("common_name", "")] + re.split(r"[;|,/]", r.get("synonyms", "") or "")
        for n in names:
            if n and n.strip():
                lookup.setdefault(norm(n), r["scientific_name"])
    return lookup


def canonical(name, lookup):
    if not name:
        return ""
    if norm(name) in lookup:
        return lookup[norm(name)]
    return lookup.get(norm(str(name).split(" (")[0]), "")


def read_jsonl(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[str(d["image_id"])] = d
    return out


def vlm_answer(d, lookup):
    """(species, token_prob) from a VLM line; accepts our predict.py output or the kit's format."""
    if not d:
        return "", 0.0
    sp = d.get("species_top") or d.get("species") or (d.get("answer") or {}).get("species") or ""
    tp = d.get("token_prob", d.get("confidence", 0.0))
    try:
        tp = float(tp)
    except (TypeError, ValueError):
        tp = 0.0
    return canonical(sp, lookup), tp


def fuse_one(c, s, v, tp, T, U, G):
    votes = [x for x in (c, s, v) if x]
    agreed = [x for x, n in Counter(votes).items() if n >= 2]
    if agreed:
        a = agreed[0]
        out = "" if (v and v != a and tp >= U) else a
    else:
        out = v if (v and tp >= T) else ""
    if G >= 0 and out.startswith("Larus") and not (v == out and tp >= G):
        out = ""
    return out


def find_one(directory, suffix):
    hits = sorted(glob.glob(os.path.join(directory, f"*{suffix}")))
    if not hits:
        raise SystemExit(f"no *{suffix} in {directory}")
    if len(hits) > 1:
        print(f"warning: several *{suffix} files, using {hits[0]}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", required=True, help="folder with *_clip.jsonl and *_specialist.jsonl")
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--taxonomy", default=os.path.join(HERE, "taxonomy.csv"))
    ap.add_argument("--T", type=float, default=DEFAULTS["T"], help="VLM decides alone only if token_prob >= T")
    ap.add_argument("--U", type=float, default=DEFAULTS["U"], help="VLM vetoes a majority if token_prob >= U")
    ap.add_argument("--G", type=float, default=DEFAULTS["G"], help="gull key; -1 = off")
    ap.add_argument("--ids", help="optional: only these image ids (one per line)")
    ap.add_argument("--labels", help="optional: metadata.csv with image_id,species -> print metrics")
    a = ap.parse_args()

    lookup = load_taxonomy(a.taxonomy)
    clip = read_jsonl(find_one(a.components, "_clip.jsonl"))
    spec = read_jsonl(find_one(a.components, "_specialist.jsonl"))
    vlm = read_jsonl(a.vlm) if os.path.exists(a.vlm) else {}
    if not vlm:
        print(f"warning: no VLM predictions read from {a.vlm}; the VLM counts as silent")

    ids = sorted(set(clip) | set(spec) | set(vlm))
    if a.ids:
        keep = set(open(a.ids).read().split())
        ids = [i for i in ids if i in keep]

    missing_vlm = 0
    with open(a.out, "w", encoding="utf-8") as f:
        preds = {}
        for i in ids:
            c = canonical((clip.get(i) or {}).get("species", ""), lookup)
            s = canonical((spec.get(i) or {}).get("species", ""), lookup)
            missing_vlm += i not in vlm
            v, tp = vlm_answer(vlm.get(i), lookup)
            preds[i] = fuse_one(c, s, v, tp, a.T, a.U, a.G)
            f.write(json.dumps({"image_id": i, "species": preds[i]}) + "\n")
    n_ans = sum(1 for p in preds.values() if p)
    print(f"wrote {len(preds)} lines to {a.out} | answered {n_ans} ({n_ans / max(len(preds), 1):.1%}) | "
          f"VLM missing for {missing_vlm} | rule T={a.T} U={a.U} G={a.G}")

    if a.labels:
        with open(a.labels, encoding="utf-8") as f:
            truth = {r["image_id"]: r["species"] for r in csv.DictReader(f)}
        lab = [i for i in preds if i in truth]
        ok = sum(preds[i] == truth[i] for i in lab if preds[i])
        ans = sum(1 for i in lab if preds[i])
        print(f"labelled {len(lab)} | accuracy {ok / len(lab):.3f} | coverage {ans / len(lab):.3f} | "
              f"wrong when answering {1 - ok / max(ans, 1):.3f}  (unweighted; see evaluate.py for CIs and app weighting)")


if __name__ == "__main__":
    main()
