# 13. ours vs teammate vs base, on the SAME dev images (dev only, test not touched)
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")   # the log file was closed at the end of the notebook

import glob, json, re
import numpy as np, pandas as pd
from pathlib import Path

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    print(f"{name}: {hits[0] if hits else 'NOT FOUND'}")
    return Path(hits[0]) if hits else None

f_meta = find("metadata.csv"); f_tax = find("taxonomy.csv")
f_team = find("val_teammate_vlm.jsonl"); f_base = find("val_base_vlm.jsonl")
f_dups = find("duplicates_union.csv")
f_ours = OUT / "preds" / "adapter_dev.jsonl"

# --- name mapping: any name / synonym / "Name (Latin)" -> scientific name (the label format in metadata.csv) ---
tax = pd.read_csv(f_tax)
lookup = {}
for _, r in tax.iterrows():
    names = [r.common_name, r.scientific_name] + re.split(r"[;|,]", str(r.get("synonyms", "") or ""))
    for n in names:
        n = str(n).strip().lower()
        if n and n != "nan":
            lookup[n] = r.scientific_name
def canon(s):
    s = str(s or "").split(" (")[0].strip().lower()
    return lookup.get(s, "")

def read_jsonl(p):
    df = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
    df["image_id"] = df.image_id.astype(str)
    return df.set_index("image_id")

def auroc(score, correct):
    pos, neg = score[correct], score[~correct]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg))

def sel_acc(score, correct, cov):
    k = max(1, int(round(cov * len(score))))
    return correct[np.argsort(-score, kind="stable")[:k]].mean()

def boot_diff(a, b, groups, n=2000):
    rng = np.random.default_rng(0); uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    d = [a[p].mean() - b[p].mean()
         for p in (np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))]) for _ in range(n))]
    return np.percentile(d, [2.5, 97.5])

M = pd.read_csv(f_meta, dtype={"image_id": str}).set_index("image_id")
train_obs = set(M[M.split == "train"].observer_id)
near = set(pd.read_csv(f_dups, dtype={"val_image": str}).val_image) if f_dups else set()
dev = [str(i) for i in dev_ids]

subsets = {"all dev": dev,
           "clean (new observer, no near-dup)": [i for i in dev if M.observer_id[i] not in train_obs and i not in near]}
cmp_report = {}
for sname, ids in subsets.items():
    y = M.species.reindex(ids).to_numpy()
    groups = M.observer_id.reindex(ids).astype(str).to_numpy()
    models = {}
    o = read_jsonl(f_ours).reindex(ids)
    models["ours"] = (o.species_top.fillna("").map(lambda s: canon(s) if s else "").to_numpy(),
                      o.token_prob.astype(float).to_numpy(), None)
    for name, f in [("teammate", f_team), ("base", f_base)]:
        if f is None: continue
        d = read_jsonl(f).reindex(ids)
        models[name] = (d.species.map(canon).to_numpy(),
                        pd.to_numeric(d.get("token_prob"), errors="coerce").fillna(0).to_numpy(),
                        pd.to_numeric(d.get("confidence"), errors="coerce").fillna(0).to_numpy())
    rows, corr = [], {}
    for name, (pred, tp, stated) in models.items():
        c = (pred == y) & (pred != ""); corr[name] = c.astype(float)
        r = {"model": name, "n": len(ids), "top1 acc": c.mean(),
             "answers": (pred != "").mean(),
             "AUROC token_prob": auroc(tp, c),
             "AUROC stated conf": auroc(stated, c) if stated is not None else np.nan}
        for cov in (0.5, 0.75, 0.9):
            r[f"acc top{int(cov*100)}%"] = sel_acc(tp, c, cov)
        rows.append(r)
    tab = pd.DataFrame(rows).round(3)
    log(f"\n=== {sname}: {len(ids)} images, {len(set(groups))} observers ===\n" + tab.to_string(index=False))
    diffs = {}
    for other in [m for m in models if m != "ours"]:
        lo, hi = boot_diff(corr["ours"], corr[other], groups)
        diffs[other] = [round(corr["ours"].mean() - corr[other].mean(), 3), round(lo, 3), round(hi, 3)]
        log(f"  ours - {other}: {diffs[other][0]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  (observer bootstrap)")
    cmp_report[sname] = {"table": rows, "ours_minus": diffs}
(OUT / "compare_dev.json").write_text(json.dumps(cmp_report, indent=2, default=float))
LOG.close()
