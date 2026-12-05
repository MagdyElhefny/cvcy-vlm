# task2_finish.py
# Finishes Task 2 in one run:
#   1. data_issues.csv  — every affected image id, the issue, and the evidence
#   2. app-usage weighting — old vs new system when val is reweighted to the species mix in app_uploads.csv
#   3. dates — formats in the date column, and month coverage of train vs val
#
# Needs (inside the kit folder): data/metadata.csv, taxonomy.csv, app_uploads.csv,
#   val_*_mapped.jsonl (make_mapped.py), components/val_specialist.jsonl,
#   dup_check_output/duplicates_union.csv (compare_dup_methods.py),
#   dup_check_output/split_issues.csv (split.py --mode drop_train).
#
# Usage:
#   python task2_finish_v2.py

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0
pd.set_option("display.width", 220)


def read(path):
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            out[str(d["image_id"])] = d.get("species") or ""
    return out


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str, "observer_id": str, "observation_id": str})
tr, va = meta[meta.split == "train"], meta[meta.split == "val"].copy()
tax = pd.read_csv("taxonomy.csv")
lookup = {norm(s): s for s in tax.scientific_name}
for _, r in tax.iterrows():
    for c in ("common_name", "synonyms"):
        if pd.notna(r[c]):
            for alias in re.split(r"[;|,/]", str(r[c])):
                if alias.strip():
                    lookup.setdefault(norm(alias), r.scientific_name)

# =====================================================================
# 1. data_issues.csv
# =====================================================================
rows = []

# (a) specialist outdated names
raw_spec = read("components/val_specialist.jsonl")
for i, s in raw_spec.items():
    if s and s not in set(tax.scientific_name):
        rows.append((i, "specialist_outdated_species_name",
                     f"specialist output '{s}' = '{lookup.get(norm(s), '?')}' in taxonomy.csv; counted wrong by fuse.py"))

# (b) val images duplicated in train (labelled by eye)
u = Path("dup_check_output/duplicates_union.csv")
if u.exists():
    d = pd.read_csv(u, dtype={"val_image": str, "train_image": str})
    for vi, g in d.groupby("val_image"):
        ev = "; ".join(f"{r.label} with {r.train_image} ({r.method} {r.score})" for r in g.itertuples())
        rows.append((vi, "val_image_duplicated_in_train", ev))
else:
    print("WARNING: dup_check_output/duplicates_union.csv not found — run compare_dup_methods.py")

# (c) val images whose observer also has train images
train_obs = set(tr.observer_id)
for r in va[va.observer_id.isin(train_obs)].itertuples():
    rows.append((r.image_id, "val_observer_also_in_train",
                 f"observer {r.observer_id} has {int((tr.observer_id == r.observer_id).sum())} train images"))

# (d) train images removed by split.py
s = Path("dup_check_output/split_issues.csv")
if s.exists():
    si = pd.read_csv(s, dtype={"image_id": str})
    for r in si.itertuples():
        rows.append((r.image_id, f"removed_by_split_{r.issue}", r.evidence))
else:
    print("WARNING: dup_check_output/split_issues.csv not found — run split.py --mode drop_train")

# (e) observations with more than one species label
n_sp = meta.groupby("observation_id").species.nunique()
for r in meta[meta.observation_id.isin(n_sp[n_sp > 1].index)].itertuples():
    rows.append((r.image_id, "observation_with_conflicting_labels",
                 f"observation {r.observation_id} has {n_sp[r.observation_id]} species labels"))

# (f) dates that cannot be parsed
dp = pd.to_datetime(meta.date, format="mixed", errors="coerce")
for r in meta[dp.isna()].itertuples():
    rows.append((r.image_id, "unparseable_date", f"date value '{r.date}'"))

# (g) manual cleaning decisions (clean_train.py): no-bird photos, too-small birds, multi-species photos
c = Path("dup_check_output/clean_train_log.csv")
if c.exists():
    cl = pd.read_csv(c, dtype={"image_id": str})
    for r in cl[cl.issue != "bird"].itertuples():
        action = "removed from training" if r.remove_from_train else f"kept in {r.where}"
        rows.append((r.image_id, r.issue, f"{r.evidence}; {action}"))
else:
    print("note: dup_check_output/clean_train_log.csv not found — run clean_train.py --apply")

issues = pd.DataFrame(rows, columns=["image_id", "issue", "evidence"])
issues.to_csv("data_issues.csv", index=False)
print("===== 1. data_issues.csv =====")
print(issues.issue.value_counts().to_string())
print(f"total rows: {len(issues)} | unique image ids: {issues.image_id.nunique()} -> data_issues.csv")

# =====================================================================
# 2. app-usage weighting
# =====================================================================
print("\n===== 2. weighting val by app usage (app_uploads.csv) =====")
app = pd.read_csv("app_uploads.csv")
print("app_uploads.csv columns:", list(app.columns))
sp_col = next(c for c in app.columns if not pd.api.types.is_numeric_dtype(app[c]))
num_col = next(c for c in app.columns if pd.api.types.is_numeric_dtype(app[c]))
app["species"] = app[sp_col].map(lambda x: lookup.get(norm(x), x))
unmatched = set(app.species) - set(tax.scientific_name)
if unmatched:
    print("WARNING: app species not in taxonomy:", unmatched)
app_share = app.groupby("species")[num_col].sum()
app_share = app_share / app_share.sum()
val_share = va.species.value_counts(normalize=True)
mix = pd.DataFrame({"app_share": app_share, "val_share": val_share}).fillna(0)
mix["weight"] = mix.app_share / mix.val_share.replace(0, np.nan)
print("\nspecies mix, app vs val (sorted by app share):")
print(mix.sort_values("app_share", ascending=False).round(4).to_string())

clip, spec = read("val_clip_mapped.jsonl"), read("val_specialist_mapped.jsonl")
vlm_old, vlm_new = read("val_base_vlm_mapped.jsonl"), read("val_teammate_vlm_mapped.jsonl")


def fuse(vlm, ids):
    out = []
    for i in ids:
        votes = [x for x in (clip.get(i, ""), spec.get(i, ""), vlm.get(i, "")) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        out.append(agreed[0] if agreed else vlm.get(i, "") or spec.get(i, "") or clip.get(i, ""))
    return np.array(out)


def wmetrics(p, y, w):
    a = p != ""
    c = a & (p == y)
    acc = (w * c).sum() / w.sum()
    wrong = (w * (a & ~c)).sum() / max((w * a).sum(), 1e-12)
    return acc, a.astype(float) @ w / w.sum(), wrong


dup_val = set(pd.read_csv(u, dtype={"val_image": str}).val_image) if u.exists() else set()
subsets = {
    "all val": va,
    "clean (new observers, no duplicates)": va[~va.observer_id.isin(train_obs) & ~va.image_id.isin(dup_val)],
}
out = []
rng = np.random.default_rng(SEED)
for name, sub in subsets.items():
    ids = list(sub.image_id)
    y = sub.species.to_numpy()
    g = sub.observer_id.to_numpy()
    p_old, p_new = fuse(vlm_old, ids), fuse(vlm_new, ids)
    for wname, w in [("unweighted", np.ones(len(ids))), ("app-weighted", sub.species.map(mix.weight).fillna(0).to_numpy())]:
        a_o, c_o, e_o = wmetrics(p_old, y, w)
        a_n, c_n, e_n = wmetrics(p_new, y, w)
        uniq = np.unique(g)
        by = {k: np.where(g == k)[0] for k in uniq}
        diffs = []
        for _ in range(N_BOOT):
            idx = np.concatenate([by[k] for k in rng.choice(uniq, len(uniq))])
            if w[idx].sum() > 0:
                diffs.append(wmetrics(p_new[idx], y[idx], w[idx])[0] - wmetrics(p_old[idx], y[idx], w[idx])[0])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out.append({"set": name, "n": len(ids), "weights": wname,
                    "old acc": a_o, "new acc": a_n, "gain": a_n - a_o, "gain CI low": lo, "gain CI high": hi,
                    "old wrong when answering": e_o, "new wrong when answering": e_n})
print("\nold vs new system (names mapped; CI = observer bootstrap):")
print(pd.DataFrame(out).round(4).to_string(index=False))

# =====================================================================
# 3. dates
# =====================================================================
print("\n===== 3. dates =====")
pattern = meta.date.astype(str).str.replace(r"\d", "9", regex=True)
print("date formats (9 = digit):")
print(pattern.value_counts().to_string())
parts = meta.date.astype(str).str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$")
amb = parts.notna().all(axis=1) & (parts[0].astype(float) <= 12) & (parts[1].astype(float) <= 12) & (parts[0] != parts[1])
print(f"dates where day and month could be swapped (both <= 12): {int(amb.sum())}")
meta["month"] = dp.dt.month
print("\nimages per month (as parsed):")
print(pd.crosstab(meta.month, meta.split).to_string())
print(f"unparseable dates: {int(dp.isna().sum())}")
