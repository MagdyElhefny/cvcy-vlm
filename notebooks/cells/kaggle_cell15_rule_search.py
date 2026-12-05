# 15. Task 4: choose the fusion rule and thresholds on DEV only (test is not touched)
#     - candidate rules use the VLM's token_prob (the kit rule ignores it)
#     - scored the way the app is used: images re-weighted to the app's species mix (app_uploads.csv)
#     - objective: correct - wrong (a wrong suggestion costs as much as a right one earns; "not sure" = 0)
#     - optimism: 5-fold cross-validation over observers (choose on 4 folds, score the 5th)
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
import glob, json, itertools
import numpy as np, pandas as pd
from pathlib import Path

def need(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    print(f"{name}: {hits[0] if hits else 'NOT FOUND'}")
    return Path(hits[0]) if hits else None

def jl(p):
    df = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
    df["image_id"] = df.image_id.astype(str)
    return df.set_index("image_id")

f_clip, f_spec, f_team, f_app = need("val_clip.jsonl"), need("val_specialist.jsonl"), need("val_teammate_vlm.jsonl"), need("app_uploads.csv")
cname = lambda s: canonical(s) if isinstance(s, str) and s else ""

dev = [str(i) for i in dev_ids]
y = meta.species.reindex(dev).to_numpy()
groups = meta.observer_id.reindex(dev).astype(str).to_numpy()

clip_df, spec_df = jl(f_clip).reindex(dev), jl(f_spec).reindex(dev)
print("CLIP fields:", list(clip_df.columns), "| specialist fields:", list(spec_df.columns))
def score_col(df):                       # a numeric confidence field, if the component has one
    for c in ["confidence", "score", "prob", "probability", "p"]:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9:
            return pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy()
    return None
C = clip_df.species.map(cname).to_numpy();  Cs = score_col(clip_df)
S = spec_df.species.map(cname).to_numpy();  Ss = score_col(spec_df)
team_df, ours_df = jl(f_team).reindex(dev), jl(OUT / "preds" / "adapter_dev.jsonl").reindex(dev)
VLM = {"ours":     (ours_df.species.fillna("").map(cname).to_numpy(), ours_df.token_prob.astype(float).to_numpy()),
       "teammate": (team_df.species.map(cname).to_numpy(), pd.to_numeric(team_df.token_prob, errors="coerce").fillna(0).to_numpy())}
log(f"dev images {len(dev)}, observers {len(set(groups))}; CLIP score: {Cs is not None}; specialist score: {Ss is not None}")

# ---------- app weights: each image counts as its species' share of app uploads ----------
w = np.ones(len(dev))
if f_app:
    app = pd.read_csv(f_app)
    app["sci"] = app.common_name.map(cname)
    share_app = app.groupby("sci").uploads.sum(); share_app = share_app / share_app.sum()
    share_dev = pd.Series(y).value_counts(normalize=True)
    w = pd.Series(y).map(lambda s: share_app.get(s, 0) / share_dev[s]).to_numpy()
    w = w / w.mean()
    log("unmapped app species:", list(app.common_name[app.sci == ""]))

# ---------- the rule family ----------
def rule(v, tp, t, u, s):
    """1. 2+ components agree -> that species,
          unless the VLM confidently (tp >= u) names something else -> not sure
       2. else the VLM, if tp >= t
       3. else the specialist, if its score >= s (only when the specialist has a score)
       4. else not sure"""
    out = np.empty(len(v), dtype=object)
    for k in range(len(v)):
        votes = [x for x in (C[k], S[k], v[k]) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        if agreed:
            a = agreed[0]
            out[k] = "" if (v[k] and v[k] != a and tp[k] >= u) else a
        elif v[k] and tp[k] >= t:
            out[k] = v[k]
        elif Ss is not None and S[k] and Ss[k] >= s:
            out[k] = S[k]
        else:
            out[k] = ""
    return out

def kit(v):
    """The kit's rule (fusion/fuse.py): majority, else VLM, else specialist, else CLIP, else not sure."""
    out = np.empty(len(v), dtype=object)
    for k in range(len(v)):
        votes = [x for x in (C[k], S[k], v[k]) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        out[k] = agreed[0] if agreed else (v[k] or S[k] or C[k] or "")
    return out

def metr(pred, idx=None, wt=None):
    idx = np.arange(len(pred)) if idx is None else idx
    wt = np.ones(len(pred)) if wt is None else wt
    p, t, ww = pred[idx], y[idx], wt[idx]
    ans = p != ""; ok = ans & (p == t)
    W = ww.sum()
    return {"accuracy": (ww * ok).sum() / W, "coverage": (ww * ans).sum() / W,
            "wrong": (ww * (ans & ~ok)).sum() / W,
            "wrong_when_answering": (ww * (ans & ~ok)).sum() / max((ww * ans).sum(), 1e-9)}
objective = lambda m: m["accuracy"] - m["wrong"]          # correct - wrong

T = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]   # 1.01 = VLM never decides alone
U = [0.5, 0.7, 0.9, 0.95, 0.99, 9.0]                         # 9.0 = never veto a majority
SS = [0.0, 0.5, 0.7, 0.9, 9.0] if Ss is not None else [9.0]  # 9.0 = never fall back to the specialist
GRID = list(itertools.product(T, U, SS))

results = {}
for vname, (v, tp) in VLM.items():
    preds = {g: rule(v, tp, *g) for g in GRID}
    rows = [{"t": g[0], "u": g[1], "s": g[2], **metr(preds[g], wt=w)} for g in GRID]
    tab = pd.DataFrame(rows); tab["objective"] = tab.accuracy - tab.wrong
    best = tab.sort_values("objective", ascending=False).iloc[0]
    g_best = (best.t, best.u, best.s)

    # honest estimate: 5-fold CV over observers (choose on 4 folds, score the 5th)
    rng = np.random.default_rng(0); uo = np.unique(groups); rng.shuffle(uo)
    fold_of = {g: k % 5 for k, g in enumerate(uo)}; folds = np.array([fold_of[g] for g in groups])
    cv_pred, chosen = np.empty(len(dev), dtype=object), []
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        g_f = max(GRID, key=lambda g: objective(metr(preds[g], tr, w)))
        chosen.append(g_f); cv_pred[te] = preds[g_f][te]

    kit_pred = kit(v)
    res = {"kit rule": metr(kit_pred, wt=w), "best on all dev (in-sample)": metr(preds[g_best], wt=w),
           "best, 5-fold CV (honest)": metr(cv_pred, wt=w),
           "best, unweighted dev": metr(preds[g_best])}
    for k in res: res[k]["objective"] = objective(res[k])
    log(f"\n===== VLM = {vname} | chosen on all dev: t={g_best[0]}, u={g_best[1]}, s={g_best[2]} | "
        f"per-fold choices: {chosen}\n" + pd.DataFrame(res).T.round(3).to_string())

    # paired observer bootstrap: chosen rule vs kit rule (app-weighted), on the CV predictions
    def diff(idx, key):
        a, b = metr(cv_pred, idx, w), metr(kit_pred, idx, w)
        return (a[key] - b[key]) if key != "objective" else objective(a) - objective(b)
    rngb = np.random.default_rng(1); idxs = {g: np.where(groups == g)[0] for g in uo}
    boots = [np.concatenate([idxs[g] for g in rngb.choice(uo, len(uo))]) for _ in range(1000)]
    for key in ["accuracy", "wrong_when_answering", "objective"]:
        vals = [diff(b, key) for b in boots]
        log(f"  CV rule - kit rule, {key}: {diff(np.arange(len(dev)), key):+.3f} "
            f"[{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]")
    log("  top 8 settings (app-weighted, all dev):\n" +
        tab.sort_values("objective", ascending=False).head(8).round(3).to_string(index=False))
    results[vname] = {"chosen": dict(t=g_best[0], u=g_best[1], s=g_best[2]), "cv_fold_choices": chosen,
                      "metrics": res, "grid": rows}

# accuracy/coverage curve for the VLM-decides threshold only (u, s off), ours
v, tp = VLM["ours"]
curve = pd.DataFrame([{"t": t, **metr(rule(v, tp, t, 9.0, 9.0), wt=w)} for t in T])
log("\nours, only the VLM threshold t (no veto, no fallback), app-weighted:\n" + curve.round(3).to_string(index=False))

(OUT / "rule_search_dev.json").write_text(json.dumps(results, indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))
log("saved rule_search_dev.json")
LOG.close()
