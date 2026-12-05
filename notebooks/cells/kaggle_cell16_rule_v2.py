# 16. Task 4, step 2 (dev only): where do the app-weighted errors come from, and does a 4th key help?
#     Run after cell 15 (uses its C, S, Cs, Ss, VLM, w, y, groups, metr, objective, T, U).
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
import itertools
ess = w.sum() ** 2 / (w ** 2).sum()
log(f"app weighting: effective sample size {ess:.0f} of {len(w)} dev images (Kish); "
    f"largest weight {w.max():.1f}")

def branch_of(v, tp, t, u):
    b = []
    for k in range(len(v)):
        votes = [x for x in (C[k], S[k], v[k]) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        if agreed:
            a = agreed[0]
            if v[k] and v[k] != a and tp[k] >= u: b.append("veto -> not sure")
            elif v[k] == a: b.append("majority with VLM")
            else: b.append("CLIP+specialist only")
        else:
            b.append("VLM alone" if (v[k] and tp[k] >= t) else "no agreement -> not sure")
    return np.array(b)

# ---------- 1. where the errors are (ours, rule from cell 15) ----------
v, tp = VLM["ours"]; g0 = results["ours"]["chosen"]
pred0 = rule(v, tp, g0["t"], g0["u"], g0["s"]); br = branch_of(v, tp, g0["t"], g0["u"])
ans = pred0 != ""; wrong = ans & (pred0 != y)
diag = pd.DataFrame({"branch": br, "w": w, "wrong": wrong * w, "answered": ans * w})
tab = diag.groupby("branch").agg(images=("w", "size"), share=("w", "sum"), wrong=("wrong", "sum"), answered=("answered", "sum"))
tab["share"] /= w.sum(); tab["wrong share of all"] = tab.wrong / w.sum()
tab["wrong when answering"] = tab.wrong / tab.answered.replace(0, np.nan)
log("\n1. errors by branch (ours, cell-15 rule, app-weighted)\n" + tab[["images", "share", "wrong share of all", "wrong when answering"]].round(3).to_string())
sp = pd.DataFrame({"truth": y, "w": w, "wrong": wrong * w})
top = sp.groupby("truth").agg(images=("w", "size"), weight=("w", "sum"), wrong=("wrong", "sum"))
top["wrong share of all"] = top.wrong / w.sum()
log("   species with most weighted errors:\n" + top.sort_values("wrong", ascending=False).head(6).round(3).to_string())

# ---------- 2. 4th key m: when only CLIP + specialist agree (VLM does not), require min(score) >= m ----------
both = (C == S) & (C != "")
mins = np.minimum(Cs, Ss)
M = [0.0] + sorted(set(np.round(np.quantile(mins[both], [0.1, 0.2, 0.3, 0.4, 0.5]), 3)))
log(f"\nscore of CLIP+specialist agreement, quantiles 10..50%: {M[1:]}")

def rule2(v, tp, t, u, m):
    out = np.empty(len(v), dtype=object)
    for k in range(len(v)):
        votes = [x for x in (C[k], S[k], v[k]) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        if agreed:
            a = agreed[0]
            if v[k] and v[k] != a and tp[k] >= u: out[k] = ""
            elif v[k] != a and min(Cs[k], Ss[k]) < m: out[k] = ""
            else: out[k] = a
        else:
            out[k] = v[k] if (v[k] and tp[k] >= t) else ""
    return out

GRID2 = list(itertools.product(T, U, M))
rng = np.random.default_rng(0); uo = np.unique(groups); rng.shuffle(uo)
folds = np.array([{g: k % 5 for k, g in enumerate(uo)}[g] for g in groups])
cv2 = {}
for vname, (v, tp) in VLM.items():
    preds = {g: rule2(v, tp, *g) for g in GRID2}
    score = {g: objective(metr(preds[g], wt=w)) for g in GRID2}
    g_best = max(GRID2, key=lambda g: (round(score[g], 4), -g[2]))      # ties -> smaller m (simpler)
    cv_pred, chosen = np.empty(len(dev), dtype=object), []
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        g_f = max(GRID2, key=lambda g: (round(objective(metr(preds[g], tr, w)), 4), -g[2]))
        chosen.append(g_f); cv_pred[te] = preds[g_f][te]
    cv2[vname] = cv_pred
    res = {"cell-15 rule (CV)": results[vname]["metrics"]["best, 5-fold CV (honest)"],
           "4-key rule, in-sample": {**metr(preds[g_best], wt=w)},
           "4-key rule, 5-fold CV": {**metr(cv_pred, wt=w)},
           "4-key rule, unweighted": {**metr(preds[g_best])}}
    for k in res: res[k]["objective"] = objective(res[k])
    results[vname]["rule2"] = {"chosen": dict(t=g_best[0], u=g_best[1], m=g_best[2]), "cv_fold_choices": chosen, "metrics": res}
    log(f"\n===== VLM = {vname} | 4-key rule chosen on all dev: t={g_best[0]}, u={g_best[1]}, m={g_best[2]} | folds: {chosen}\n"
        + pd.DataFrame(res).T.round(3).to_string())

# ---------- 3. does our VLM beat the teammate's inside the system? (CV predictions, paired observer bootstrap) ----------
idxs = {g: np.where(groups == g)[0] for g in uo}; rngb = np.random.default_rng(1)
boots = [np.concatenate([idxs[g] for g in rngb.choice(uo, len(uo))]) for _ in range(1000)]
for key in ["accuracy", "wrong_when_answering", "objective"]:
    f = (lambda idx: objective(metr(cv2["ours"], idx, w)) - objective(metr(cv2["teammate"], idx, w))) if key == "objective" else \
        (lambda idx, key=key: metr(cv2["ours"], idx, w)[key] - metr(cv2["teammate"], idx, w)[key])
    vals = [f(b) for b in boots]
    log(f"  ours - teammate (4-key rule, CV, app-weighted), {key}: {f(np.arange(len(dev))):+.3f} "
        f"[{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]")

(OUT / "rule_search_dev.json").write_text(json.dumps(results, indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))
log("updated rule_search_dev.json")
LOG.close()
