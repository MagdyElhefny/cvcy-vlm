# 17. Task 4, step 3 (dev only): gulls cause most app-weighted errors. One extra key, g:
#     a gull (genus Larus) is answered only if the VLM names that same gull with token_prob >= g.
#     Run after cells 15-16.
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
import itertools
v, tp = VLM["ours"]; g0 = results["ours"]["chosen"]
pred0 = rule(v, tp, g0["t"], g0["u"], g0["s"])
gull_true = pd.Series(y).str.startswith("Larus")
cm = pd.crosstab(pd.Series(y[gull_true.values], name="truth"),
                 pd.Series(np.where(pred0[gull_true.values] == "", "(not sure)", pred0[gull_true.values]), name="system"))
log("\ngull photos on dev: truth vs system answer (cell-15 rule, ours, unweighted counts)\n" + cm.to_string())
log("VLM top-1 accuracy on gull photos: " + f"{(v[gull_true.values] == y[gull_true.values]).mean():.3f} (n={gull_true.sum()})")

def rule3(v, tp, t, u, g):
    out = rule(v, tp, t, u, 9.0)
    if g < 0: return out                      # g = -1: gull key off (same as the cell-15 rule)
    for k in range(len(out)):
        if out[k].startswith("Larus") and not (v[k] == out[k] and tp[k] >= g):
            out[k] = ""
    return out

G = [-1, 0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
GRID3 = list(itertools.product(T, U, G))
for vname, (v, tp) in VLM.items():
    preds = {gg: rule3(v, tp, *gg) for gg in GRID3}
    key = lambda gg, idx=None: (round(objective(metr(preds[gg], idx, w)), 4), -gg[2])   # ties -> smaller g (off first)
    g_best = max(GRID3, key=key)
    cv_pred, chosen = np.empty(len(dev), dtype=object), []
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        g_f = max(GRID3, key=lambda gg: key(gg, tr)); chosen.append(g_f); cv_pred[te] = preds[g_f][te]
    res = {"cell-15 rule (CV)": results[vname]["metrics"]["best, 5-fold CV (honest)"],
           "gull rule, in-sample": metr(preds[g_best], wt=w),
           "gull rule, 5-fold CV": metr(cv_pred, wt=w),
           "gull rule, unweighted": metr(preds[g_best])}
    for k in res: res[k]["objective"] = objective(res[k])
    results[vname]["rule3"] = {"chosen": dict(t=g_best[0], u=g_best[1], g=g_best[2]), "cv_fold_choices": chosen, "metrics": res}
    log(f"\n===== VLM = {vname} | gull rule chosen on all dev: t={g_best[0]}, u={g_best[1]}, g={g_best[2]} | folds: {chosen}\n"
        + pd.DataFrame(res).T.round(3).to_string())
    if vname == "ours":
        cv3_ours = cv_pred

# gull rule vs cell-15 rule, both as CV predictions, paired observer bootstrap (ours)
v, tp = VLM["ours"]
cv15 = np.empty(len(dev), dtype=object)
for f in range(5):
    tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
    gg = max(GRID, key=lambda g: round(objective(metr(rule(v, tp, *g), tr, w)), 4)); cv15[te] = rule(v, tp, *gg)[te]
for k in ["accuracy", "wrong_when_answering", "objective"]:
    f = (lambda idx: objective(metr(cv3_ours, idx, w)) - objective(metr(cv15, idx, w))) if k == "objective" else \
        (lambda idx, k=k: metr(cv3_ours, idx, w)[k] - metr(cv15, idx, w)[k])
    vals = [f(b) for b in boots]
    log(f"  gull rule - cell-15 rule (ours, CV, app-weighted), {k}: {f(np.arange(len(dev))):+.3f} "
        f"[{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]")
(OUT / "rule_search_dev.json").write_text(json.dumps(results, indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))
LOG.close()
