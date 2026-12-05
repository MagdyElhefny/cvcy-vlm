# 19. (a) dev: which components to ship? Same rule family, thresholds re-chosen by 5-fold CV for each set.
#     (b) test: our VLM vs the teammate's inside the FROZEN rule, with paired CIs (nothing is tuned here).
#     Run after cells 15-18 in the same session.
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")

# ---------- (a) component sets, dev only ----------
v, tp = VLM["ours"]
C_full, S_full = C.copy(), S.copy()
blank = np.array([""] * len(dev), dtype=object)
SETS = {"CLIP + specialist + VLM": (C_full, S_full),
        "specialist + VLM (no CLIP)": (blank, S_full),
        "CLIP + VLM (no specialist)": (C_full, blank),
        "VLM only": (blank, blank)}
cv_sets = {}
rows = {}
for name, (c_arr, s_arr) in SETS.items():
    C, S = c_arr, s_arr                       # rule3 reads the globals C and S
    preds = {g: rule3(v, tp, *g) for g in GRID3}
    key = lambda g, idx=None: (round(objective(metr(preds[g], idx, w)), 4), -g[2])
    cv_pred, chosen = np.empty(len(dev), dtype=object), []
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        g_f = max(GRID3, key=lambda g: key(g, tr)); chosen.append(g_f); cv_pred[te] = preds[g_f][te]
    cv_sets[name] = cv_pred
    m = metr(cv_pred, wt=w); m["objective"] = objective(m)
    rows[name] = {**{k: round(float(x), 3) for k, x in m.items()}, "fold choices (T,U,G)": str(chosen)}
C, S = C_full, S_full                         # restore
log("\n(a) component sets, dev, app-weighted, thresholds chosen by 5-fold CV\n" + pd.DataFrame(rows).T.to_string())
full = cv_sets["CLIP + specialist + VLM"]
for name in list(SETS)[1:]:
    vals = [objective(metr(cv_sets[name], b, w)) - objective(metr(full, b, w)) for b in boots]
    d = objective(metr(cv_sets[name], wt=w)) - objective(metr(full, wt=w))
    log(f"  {name} - all three, correct - wrong: {d:+.3f} [{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]")
    rows[name]["minus all three (objective, 95% CI)"] = [round(d, 3), round(np.percentile(vals, 2.5), 3), round(np.percentile(vals, 97.5), 3)]

# ---------- (b) test: ours vs teammate inside the frozen rule ----------
dev_state = dict(C=C, S=S, y=y, groups=groups, w=w)
y = meta.species.reindex(test).to_numpy()
groups = meta.observer_id.reindex(test).astype(str).to_numpy()
C = jl(f_clip).reindex(test).species.map(cname).to_numpy()
S = jl(f_spec).reindex(test).species.map(cname).to_numpy()
w_test = pd.Series(y).map(lambda s: share_app.get(s, 0) / share_test[s]).to_numpy(); w_test = w_test / w_test.mean()
p_ours = rule3(*VT["ours"], FROZEN["t"], FROZEN["u"], FROZEN["g"])
p_team = rule3(*VT["teammate"], FROZEN["t"], FROZEN["u"], FROZEN["g"])
vlm_test = {}
for wname, wt in [("app-weighted", w_test), ("unweighted", None)]:
    vlm_test[wname] = {}
    for k in ["accuracy", "wrong_when_answering", "objective"]:
        f = (lambda b: objective(metr(p_ours, b, wt)) - objective(metr(p_team, b, wt))) if k == "objective" else \
            (lambda b, k=k: metr(p_ours, b, wt)[k] - metr(p_team, b, wt)[k])
        vlm_test[wname][k] = ci(f)
        log(f"(b) test, {wname}, frozen rule, our VLM - teammate VLM, {k}: {vlm_test[wname][k]}")
C, S, y, groups, w = (dev_state[k] for k in ["C", "S", "y", "groups", "w"])
(OUT / "components_and_vlm.json").write_text(json.dumps({"dev_component_sets": rows, "test_ours_minus_teammate": vlm_test},
                                                         indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))
log("saved components_and_vlm.json")
LOG.close()
import shutil; shutil.make_archive("/kaggle/working/outputs", "zip", OUT)
