# 18. THE TEST, ONCE. Rule and thresholds are frozen (chosen on dev in cells 15-17); nothing is tuned here.
#     Run after cells 15-17. Do not change T/U/G after looking at this output.
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
FROZEN = dict(t=0.6, u=0.95, g=0.0)          # = fuse.py defaults
log(f"\n######## TEST (run once) | frozen rule {FROZEN} ########")

test = [str(i) for i in test_ids]
dev_state = dict(C=C, S=S, y=y, groups=groups, w=w)          # keep dev arrays
y = meta.species.reindex(test).to_numpy()
groups = meta.observer_id.reindex(test).astype(str).to_numpy()
C = jl(f_clip).reindex(test).species.map(cname).to_numpy()
S = jl(f_spec).reindex(test).species.map(cname).to_numpy()
t_ours = jl(OUT / "preds" / "adapter_test.jsonl").reindex(test)
t_team = jl(f_team).reindex(test)
VT = {"ours": (t_ours.species.fillna("").map(cname).to_numpy(), t_ours.token_prob.astype(float).to_numpy()),
      "teammate": (t_team.species.map(cname).to_numpy(), pd.to_numeric(t_team.token_prob, errors="coerce").fillna(0).to_numpy())}
share_test = pd.Series(y).value_counts(normalize=True)
w = pd.Series(y).map(lambda s: share_app.get(s, 0) / share_test[s]).to_numpy(); w = w / w.mean()
log(f"test images {len(test)}, observers {len(set(groups))}, app-weighted effective n {w.sum()**2 / (w**2).sum():.0f}")

uo_t = np.unique(groups); idx_t = {g: np.where(groups == g)[0] for g in uo_t}
rngt = np.random.default_rng(2)
boots_t = [np.concatenate([idx_t[g] for g in rngt.choice(uo_t, len(uo_t))]) for _ in range(2000)]
def ci(fn):
    vals = [fn(b) for b in boots_t]; return [round(fn(np.arange(len(test))), 3), round(np.percentile(vals, 2.5), 3), round(np.percentile(vals, 97.5), 3)]

systems = {"kit rule + teammate VLM (what was deployed, names fixed)": kit(VT["teammate"][0]),
           "kit rule + our VLM": kit(VT["ours"][0]),
           "SHIPPED: frozen rule + our VLM": rule3(*VT["ours"], FROZEN["t"], FROZEN["u"], FROZEN["g"]),
           "frozen rule + teammate VLM": rule3(*VT["teammate"], FROZEN["t"], FROZEN["u"], FROZEN["g"])}
final = {}
for wname, wt in [("app-weighted", w), ("unweighted", None)]:
    rows = {}
    for name, p in systems.items():
        rows[name] = {k: ci(lambda b, k=k: (metr(p, b, wt)[k] if k != "objective" else objective(metr(p, b, wt))))
                      for k in ["accuracy", "coverage", "wrong_when_answering", "objective"]}
    final[wname] = rows
    log(f"\n--- test, {wname} (value [95% CI], observer bootstrap) ---\n" + pd.DataFrame(rows).T.to_string())
    ship, base = systems["SHIPPED: frozen rule + our VLM"], systems["kit rule + teammate VLM (what was deployed, names fixed)"]
    for k in ["accuracy", "wrong_when_answering", "objective"]:
        f = (lambda b: objective(metr(ship, b, wt)) - objective(metr(base, b, wt))) if k == "objective" else \
            (lambda b, k=k: metr(ship, b, wt)[k] - metr(base, b, wt)[k])
        log(f"  shipped - deployed, {k}: {ci(f)}")
        final[wname][f"shipped - deployed, {k}"] = ci(f)

dev_cv = results["ours"]["rule3"]["metrics"]["gull rule, 5-fold CV"]
dev_in = results["ours"]["rule3"]["metrics"]["gull rule, in-sample"]
log(f"\noptimism check (app-weighted objective): dev in-sample {dev_in['objective']:.3f} | dev 5-fold CV {dev_cv['objective']:.3f} | "
    f"test {final['app-weighted']['SHIPPED: frozen rule + our VLM']['objective'][0]:.3f}")
(OUT / "test_once.json").write_text(json.dumps({"frozen_rule": FROZEN, "results": final,
                                                "dev_in_sample": dev_in, "dev_cv": dev_cv}, indent=2, default=float))
C, S, y, groups, w = (dev_state[k] for k in ["C", "S", "y", "groups", "w"])   # restore dev arrays
LOG.close()
import shutil; shutil.make_archive("/kaggle/working/outputs", "zip", OUT)
