# 14. Task 3 evidence: (A) our VLM inside the fusion, (B) abstention on degraded photos, (C) calibration
#     Dev only. Test is not touched.
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
import glob, json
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

f_clip, f_spec = need("val_clip.jsonl"), need("val_specialist.jsonl")
f_team = need("val_teammate_vlm.jsonl")
assert f_clip and f_spec and f_team, "upload components/val_clip.jsonl, val_specialist.jsonl, val_teammate_vlm.jsonl"

dev = [str(i) for i in dev_ids]
y = meta.species.reindex(dev).to_numpy()
groups = meta.observer_id.reindex(dev).astype(str).to_numpy()
cname = lambda s: canonical(s) if isinstance(s, str) and s else ""     # any name -> scientific name, or ""

clip = jl(f_clip).reindex(dev).species.map(cname).to_numpy()
spec = jl(f_spec).reindex(dev).species.map(cname).to_numpy()
team_df = jl(f_team).reindex(dev)
ours_df = jl(OUT / "preds" / "adapter_dev.jsonl").reindex(dev)
vlms = {"teammate": (team_df.species.map(cname).to_numpy(), pd.to_numeric(team_df.token_prob, errors="coerce").fillna(0).to_numpy()),
        "ours":     (ours_df.species.fillna("").map(cname).to_numpy(), ours_df.token_prob.astype(float).to_numpy())}

def fuse(c, s, v):
    """The kit's rule (fusion/fuse.py): majority of 2+, else VLM, else specialist, else CLIP, else not sure."""
    pred, branch = [], []
    for a, b, d in zip(c, s, v):
        votes = [x for x in (a, b, d) if x]
        agreed = [x for x in set(votes) if votes.count(x) >= 2]
        if agreed:   pred.append(agreed[0]); branch.append("majority")
        elif d:      pred.append(d);         branch.append("VLM decides")
        elif b:      pred.append(b);         branch.append("specialist")
        elif a:      pred.append(a);         branch.append("CLIP")
        else:        pred.append("");        branch.append("not sure")
    return np.array(pred), np.array(branch)

def sys_metrics(pred):
    ans = pred != ""; ok = ans & (pred == y)
    return ok.astype(float), ans.astype(float)

def boot(fn, groups, n=2000):
    rng = np.random.default_rng(0); uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = [fn(np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])

# ---------- (A) the VLM inside the system ----------
A, res = {}, {}
for name, (v, tp) in vlms.items():
    pred, branch = fuse(clip, spec, v)
    ok, ans = sys_metrics(pred)
    vd = branch == "VLM decides"
    res[name] = (ok, ans, pred)
    A[name] = {"n": len(dev), "accuracy": ok.mean(), "coverage": ans.mean(),
               "wrong_when_answering": 1 - ok[ans == 1].mean(),
               "VLM decides (n)": int(vd.sum()), "VLM decides: accuracy": ok[vd].mean() if vd.any() else np.nan,
               "components disagree, VLM top-1 acc": ((v == y) & (clip != spec))[clip != spec].mean()}
log("\n(A) kit rule with each VLM, dev, names mapped for all components\n" + pd.DataFrame(A).T.round(3).to_string())
okT, ansT, _ = res["teammate"]; okO, ansO, _ = res["ours"]
d_acc = boot(lambda p: okO[p].mean() - okT[p].mean(), groups)
wwa = lambda ok, ans, p: 1 - ok[p][ans[p] == 1].mean()
d_wwa = boot(lambda p: wwa(okO, ansO, p) - wwa(okT, ansT, p), groups)
A["ours - teammate"] = {"accuracy": [okO.mean() - okT.mean(), *d_acc],
                        "wrong_when_answering": [wwa(okO, ansO, np.arange(len(dev))) - wwa(okT, ansT, np.arange(len(dev))), *d_wwa]}
log(f"  ours - teammate: accuracy {A['ours - teammate']['accuracy'][0]:+.3f} [{d_acc[0]:+.3f}, {d_acc[1]:+.3f}] | "
    f"wrong-when-answering {A['ours - teammate']['wrong_when_answering'][0]:+.3f} [{d_wwa[0]:+.3f}, {d_wwa[1]:+.3f}]  (observer bootstrap, 95%)")

# ---------- (B) abstention on degraded photos (synthetic) ----------
N_DEG = 150
nb = set(not_bird[not_bird.label.isin(["none", "hard"])].image_id)
bird_dev = [i for i in dev if i not in nb]
pick = random.Random(123).sample(bird_dev, min(N_DEG, len(bird_dev)))
LEVELS = {"clean":           lambda im, r: im,
          "mild blur":       lambda im, r: im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 80)),
          "mild downscale":  lambda im, r: im.resize((max(8, im.width // 12), max(8, im.height // 12))).resize(im.size),
          "train-like":      lambda im, r: degrade(im, r)}
deg_path = OUT / "preds" / "adapter_degraded_dev.jsonl"
if not deg_path.exists():
    proc, model = load(OUT / "adapter")
    with deg_path.open("w") as f:
        for lev, fn in LEVELS.items():
            for k in tqdm(range(0, len(pick), CFG["batch"]), desc=lev):
                chunk = pick[k:k + CFG["batch"]]
                imgs = [fn(Image.open(IMG_DIR / f"{i}.jpg").convert("RGB"), random.Random(f"{i}-{lev}")) for i in chunk]
                for i, r in zip(chunk, generate(proc, model, imgs, TEXT, CFG["max_new_tokens"])):
                    top = canonical(r["parsed"].get("species", ""))
                    f.write(json.dumps({"image_id": i, "level": lev, "species_top": top,
                                        "token_prob": round(r["token_prob"] if top else 0.0, 4), "raw": r["raw"]}) + "\n")
    free(model)
dg = pd.read_json(deg_path, lines=True, dtype={"image_id": str})
dg["truth"] = dg.image_id.map(meta.species)
dg["abstain"] = dg.species_top.fillna("") == ""
dg["correct"] = dg.species_top == dg.truth
B = {}
for lev in LEVELS:
    g = dg[dg.level == lev]
    B[lev] = {"n": len(g), "abstains": g.abstain.mean(), "accuracy (all)": g.correct.mean(),
              "accuracy when answering": g.correct[~g.abstain].mean(),
              "median token_prob": g.token_prob.median(),
              "answers with tp>=0.9": (g.token_prob >= 0.9).mean()}
log(f"\n(B) our VLM on {len(pick)} dev bird photos, clean vs degraded (synthetic; seed 123)\n" + pd.DataFrame(B).T.round(3).to_string())

# ---------- (C) calibration of token_prob ----------
def ece_table(tp, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1); rows, e = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (tp > lo) & (tp <= hi) if lo > 0 else (tp >= lo) & (tp <= hi)
        if m.any():
            e += m.mean() * abs(tp[m].mean() - correct[m].mean())
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean tp": tp[m].mean(), "accuracy": correct[m].mean()})
    return e, pd.DataFrame(rows)

C = {}
for name, (v, tp) in vlms.items():
    top = ours_df.species_top.fillna("").map(cname).to_numpy() if name == "ours" else v
    correct = (top == y) & (top != "")
    e, tab = ece_table(tp, correct)
    C[name] = {"ECE token_prob": e, "bins": tab.round(3).to_dict("records")}
    log(f"\n(C) {name}: ECE of token_prob = {e:.3f} (10 bins, n={len(dev)})\n" + tab.round(3).to_string(index=False))
C["teammate stated confidence"] = {"distinct values": int(pd.to_numeric(team_df.confidence, errors="coerce").nunique()),
                                   "ECE": ece_table(pd.to_numeric(team_df.confidence, errors="coerce").fillna(0).to_numpy(),
                                                    (vlms["teammate"][0] == y))[0]}
log(f"teammate stated confidence: {C['teammate stated confidence']}")

# reliability plot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect")
for name, col in [("ours", "#1f6feb"), ("teammate", "#d1242f")]:
    t = pd.DataFrame(C[name]["bins"])
    ax.plot(t["mean tp"], t["accuracy"], marker="o", color=col, label=f"{name} (ECE {C[name]['ECE token_prob']:.3f})")
ax.set_xlabel("token_prob (bin mean)"); ax.set_ylabel("accuracy in bin"); ax.set_title(f"Dev reliability, n={len(dev)}")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "reliability_dev.png", dpi=150)

# training curve
if (OUT / "train_log.csv").exists():
    tl = pd.read_csv(OUT / "train_log.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(tl.step, tl.train_loss, label="train loss (25-step mean)", color="#1f6feb")
    d = tl.dropna(subset=["dev_loss"])
    ax.plot(d.step, d.dev_loss, marker="o", label="dev loss (100 images)", color="#d1242f")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("loss"); ax.set_yscale("log"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "train_curve.png", dpi=150)

lat = json.loads((OUT / "latency.json").read_text()) if (OUT / "latency.json").exists() else None
log(f"\nlatency (batch 1): {lat}")
(OUT / "task3_eval.json").write_text(json.dumps({"A_system": A, "B_degraded": B, "C_calibration": C, "latency": lat},
                                                indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))
log("saved task3_eval.json, reliability_dev.png, train_curve.png")
LOG.close()
import shutil; shutil.make_archive("/kaggle/working/outputs", "zip", OUT)
