# dino_dups.py
# DINOv2 near-duplicate check, in one file, with the same flow and CSV columns as the pHash script.
#
#   python dino_dups.py compute   embeddings + val/train similarities -> dup_check_output/dino_pairs.csv
#                                 (also within_val_dino_pairs.csv, NULL table, SUMMARY)
#   python dino_dups.py gallery   labelling page (A / B / C buttons, precision table, Download CSV)
#                                 -> save the download as dup_check_output/dino_labels.csv
#   python dino_dups.py compare   pHash labels vs DINOv2 labels -> dup_check_output/duplicates_union.csv
#   python dino_dups.py all       compute, then gallery
#
# Run inside the kit folder, after the pHash script.

import argparse
import html
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

# ============ settings ============
KIT = Path(".")   # run from the repo root (data/ and components/ copied from the kit)
META_CSV = KIT / "data" / "metadata.csv"
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"
PHASH_CSV_UNUSED = OUT_DIR / "val_train_near_duplicates.csv"

MODEL_NAME = "facebook/dinov2-small"   # "facebook/dinov2-base" is better but slower
BATCH = 32
WORKERS = 2
TOP_K = 3              # nearest train images kept per val image
STORE_MIN_SIM = 0.80   # pairs below this are not saved
BANDS = [0.80, 0.85, 0.90, 0.95, 0.98, 1.01]   # similarity bands for the gallery / precision table

OUT_DIR.mkdir(exist_ok=True)
CACHE = OUT_DIR / f"emb_{MODEL_NAME.split('/')[-1]}.npz"


def _torch():
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import AutoModel
    return torch, DataLoader, Dataset, transforms, AutoModel

def embed(ids, device):
    torch, DataLoader, Dataset, transforms, AutoModel = _torch()
    from PIL import Image
    from tqdm import tqdm
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),   # no crop, so the whole image is seen
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class Imgs(Dataset):
        def __init__(self, ids):
            self.ids = list(ids)

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            with Image.open(IMG_DIR / f"{self.ids[i]}.jpg") as im:
                return tfm(im.convert("RGB"))

    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    dl = DataLoader(Imgs(ids), batch_size=BATCH, num_workers=WORKERS)
    out = []
    with torch.no_grad():
        for x in tqdm(dl, desc="embedding"):
            x = x.to(device)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                h = model(pixel_values=x).last_hidden_state[:, 0]   # CLS token
            out.append(torch.nn.functional.normalize(h.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def band_of(s):
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        if lo <= s < hi:
            return f"{lo:.2f}-{min(hi, 1.0):.2f}"
    return "<0.80"


def compute():
    meta = pd.read_csv(META_CSV, dtype={"image_id": str, "observer_id": str, "observation_id": str})
    meta = meta.reset_index(drop=True)
    meta["date_p"] = pd.to_datetime(meta["date"], format="mixed", errors="coerce").dt.date
    torch = _torch()[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # ---------- 1. embeddings (cached) ----------
    E = None
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if list(z["ids"]) == list(meta.image_id):
            E = z["E"]
            print("loaded cached embeddings:", E.shape)
    if E is None:
        E = embed(meta.image_id, device)
        np.savez(CACHE, E=E, ids=np.array(meta.image_id))
        print("saved embeddings:", E.shape)

    tr = np.where(meta.split == "train")[0]
    va = np.where(meta.split == "val")[0]

    def pair_row(vi, ti, sim, a="val", b="train"):
        v, t = meta.loc[vi], meta.loc[ti]
        return {
            f"{a}_image": v.image_id, f"{b}_image": t.image_id, "sim": round(sim, 4), "band": band_of(sim),
            f"{a}_species": v.species, f"{b}_species": t.species,
            f"{a}_observer": v.observer_id, f"{b}_observer": t.observer_id,
            f"{a}_obs": v.observation_id, f"{b}_obs": t.observation_id,
            "same_observer": v.observer_id == t.observer_id,
            "same_species": v.species == t.species,
            "same_date": bool(pd.notna(v.date_p) and v.date_p == t.date_p),
        }

    # ---------- 2. val x train ----------
    S = E[va] @ E[tr].T
    top = np.argsort(-S, axis=1)[:, :TOP_K]
    rows = [pair_row(vi, tr[b], float(S[a, b]))
            for a, vi in enumerate(va) for b in top[a] if S[a, b] >= STORE_MIN_SIM]
    pairs = pd.DataFrame(rows).sort_values("sim", ascending=False).reset_index(drop=True)

    # pHash distance of the same pair, if pHash found it
    pairs["phash_distance"] = ""
    if PHASH_CSV.exists():
        ph = pd.read_csv(PHASH_CSV, dtype={"val_image": str, "train_image": str})
        dmap = {(v, t): d for v, t, d in zip(ph.val_image, ph.train_image, ph.distance)}
        pairs["phash_distance"] = [dmap.get((v, t), "") for v, t in zip(pairs.val_image, pairs.train_image)]
    pairs.to_csv(OUT_DIR / "dino_pairs.csv", index=False)

    # ---------- 3. val x val (different observation) ----------
    Sv = E[va] @ E[va].T
    np.fill_diagonal(Sv, -1)
    rows = []
    obs = meta.loc[va, "observation_id"].to_numpy()
    for a in range(len(va)):
        for b in np.argsort(-Sv[a])[:TOP_K]:
            if b > a and Sv[a, b] >= STORE_MIN_SIM and obs[a] != obs[b]:
                rows.append(pair_row(va[a], va[b], float(Sv[a, b]), "img_a", "img_b"))
    within = pd.DataFrame(rows)
    if len(within):
        within = within.sort_values("sim", ascending=False)
    within.to_csv(OUT_DIR / "within_val_dino_pairs.csv", index=False)

    # ---------- 4. calibration: what similarity do genuinely different photos reach? ----------
    nn_sim = S.max(axis=1)
    nn_same = meta.loc[va, "observer_id"].to_numpy() == meta.loc[tr[S.argmax(axis=1)], "observer_id"].to_numpy()
    print("\n===== nearest train image, per val image =====")
    for flag, name in [(True, "nearest is SAME observer"), (False, "nearest is OTHER observer")]:
        s = nn_sim[nn_same == flag]
        if len(s):
            print(f"{name}: n={len(s)} | quantiles 50/75/90/95/99:",
                  np.round(np.quantile(s, [.5, .75, .9, .95, .99]), 3).tolist())

    # null: random val/train pairs from different observers
    rng = np.random.default_rng(0)
    a = rng.integers(0, len(va), 50000); b = rng.integers(0, len(tr), 50000)
    keep = meta.observer_id.to_numpy()[va[a]] != meta.observer_id.to_numpy()[tr[b]]
    null = (E[va[a[keep]]] * E[tr[b[keep]]]).sum(1)
    print(f"\nNULL (random val/train pairs, different observers, n={keep.sum()}):")
    for t in BANDS[:-1]:
        print(f"  sim >= {t:.2f}: {(null >= t).mean():.4%} of random pairs")

    # ---------- 5. summary (same layout as the pHash script) ----------
    print("\n========== SUMMARY ==========")
    print(f"val images: {len(va)} | train images: {len(tr)}")
    print(f"val-train pairs with sim >= {STORE_MIN_SIM}: {len(pairs)} (top {TOP_K} per val image)")
    print(f"unique val images with such a pair: {pairs.val_image.nunique()} ({pairs.val_image.nunique() / len(va):.1%})")
    print("\npairs per band (same observer / other observer):")
    print(pd.crosstab(pairs.band, pairs.same_observer.map({True: "same observer", False: "other observer"}))
          .sort_index(ascending=False).to_string())
    found_by_phash = (pairs.phash_distance.astype(str) != "").sum()
    print(f"\npairs also found by pHash: {found_by_phash}")
    print(f"pairs with DIFFERENT species label: {(~pairs.same_species).sum()}")
    print(f"val-val pairs (different observation) with sim >= {STORE_MIN_SIM}: {len(within)}")
    print("\nall outputs in:", OUT_DIR.resolve())



def gallery():
    OUT_G = OUT_DIR / "dino_gallery_label.html"
    pairs = pd.read_csv(OUT_DIR / "dino_pairs.csv", dtype={"val_image": str, "train_image": str, "phash_distance": str}).fillna({"phash_distance": ""})
    pairs = pairs.sort_values(["sim", "val_image"], ascending=[False, True]).reset_index(drop=True)
    bands = sorted(pairs.band.unique(), reverse=True)


    def img_tag(image_id):
        return f'<img src="{(IMG_DIR / f"{image_id}.jpg").resolve().as_uri()}" loading="lazy">'


    cards = []
    for r in pairs.itertuples():
        obs = "same" if r.same_observer else "other"
        pid = f"{r.val_image}|{r.train_image}"
        ph = f" | pHash d={r.phash_distance}" if str(r.phash_distance) else " | not in pHash"
        cards.append(f"""
    <div class="card" data-pid="{html.escape(pid)}" data-val="{html.escape(r.val_image)}" data-train="{html.escape(r.train_image)}"
         data-sim="{r.sim:.4f}" data-band="{r.band}" data-same-sp="{int(r.same_species)}" data-same-obs="{int(r.same_observer)}"
         data-same-date="{int(r.same_date)}" data-ph="{html.escape(str(r.phash_distance))}">
      <div class="head">sim = <b>{r.sim:.3f}</b> | observer: <b>{obs}</b> | date: {'same' if r.same_date else 'other'}
         | label: {'same' if r.same_species else '<span class="bad">DIFFERENT</span>'}{ph}
         | <span class="tag">unlabelled</span></div>
      <div class="row">
        <figure>{img_tag(r.val_image)}
          <figcaption>VAL {html.escape(r.val_image)}<br><i>{html.escape(str(r.val_species))}</i><br>obs {r.val_obs}</figcaption></figure>
        <figure>{img_tag(r.train_image)}
          <figcaption>TRAIN {html.escape(r.train_image)}<br><i>{html.escape(str(r.train_species))}</i><br>obs {r.train_obs}</figcaption></figure>
      </div>
      <div class="btns">
        <button data-l="A" onclick="setLabel(this)">A: Same photo</button>
        <button data-l="B" onclick="setLabel(this)">B: Same scene / session</button>
        <button data-l="C" onclick="setLabel(this)">C: Different</button>
      </div>
    </div>""")

    band_opts = "".join(f'<option value="{b}">{b}</option>' for b in bands)

    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Label DINOv2 pairs</title>
    <style>
    body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
    .bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:5}}
    .card{{display:inline-block;vertical-align:top;margin:8px;padding:8px;background:#fff;border:2px solid #ddd;border-radius:6px}}
    .card.lA,.card.lB{{border-color:#d33;background:#fff5f5}}
    .card.lC{{border-color:#2a8;background:#f3fbf7}}
    .row{{display:flex;gap:8px}} figure{{margin:0;width:280px}}
    img{{width:280px;height:210px;object-fit:contain;background:#eee}}
    figcaption{{font-size:12px;margin-top:4px}} .head{{font-size:13px;margin-bottom:6px;max-width:570px}}
    .bad{{color:#d33;font-weight:bold}}
    .btns{{display:flex;gap:6px;margin-top:6px}}
    .btns button{{flex:1;padding:6px;cursor:pointer;border:1px solid #bbb;background:#f4f4f4;border-radius:4px}}
    .btns button.on{{background:#333;color:#fff}}
    table.prec{{border-collapse:collapse;font-size:12px;margin-top:6px}}
    table.prec td,table.prec th{{border:1px solid #ccc;padding:2px 8px;text-align:center}}
    </style></head><body>
    <div class="bar">
      band: <select id="band"><option value="all">all</option>{band_opts}</select>
      &nbsp; observer: <select id="obs"><option value="all">all</option><option value="0">other only</option><option value="1">same only</option></select>
      &nbsp; <label><input type="checkbox" id="noph"> not found by pHash</label>
      &nbsp; <label><input type="checkbox" id="unl"> unlabelled only</label>
      &nbsp; <label><input type="checkbox" id="smp"> sample only</label>
      &nbsp; <button onclick="makeSample()">Sample 20 per band &amp; observer</button>
      &nbsp; showing <b id="n"></b> / {len(pairs)} | labelled <b id="nl"></b>
      &nbsp; <button onclick="exportCsv()">Download CSV</button>
      &nbsp; <button onclick="if(confirmReset())resetAll()">Clear labels</button>
      <table class="prec" id="prec"></table>
    </div>
    {''.join(cards)}
    <script>
    const KEY = 'cvcy_dino_labels_v1', SKEY = 'cvcy_dino_sample_v1';
    const cards = [...document.querySelectorAll('.card')];
    let labels = {{}}, sample = new Set();
    try {{ labels = JSON.parse(localStorage.getItem(KEY) || '{{}}'); }} catch(e) {{ labels = {{}}; }}
    try {{ sample = new Set(JSON.parse(localStorage.getItem(SKEY) || '[]')); }} catch(e) {{ sample = new Set(); }}
    function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(labels)); localStorage.setItem(SKEY, JSON.stringify([...sample])); }} catch(e) {{}} }}
    function paint(c) {{
      const l = labels[c.dataset.pid];
      c.classList.remove('lA','lB','lC'); if (l) c.classList.add('l' + l);
      c.querySelectorAll('.btns button').forEach(b => b.classList.toggle('on', b.dataset.l === l));
      c.querySelector('.tag').textContent = l ? ({{A:'A: same photo',B:'B: same scene',C:'C: different'}})[l] : 'unlabelled';
    }}
    function setLabel(btn) {{
      const c = btn.closest('.card'), l = btn.dataset.l;
      if (labels[c.dataset.pid] === l) delete labels[c.dataset.pid]; else labels[c.dataset.pid] = l;
      save(); paint(c); apply();
    }}
    function makeSample() {{
      let seed = 12345; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      const by = {{}};
      cards.forEach(c => {{ const k = c.dataset.band + '|' + c.dataset.sameObs; (by[k] = by[k] || []).push(c.dataset.pid); }});
      sample = new Set();
      Object.keys(by).sort().forEach(k => {{
        const a = by[k].slice();
        for (let i = a.length - 1; i > 0; i--) {{ const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }}
        a.slice(0, 20).forEach(p => sample.add(p));
      }});
      document.getElementById('smp').checked = true; save(); apply();
    }}
    function precTable() {{
      const s = {{}};
      cards.forEach(c => {{
        const k = c.dataset.band + '|' + (c.dataset.sameObs === '1' ? 'same' : 'other'), l = labels[c.dataset.pid];
        s[k] = s[k] || {{total:0, checked:0, A:0, B:0, C:0}};
        s[k].total++; if (l) {{ s[k].checked++; s[k][l]++; }}
      }});
      let h = '<tr><th>band</th><th>observer</th><th>pairs</th><th>checked</th><th>A</th><th>B</th><th>C</th><th>duplicate (A+B) / checked</th></tr>';
      Object.keys(s).sort().reverse().forEach(k => {{
        const [b, o] = k.split('|'), r = s[k], p = r.checked ? ((r.A + r.B) / r.checked * 100).toFixed(0) + '%' : '-';
        h += `<tr><td>${{b}}</td><td>${{o}}</td><td>${{r.total}}</td><td>${{r.checked}}</td><td>${{r.A}}</td><td>${{r.B}}</td><td>${{r.C}}</td><td>${{p}}</td></tr>`;
      }});
      document.getElementById('prec').innerHTML = h;
    }}
    function apply() {{
      const band = document.getElementById('band').value, obs = document.getElementById('obs').value;
      const noph = document.getElementById('noph').checked, unl = document.getElementById('unl').checked, smp = document.getElementById('smp').checked;
      let n = 0;
      cards.forEach(c => {{
        const ok = (band === 'all' || c.dataset.band === band) && (obs === 'all' || c.dataset.sameObs === obs)
                && (!noph || c.dataset.ph === '') && (!unl || !labels[c.dataset.pid]) && (!smp || sample.has(c.dataset.pid));
        c.style.display = ok ? 'inline-block' : 'none'; if (ok) n++;
      }});
      document.getElementById('n').textContent = n;
      document.getElementById('nl').textContent = Object.keys(labels).length;
      precTable();
    }}
    function exportCsv() {{
      let t = 'val_image,train_image,sim,band,same_observer,same_species,same_date,phash_distance,label,is_duplicate,remove_image\\n';
      cards.forEach(c => {{
        const l = labels[c.dataset.pid]; if (!l) return;
        const dup = (l === 'A' || l === 'B');
        t += [c.dataset.val, c.dataset.train, c.dataset.sim, c.dataset.band, c.dataset.sameObs, c.dataset.sameSp,
              c.dataset.sameDate, c.dataset.ph, l, dup ? 1 : 0, dup ? c.dataset.val : ''].join(',') + '\\n';
      }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([t], {{type: 'text/csv'}}));
      a.download = 'dino_labels.csv'; a.click();
    }}
    function confirmReset() {{ return document.getElementById('nl').textContent === '0' || window.prompt('Type CLEAR to delete all labels') === 'CLEAR'; }}
    function resetAll() {{ labels = {{}}; save(); cards.forEach(paint); apply(); }}
    ['band','obs','noph','unl','smp'].forEach(id => document.getElementById(id).addEventListener('change', apply));
    cards.forEach(paint); apply();
    </script></body></html>"""

    OUT_G.write_text(page, encoding="utf-8")
    print("saved:", OUT_G.resolve(), f"({len(pairs)} pairs)")
    webbrowser.open(OUT_G.resolve().as_uri())


def compare(a):
    ph = pd.read_csv(a.phash, dtype={"val_image": str, "train_image": str})
    dn = pd.read_csv(a.dino, dtype={"val_image": str, "train_image": str})
    for d in (ph, dn):
        d["dup"] = d.label.isin(["A", "B"])
        d["same_observer"] = d.same_observer.astype(int).astype(bool)

    # ---------- 1. each method ----------
    rows = []
    for name, d in [("pHash", ph), ("DINOv2", dn)]:
        rows.append({
            "method": name, "labelled pairs": len(d), "duplicate pairs (A+B)": int(d.dup.sum()),
            "precision": round(d.dup.mean(), 3) if len(d) else None,
            "dup val images": d[d.dup].val_image.nunique(),
            "dup pairs, same observer": int((d.dup & d.same_observer).sum()),
            "dup pairs, other observer": int((d.dup & ~d.same_observer).sum()),
        })
    print("===== 1. each method (labelled pairs only) =====")
    print(pd.DataFrame(rows).to_string(index=False))

    # precision by level
    print("\npHash: duplicate rate per distance and observer")
    print(ph.groupby(["distance", "same_observer"]).dup.agg(["size", "sum", "mean"]).round(3).to_string())
    print("\nDINOv2: duplicate rate per band and observer")
    print(dn.groupby(["band", "same_observer"]).dup.agg(["size", "sum", "mean"]).round(3)
          .sort_index(ascending=False).to_string())

    # ---------- 2. overlap of duplicate val images ----------
    P = set(ph[ph.dup].val_image)
    D = set(dn[dn.dup].val_image)
    print("\n===== 2. duplicate val images found by each method =====")
    print(f"both:        {len(P & D)}")
    print(f"pHash only:  {len(P - D)}")
    print(f"DINOv2 only: {len(D - P)}")
    print(f"union:       {len(P | D)}  ({len(P | D) / a.n_val:.1%} of {a.n_val} val images)")

    other_obs_dino = dn[dn.dup & ~dn.same_observer]
    print(f"\nDINOv2 duplicates from a DIFFERENT observer (not caught by an observer split): {len(other_obs_dino)} pairs")
    if len(other_obs_dino):
        print(other_obs_dino[["val_image", "train_image", "sim", "label", "same_species"]].to_string(index=False))

    only_dino = dn[dn.dup & dn.val_image.isin(D - P)]
    if len(only_dino):
        print("\nexamples found by DINOv2 but not pHash:")
        print(only_dino[["val_image", "train_image", "sim", "same_observer", "label"]].head(10).to_string(index=False))

    # ---------- 3. union file ----------
    u = pd.concat([
        ph[ph.dup].assign(method="pHash", score=ph.distance.astype(str).radd("distance "))[
            ["val_image", "train_image", "method", "score", "same_observer", "label"]],
        dn[dn.dup].assign(method="DINOv2", score=dn.sim.map(lambda s: f"sim {s:.3f}"))[
            ["val_image", "train_image", "method", "score", "same_observer", "label"]],
    ], ignore_index=True)
    u.to_csv(a.out, index=False)
    print(f"\nsaved {len(u)} duplicate pairs ({u.val_image.nunique()} val images) -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compute", "gallery", "compare", "all"])
    ap.add_argument("--phash", default=str(OUT_DIR / "phash_labels.csv"))
    ap.add_argument("--dino", default=str(OUT_DIR / "dino_labels.csv"))
    ap.add_argument("--out", default=str(OUT_DIR / "duplicates_union.csv"))
    ap.add_argument("--n_val", type=int, default=1161)
    a = ap.parse_args()
    if a.step in ("compute", "all"):
        compute()
    if a.step in ("gallery", "all"):
        gallery()
    if a.step == "compare":
        compare(a)


if __name__ == "__main__":
    main()
