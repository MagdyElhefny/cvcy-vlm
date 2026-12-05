# show_shared_observers.py
# HTML gallery: for every observer who has images in BOTH train and val,
# shows their val images next to their train images.
# Val images that have a confirmed duplicate in train (duplicates_union.csv) get a red border.
#
# Usage (inside the kit folder):
#   python show_shared_observers.py
#   python show_shared_observers.py --max_train 30     # train thumbnails shown per observer

import argparse
import html
import webbrowser
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--kit", default=".")
ap.add_argument("--max_train", type=int, default=24)
a = ap.parse_args()

KIT = Path(a.kit)
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"
OUT_DIR.mkdir(exist_ok=True)
OUT = OUT_DIR / "shared_observers.html"

meta = pd.read_csv(KIT / "data" / "metadata.csv", dtype={"image_id": str, "observer_id": str, "observation_id": str})
tr, va = meta[meta.split == "train"], meta[meta.split == "val"]
shared = sorted(set(tr.observer_id) & set(va.observer_id))

dups = set()
u = OUT_DIR / "duplicates_union.csv"
if u.exists():
    dups = set(pd.read_csv(u, dtype={"val_image": str}).val_image)

rows = []
for o in shared:
    v, t = va[va.observer_id == o], tr[tr.observer_id == o]
    rows.append((o, v, t, len(v) + len(t)))
rows.sort(key=lambda r: -r[3])   # biggest observers first


def thumb(r, side):
    cls = "dup" if r.image_id in dups else ""
    uri = (IMG_DIR / f"{r.image_id}.jpg").resolve().as_uri()
    return (f'<figure class="{cls}" data-sp="{html.escape(r.species)}"><img src="{uri}" loading="lazy">'
            f'<figcaption>{side} {r.image_id}<br><i>{html.escape(r.species)}</i><br>{html.escape(str(r.date))}</figcaption></figure>')


blocks = []
for o, v, t, n in rows:
    species = sorted(set(v.species) | set(t.species))
    t_show = t.sort_values("species").head(a.max_train)
    more = f" (showing {len(t_show)} of {len(t)})" if len(t) > len(t_show) else ""
    blocks.append(f"""
<div class="obs" data-n="{n}" data-nv="{len(v)}" data-dup="{int(v.image_id.isin(dups).any())}" data-sp="{html.escape('|'.join(species))}">
  <div class="head"><b>observer {html.escape(o)}</b> | val: <b>{len(v)}</b> | train: <b>{len(t)}</b>{more}
    | species: {len(species)} | val images with a duplicate in train: <b>{int(v.image_id.isin(dups).sum())}</b></div>
  <div class="side"><div class="lbl">VAL</div>{''.join(thumb(r, 'VAL') for r in v.itertuples())}</div>
  <div class="side"><div class="lbl">TRAIN</div>{''.join(thumb(r, 'TRAIN') for r in t_show.itertuples())}</div>
</div>""")

all_species = sorted(meta.species.unique())
sp_opts = "".join(f'<option value="{html.escape(s)}">{html.escape(s)}</option>' for s in all_species)
n_val_shared = va.observer_id.isin(shared).sum()
n_tr_shared = tr.observer_id.isin(shared).sum()

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Observers in both train and val</title>
<style>
body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
.bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:5;font-size:14px}}
.obs{{background:#fff;border:1px solid #ddd;border-radius:6px;margin:12px 0;padding:8px}}
.head{{font-size:14px;margin-bottom:6px}}
.side{{display:flex;flex-wrap:wrap;gap:6px;align-items:flex-start;margin:4px 0;padding:4px;border-left:4px solid #ccc}}
.side:first-of-type{{border-left-color:#36c}}
.lbl{{font-weight:bold;width:52px;font-size:12px;color:#555}}
figure{{margin:0;width:150px}} img{{width:150px;height:112px;object-fit:cover;background:#eee;border:2px solid transparent}}
figure.dup img{{border-color:#d33}}
figcaption{{font-size:11px;line-height:1.25}}
</style></head><body>
<div class="bar">
  <b>{len(shared)}</b> observers have images in both splits: <b>{n_val_shared}</b> of {len(va)} val images,
  <b>{n_tr_shared}</b> of {len(tr)} train images. Red border = val image with a confirmed duplicate in train.<br>
  min images per observer: <select id="mn"><option>2</option><option>5</option><option>10</option><option>20</option><option>50</option></select>
  &nbsp; species: <select id="sp"><option value="all">all</option>{sp_opts}</select>
  &nbsp; <label><input type="checkbox" id="dup"> only observers with duplicates</label>
  &nbsp; showing <b id="n"></b> observers
</div>
{''.join(blocks)}
<script>
const obs=[...document.querySelectorAll('.obs')];
function apply(){{
  const mn=+document.getElementById('mn').value, sp=document.getElementById('sp').value, dup=document.getElementById('dup').checked;
  let n=0;
  obs.forEach(o=>{{
    const ok=(+o.dataset.n>=mn)&&(sp==='all'||o.dataset.sp.split('|').includes(sp))&&(!dup||o.dataset.dup==='1');
    o.style.display=ok?'block':'none'; if(ok)n++;
  }});
  document.getElementById('n').textContent=n;
}}
['mn','sp','dup'].forEach(id=>document.getElementById(id).addEventListener('change',apply));
apply();
</script></body></html>"""

OUT.write_text(page, encoding="utf-8")
print(f"{len(shared)} observers in both splits | val images: {n_val_shared}/{len(va)} | train images: {n_tr_shared}/{len(tr)}")
print("top 10 observers by number of images:")
for o, v, t, n in rows[:10]:
    print(f"  observer {o}: val {len(v)}, train {len(t)}, species {len(set(v.species) | set(t.species))}")
print("saved:", OUT.resolve())
webbrowser.open(OUT.resolve().as_uri())
