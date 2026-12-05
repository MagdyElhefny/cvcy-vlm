# check_not_bird.py
# Finds images that are probably NOT a clear photo of a bird (feather, nest, eggs, empty scene, tiny/blurred bird...)
# with zero-shot CLIP: each image is scored against "bird" prompts vs "no bird" prompts.
# Writes a CSV sorted by bird probability and a labelling gallery (Bird / Bird hard to see / No bird).
#
# Usage (inside the kit folder):
#   python check_not_bird.py                 # compute scores (cached) + gallery of the 150 lowest
#   python check_not_bird.py --show 300      # more images in the gallery
#
# Outputs (dup_check_output/): not_bird_scores.csv, not_bird_gallery.html, emb_clip_*.npz (cache)
# Save the gallery download as dup_check_output/not_bird_labels.csv

import argparse
import html
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/clip-vit-base-patch32")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--show", type=int, default=150)
a = ap.parse_args()

KIT = Path(".").resolve()
IMG_DIR = KIT / "data" / "images"
OUT = KIT / "dup_check_output"
OUT.mkdir(exist_ok=True)
CACHE = OUT / f"emb_clip_{a.model.split('/')[-1]}.npz"

BIRD = ["a photo of a bird", "a photo of a bird perched on a branch", "a photo of a bird in flight",
        "a photo of a bird on water", "a photo of a bird on the ground"]
NOT_BIRD = ["a photo of a feather", "a photo of a bird nest", "a photo of bird eggs", "a photo of a dead bird",
            "a photo of a landscape with no animals", "a photo of trees and sky with no animals",
            "a very blurry photo", "a screenshot of a phone", "a drawing", "a photo of a person",
            "a photo of a squirrel", "a photo of a cat"]

meta = pd.read_csv(KIT / "data" / "metadata.csv", dtype={"image_id": str, "observer_id": str})
ids = list(meta.image_id)

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(a.model).to(device).eval()
proc = CLIPProcessor.from_pretrained(a.model)


def img_feat(pixel_values):
    vo = model.vision_model(pixel_values=pixel_values)
    return model.visual_projection(vo.pooler_output)


def txt_feat(input_ids, attention_mask):
    to = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
    return model.text_projection(to.pooler_output)


# ---------- image embeddings (cached) ----------
E = None
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    if list(z["ids"]) == ids:
        E = z["E"]
        print("loaded cached CLIP embeddings:", E.shape)
if E is None:
    out = []
    with torch.no_grad():
        for s in tqdm(range(0, len(ids), a.batch), desc=f"CLIP on {device}"):
            ims = []
            for i in ids[s:s + a.batch]:
                with Image.open(IMG_DIR / f"{i}.jpg") as im:
                    ims.append(im.convert("RGB"))
            x = proc(images=ims, return_tensors="pt").to(device)
            f = img_feat(x["pixel_values"])
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    E = np.concatenate(out)
    np.savez(CACHE, E=E, ids=np.array(ids))

# ---------- text embeddings + scores ----------
with torch.no_grad():
    t = proc(text=BIRD + NOT_BIRD, return_tensors="pt", padding=True).to(device)
    T = torch.nn.functional.normalize(txt_feat(t["input_ids"], t["attention_mask"]).float(), dim=-1).cpu().numpy()
logits = 100.0 * E @ T.T
p = np.exp(logits - logits.max(1, keepdims=True))
p /= p.sum(1, keepdims=True)
meta["p_bird"] = p[:, :len(BIRD)].sum(1)
meta["top_not_bird"] = [NOT_BIRD[j] for j in p[:, len(BIRD):].argmax(1)]
meta = meta.sort_values("p_bird").reset_index(drop=True)
meta[["image_id", "split", "species", "observer_id", "p_bird", "top_not_bird"]].to_csv(OUT / "not_bird_scores.csv", index=False)

print("\nimages with p_bird below threshold:")
for th in [0.1, 0.2, 0.3, 0.5]:
    m = meta.p_bird < th
    print(f"  p_bird < {th}: {int(m.sum())} images (train {int((m & (meta.split == 'train')).sum())}, "
          f"val {int((m & (meta.split == 'val')).sum())})")
print("\nmost common 'not bird' prompt among the 200 lowest:")
print(meta.head(200).top_not_bird.value_counts().to_string())

# ---------- gallery ----------
show = meta.head(a.show)
cards = "".join(f"""
<div class="card" data-id="{r.image_id}" data-split="{r.split}" data-sp="{html.escape(r.species)}" data-p="{r.p_bird:.4f}">
  <img src="{(IMG_DIR / f'{r.image_id}.jpg').as_uri()}" loading="lazy">
  <div class="cap">{r.image_id} | {r.split}<br><i>{html.escape(r.species)}</i><br>p_bird {r.p_bird:.3f} | {html.escape(r.top_not_bird)}
  <span class="tag"></span></div>
  <div class="btns"><button data-l="bird" onclick="setL(this)">Bird</button>
  <button data-l="hard" onclick="setL(this)">Bird, hard to see</button>
  <button data-l="none" onclick="setL(this)">No bird</button></div>
</div>""" for r in show.itertuples())

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Possibly not a bird</title><style>
body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
.bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:5}}
.card{{display:inline-block;vertical-align:top;margin:6px;padding:6px;background:#fff;border:2px solid #ddd;border-radius:6px;width:260px}}
.card.lnone{{border-color:#d33;background:#fff5f5}} .card.lhard{{border-color:#e90;background:#fffaf0}} .card.lbird{{border-color:#2a8}}
img{{width:260px;height:195px;object-fit:contain;background:#eee}} .cap{{font-size:12px;margin:4px 0}}
.btns{{display:flex;gap:4px}} .btns button{{flex:1;font-size:11px;padding:5px;cursor:pointer}} .btns button.on{{background:#333;color:#fff}}
</style></head><body>
<div class="bar"><b>{len(show)}</b> images with the lowest CLIP bird probability.
 &nbsp; <label><input type="checkbox" id="unl"> unlabelled only</label>
 &nbsp; labelled <b id="nl"></b> | no bird <b id="nn"></b> | hard <b id="nh"></b>
 &nbsp; <button onclick="exportCsv()">Download CSV</button></div>
{cards}
<script>
const KEY='cvcy_notbird_v1', cards=[...document.querySelectorAll('.card')];
let L={{}}; try{{L=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(L))}}catch(e){{}}}}
function paint(c){{const l=L[c.dataset.id]; c.classList.remove('lbird','lhard','lnone'); if(l)c.classList.add('l'+l);
 c.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.l===l));}}
function setL(b){{const c=b.closest('.card'); if(L[c.dataset.id]===b.dataset.l)delete L[c.dataset.id]; else L[c.dataset.id]=b.dataset.l; save(); paint(c); apply();}}
function apply(){{const u=document.getElementById('unl').checked;
 cards.forEach(c=>c.style.display=(!u||!L[c.dataset.id])?'inline-block':'none');
 const v=Object.values(L); document.getElementById('nl').textContent=v.length;
 document.getElementById('nn').textContent=v.filter(x=>x==='none').length; document.getElementById('nh').textContent=v.filter(x=>x==='hard').length;}}
function exportCsv(){{let t='image_id,split,species,p_bird,label\\n';
 cards.forEach(c=>{{const l=L[c.dataset.id]; if(l)t+=[c.dataset.id,c.dataset.split,c.dataset.sp,c.dataset.p,l].join(',')+'\\n';}});
 const x=document.createElement('a'); x.href=URL.createObjectURL(new Blob([t],{{type:'text/csv'}})); x.download='not_bird_labels.csv'; x.click();}}
document.getElementById('unl').addEventListener('change',apply); cards.forEach(paint); apply();
</script></body></html>"""
g = OUT / "not_bird_gallery.html"
g.write_text(page, encoding="utf-8")
print("\ngallery:", g)
webbrowser.open(g.as_uri())
