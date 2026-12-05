# show_pairs.py
# HTML gallery of val/train near-duplicate pairs (from the pHash script) with labelling buttons.
# For each pair: "Same photo" (A), "Same bird, same session" (B), "Different" (C).
# A live table shows, per distance level, how many pairs were checked and how many are duplicates (A+B).
# Labels are saved in the browser as you go; "Download CSV" exports them.
#
# Usage (inside the kit folder):
#   python show_pairs.py
# Then put the downloaded CSV in dup_check_output/ (e.g. dup_check_output/phash_labels.csv).

import html
import webbrowser
from pathlib import Path

import pandas as pd

KIT = Path(".")   # run from the repo root (data/ and components/ copied from the kit)
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"
CSV = OUT_DIR / "val_train_near_duplicates.csv"
OUT = OUT_DIR / "gallery_label.html"

pairs = pd.read_csv(CSV, dtype={"val_image": str, "train_image": str})
pairs = pairs.sort_values(["distance", "val_image"]).reset_index(drop=True)


def img_tag(image_id):
    uri = (IMG_DIR / f"{image_id}.jpg").resolve().as_uri()
    return f'<img src="{uri}" loading="lazy">'


cards = []
for k, r in enumerate(pairs.itertuples()):
    obs = "same" if r.same_observer else "other"
    pid = f"{r.val_image}|{r.train_image}"
    cards.append(f"""
<div class="card{'' if r.same_species else ' diff'}" data-pid="{html.escape(pid)}" data-k="{k}"
     data-val="{html.escape(r.val_image)}" data-train="{html.escape(r.train_image)}"
     data-d="{r.distance}" data-same-sp="{int(r.same_species)}" data-same-obs="{int(r.same_observer)}">
  <div class="head">distance = <b>{r.distance}</b> | observer: {obs}
     | label: {'same' if r.same_species else '<span class="bad">DIFFERENT</span>'}
     | <span class="tag">unlabelled</span></div>
  <div class="row">
    <figure>{img_tag(r.val_image)}
      <figcaption>VAL {html.escape(r.val_image)}<br><i>{html.escape(str(r.val_species))}</i><br>obs {r.val_obs}</figcaption></figure>
    <figure>{img_tag(r.train_image)}
      <figcaption>TRAIN {html.escape(r.train_image)}<br><i>{html.escape(str(r.train_species))}</i><br>obs {r.train_obs}</figcaption></figure>
  </div>
  <div class="btns">
    <button data-l="A" onclick="setLabel(this)">A: Same photo</button>
    <button data-l="B" onclick="setLabel(this)">B: Same bird, same session</button>
    <button data-l="C" onclick="setLabel(this)">C: Different</button>
  </div>
</div>""")

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Label near-duplicate pairs</title>
<style>
body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
.bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:5}}
.card{{display:inline-block;vertical-align:top;margin:8px;padding:8px;background:#fff;border:2px solid #ddd;border-radius:6px}}
.card.diff .head{{color:#d33}}
.card.lA,.card.lB{{border-color:#d33;background:#fff5f5}}
.card.lC{{border-color:#2a8;background:#f3fbf7}}
.row{{display:flex;gap:8px}}
figure{{margin:0;width:280px}}
img{{width:280px;height:210px;object-fit:contain;background:#eee}}
figcaption{{font-size:12px;margin-top:4px}}
.head{{font-size:13px;margin-bottom:6px;max-width:570px}}
.bad{{color:#d33;font-weight:bold}}
.btns{{display:flex;gap:6px;margin-top:6px}}
.btns button{{flex:1;padding:6px;cursor:pointer;border:1px solid #bbb;background:#f4f4f4;border-radius:4px}}
.btns button.on{{background:#333;color:#fff}}
table.prec{{border-collapse:collapse;font-size:12px;margin-top:6px}}
table.prec td,table.prec th{{border:1px solid #ccc;padding:2px 8px;text-align:center}}
</style></head><body>
<div class="bar">
  max distance: <select id="d">
    <option value="0">0</option><option value="1">1</option><option value="2">2</option>
    <option value="3">3</option><option value="4">4</option><option value="5">5</option>
    <option value="6">6</option><option value="7">7</option><option value="8" selected>8</option></select>
  &nbsp; <label><input type="checkbox" id="diff"> different labels only</label>
  &nbsp; <label><input type="checkbox" id="obs"> same observer only</label>
  &nbsp; <label><input type="checkbox" id="unl"> unlabelled only</label>
  &nbsp; <label><input type="checkbox" id="smp"> sample only</label>
  &nbsp; <button onclick="makeSample()">Sample 20 per distance</button>
  &nbsp; showing <b id="n"></b> / {len(pairs)} pairs | labelled <b id="nl"></b>
  &nbsp; <button onclick="exportCsv()">Download CSV</button>
  &nbsp; <button onclick="if(confirmReset())resetAll()">Clear labels</button>
  <table class="prec" id="prec"></table>
</div>
{''.join(cards)}
<script>
const KEY = 'cvcy_phash_labels_v1', SKEY = 'cvcy_phash_sample_v1';
const cards = [...document.querySelectorAll('.card')];
let labels = {{}}, sample = new Set();
try {{ labels = JSON.parse(localStorage.getItem(KEY) || '{{}}'); }} catch(e) {{ labels = {{}}; }}
try {{ sample = new Set(JSON.parse(localStorage.getItem(SKEY) || '[]')); }} catch(e) {{ sample = new Set(); }}
function save() {{
  try {{ localStorage.setItem(KEY, JSON.stringify(labels)); localStorage.setItem(SKEY, JSON.stringify([...sample])); }} catch(e) {{}}
}}
function paint(c) {{
  const l = labels[c.dataset.pid];
  c.classList.remove('lA','lB','lC'); if (l) c.classList.add('l' + l);
  c.querySelectorAll('.btns button').forEach(b => b.classList.toggle('on', b.dataset.l === l));
  c.querySelector('.tag').textContent = l ? ({{A:'A: same photo',B:'B: same session',C:'C: different'}})[l] : 'unlabelled';
}}
function setLabel(btn) {{
  const c = btn.closest('.card'), l = btn.dataset.l;
  if (labels[c.dataset.pid] === l) delete labels[c.dataset.pid]; else labels[c.dataset.pid] = l;
  save(); paint(c); apply();
}}
function makeSample() {{
  // 20 random pairs per distance value; seeded so the same sample comes back
  let seed = 12345; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const byD = {{}};
  cards.forEach(c => (byD[c.dataset.d] = byD[c.dataset.d] || []).push(c.dataset.pid));
  sample = new Set();
  Object.values(byD).forEach(list => {{
    const a = list.slice();
    for (let i = a.length - 1; i > 0; i--) {{ const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }}
    a.slice(0, 20).forEach(p => sample.add(p));
  }});
  document.getElementById('smp').checked = true; save(); apply();
}}
function precTable() {{
  const s = {{}};
  cards.forEach(c => {{
    const d = c.dataset.d, l = labels[c.dataset.pid];
    s[d] = s[d] || {{total:0, checked:0, A:0, B:0, C:0}};
    s[d].total++; if (l) {{ s[d].checked++; s[d][l]++; }}
  }});
  let h = '<tr><th>distance</th><th>pairs</th><th>checked</th><th>A</th><th>B</th><th>C</th><th>duplicate (A+B) / checked</th></tr>';
  Object.keys(s).sort((a,b)=>a-b).forEach(d => {{
    const r = s[d], p = r.checked ? ((r.A + r.B) / r.checked * 100).toFixed(0) + '%' : '-';
    h += `<tr><td>${{d}}</td><td>${{r.total}}</td><td>${{r.checked}}</td><td>${{r.A}}</td><td>${{r.B}}</td><td>${{r.C}}</td><td>${{p}}</td></tr>`;
  }});
  document.getElementById('prec').innerHTML = h;
}}
function apply() {{
  const d = +document.getElementById('d').value;
  const diff = document.getElementById('diff').checked, obs = document.getElementById('obs').checked;
  const unl = document.getElementById('unl').checked, smp = document.getElementById('smp').checked;
  let n = 0;
  cards.forEach(c => {{
    const ok = (+c.dataset.d <= d) && (!diff || c.dataset.sameSp === '0') && (!obs || c.dataset.sameObs === '1')
            && (!unl || !labels[c.dataset.pid]) && (!smp || sample.has(c.dataset.pid));
    c.style.display = ok ? 'inline-block' : 'none'; if (ok) n++;
  }});
  document.getElementById('n').textContent = n;
  document.getElementById('nl').textContent = Object.keys(labels).length;
  precTable();
}}
function exportCsv() {{
  let t = 'val_image,train_image,distance,same_observer,same_species,label,is_duplicate,remove_image\\n';
  cards.forEach(c => {{
    const l = labels[c.dataset.pid]; if (!l) return;
    const dup = (l === 'A' || l === 'B');
    t += [c.dataset.val, c.dataset.train, c.dataset.d, c.dataset.sameObs, c.dataset.sameSp, l, dup ? 1 : 0, dup ? c.dataset.val : ''].join(',') + '\\n';
  }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([t], {{type: 'text/csv'}}));
  a.download = 'phash_labels.csv'; a.click();
}}
function confirmReset() {{ return document.getElementById('nl').textContent === '0' || window.prompt('Type CLEAR to delete all labels') === 'CLEAR'; }}
function resetAll() {{ labels = {{}}; save(); cards.forEach(paint); apply(); }}
['d','diff','obs','unl','smp'].forEach(id => document.getElementById(id).addEventListener('change', apply));
cards.forEach(paint); apply();
</script></body></html>"""

OUT.write_text(page, encoding="utf-8")
print("saved:", OUT.resolve(), f"({len(pairs)} pairs)")
webbrowser.open(OUT.resolve().as_uri())
