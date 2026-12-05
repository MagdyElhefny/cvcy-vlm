# show_dino_pairs.py
# Labelling gallery for DINOv2 val/train pairs — same buttons and CSV layout as show_pairs.py (pHash).
# For each pair: "Same photo" (A), "Same scene / session" (B), "Different" (C).
# Live table: per similarity band and observer (same / other), checked pairs and duplicate rate.
#
# Usage (inside the kit folder, after dino_check.py):
#   python show_dino_pairs.py
# Then save the downloaded file as dup_check_output/dino_labels.csv

import html
import webbrowser
from pathlib import Path

import pandas as pd

KIT = Path(".")   # run from the repo root (data/ and components/ copied from the kit)
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"
CSV = OUT_DIR / "dino_pairs.csv"
OUT = OUT_DIR / "dino_gallery_label.html"

pairs = pd.read_csv(CSV, dtype={"val_image": str, "train_image": str, "phash_distance": str}).fillna({"phash_distance": ""})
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

OUT.write_text(page, encoding="utf-8")
print("saved:", OUT.resolve(), f"({len(pairs)} pairs)")
webbrowser.open(OUT.resolve().as_uri())
