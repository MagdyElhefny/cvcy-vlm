# show_removed_train.py
# Gallery of the train images that split.py removed from training,
# each shown next to the val image it duplicates, with the reason.
#
# Usage (inside the kit folder, after split.py):
#   python show_removed_train.py

import html
import re
import webbrowser
from pathlib import Path

import pandas as pd

KIT = Path(".").resolve()
IMG_DIR = KIT / "data" / "images"
ISSUES = KIT / "dup_check_output" / "split_issues.csv"
OUT = KIT / "dup_check_output" / "removed_train.html"

meta = pd.read_csv(KIT / "data" / "metadata.csv", dtype={"image_id": str, "observer_id": str, "observation_id": str})
meta = meta.set_index("image_id")
iss = pd.read_csv(ISSUES, dtype={"image_id": str})
iss = iss[iss.issue != "exact_duplicate_in_val"].reset_index(drop=True)


def other_image(evidence):
    m = re.search(r"with (img_\d+)", str(evidence))
    return m.group(1) if m else None


iss["val_image"] = iss.evidence.map(other_image)
iss["label"] = iss.evidence.str.extract(r"labelled_([ABC])_")[0].fillna("")
iss["method"] = iss.evidence.str.extract(r"labelled_[ABC]_(pHash|DINOv2)")[0].fillna("")


def fig(iid, side):
    if iid is None or iid not in meta.index:
        return f'<figure><div class="none">no linked image</div><figcaption>{side}</figcaption></figure>'
    r = meta.loc[iid]
    uri = (IMG_DIR / f"{iid}.jpg").resolve().as_uri()
    return (f'<figure><img src="{uri}" loading="lazy"><figcaption>{side} {iid}<br><i>{html.escape(r.species)}</i>'
            f'<br>observer {r.observer_id} | obs {r.observation_id}<br>{html.escape(str(r.date))}</figcaption></figure>')


cards = []
for r in iss.itertuples():
    same_obs = (r.val_image in meta.index and meta.loc[r.image_id, "observer_id"] == meta.loc[r.val_image, "observer_id"])
    cards.append(f"""
<div class="card" data-label="{r.label}" data-method="{r.method}" data-obs="{int(bool(same_obs))}">
  <div class="head"><b>{html.escape(r.issue)}</b> | label {r.label or '-'} | {r.method or '-'}
    | observer: {'same' if same_obs else 'other'}<br><span class="ev">{html.escape(str(r.evidence))}</span></div>
  <div class="row">{fig(r.image_id, 'TRAIN (removed)')}{fig(r.val_image, ('VAL (kept)' if (r.val_image in meta.index and meta.loc[r.val_image, 'split'] == 'val') else 'TRAIN (linked)'))}</div>
</div>""")

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Train images removed by split.py</title>
<style>
body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
.bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:5}}
.card{{display:inline-block;vertical-align:top;margin:8px;padding:8px;background:#fff;border:1px solid #ddd;border-radius:6px}}
.row{{display:flex;gap:8px}} figure{{margin:0;width:280px}}
img{{width:280px;height:210px;object-fit:contain;background:#eee}}
.none{{width:280px;height:210px;background:#f3f3f3;display:flex;align-items:center;justify-content:center;color:#999}}
figcaption{{font-size:12px;margin-top:4px}} .head{{font-size:13px;margin-bottom:6px;max-width:570px}}
.ev{{color:#666;font-size:11px}}
</style></head><body>
<div class="bar">
  <b>{len(iss)}</b> train images removed from training.
  &nbsp; label: <select id="lab"><option value="all">all</option><option>A</option><option>B</option></select>
  &nbsp; method: <select id="met"><option value="all">all</option><option>pHash</option><option>DINOv2</option></select>
  &nbsp; observer: <select id="obs"><option value="all">all</option><option value="1">same</option><option value="0">other</option></select>
  &nbsp; showing <b id="n"></b>
</div>
{''.join(cards)}
<script>
const cards=[...document.querySelectorAll('.card')];
function apply(){{
  const l=document.getElementById('lab').value, m=document.getElementById('met').value, o=document.getElementById('obs').value;
  let n=0;
  cards.forEach(c=>{{
    const ok=(l==='all'||c.dataset.label===l)&&(m==='all'||c.dataset.method===m)&&(o==='all'||c.dataset.obs===o);
    c.style.display=ok?'inline-block':'none'; if(ok)n++;
  }});
  document.getElementById('n').textContent=n;
}}
['lab','met','obs'].forEach(id=>document.getElementById(id).addEventListener('change',apply));
apply();
</script></body></html>"""

OUT.write_text(page, encoding="utf-8")
print(f"{len(iss)} removed train images")
print(iss.issue.value_counts().to_string())
print("by label:", iss.label.value_counts().to_dict(), "| by method:", iss.method.value_counts().to_dict())
print("saved:", OUT)
webbrowser.open(OUT.as_uri())
