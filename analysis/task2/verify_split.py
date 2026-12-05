# verify_split.py
# Checks the new split: are there still near-duplicates between splits/train.txt and dev+test?
#   1. confirmed duplicates (labelled A/B) still crossing train <-> eval  -> must be 0
#   2. every pHash / DINOv2 candidate pair still crossing, by level and label (A/B/C/unlabelled)
#   3. a gallery of the closest remaining pairs, to look at by eye
#
# Usage (inside the kit folder, after split.py):
#   python verify_split.py
#   python verify_split.py --top 100      # pairs shown in the gallery

import argparse
import html
import webbrowser
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=60)
a = ap.parse_args()

KIT = Path(".").resolve()
D = KIT / "dup_check_output"
train = set(Path("splits/train.txt").read_text().split())
dev = set(Path("splits/dev.txt").read_text().split())
test = set(Path("splits/test.txt").read_text().split())
evalset = dev | test
meta = pd.read_csv("data/metadata.csv", dtype={"image_id": str, "observer_id": str}).set_index("image_id")
print(f"train {len(train)} | dev {len(dev)} | test {len(test)}")


def side(i):
    return "dev" if i in dev else "test" if i in test else "train" if i in train else "out"


# ---------- labels ----------
lab = {}
for f in ["phash_labels.csv", "dino_labels.csv"]:
    p = D / f
    if p.exists():
        d = pd.read_csv(p, dtype={"val_image": str, "train_image": str})
        for r in d.itertuples():
            lab[(r.val_image, r.train_image)] = r.label

# ---------- 1. confirmed duplicates ----------
u = pd.read_csv(D / "duplicates_union.csv", dtype={"val_image": str, "train_image": str})
left = u[u.val_image.isin(evalset) & u.train_image.isin(train)]
print("\n===== 1. confirmed duplicates (A/B) still between train and dev/test =====")
print(f"{len(left)} of {len(u)} labelled duplicate pairs" + ("  -> OK" if len(left) == 0 else "  -> PROBLEM"))
if len(left):
    print(left.to_string(index=False))

# ---------- 2. all candidate pairs still crossing ----------
rows = []
ph = D / "val_train_near_duplicates.csv"
if ph.exists():
    d = pd.read_csv(ph, dtype={"val_image": str, "train_image": str})
    for r in d.itertuples():
        rows.append(("pHash", r.val_image, r.train_image, f"distance {r.distance}", -r.distance / 64, r.same_observer))
dn = D / "dino_pairs.csv"
if dn.exists():
    d = pd.read_csv(dn, dtype={"val_image": str, "train_image": str})
    for r in d.itertuples():
        rows.append(("DINOv2", r.val_image, r.train_image, f"sim {r.sim:.3f}", r.sim, r.same_observer))
c = pd.DataFrame(rows, columns=["method", "val_image", "train_image", "score", "rank", "same_observer"])
c = c[c.val_image.isin(evalset) & c.train_image.isin(train)].copy()
c["label"] = [lab.get((v, t), "unlabelled") for v, t in zip(c.val_image, c.train_image)]
c["eval_side"] = c.val_image.map(side)
c["level"] = c.score.str.replace(r"sim (0\.\d)\d*", lambda m: f"sim {m.group(1)}x", regex=True)

print("\n===== 2. candidate pairs still between train and dev/test =====")
print(f"{len(c)} pairs ({c.val_image.nunique()} eval images)")
print(pd.crosstab([c.method, c.level, c.same_observer.map({True: 'same observer', False: 'other observer'})],
                  c.label).to_string())
unl = c[c.label == "unlabelled"]
print(f"\nunlabelled pairs still crossing: {len(unl)}  (pairs the galleries never showed; check them below)")

# ---------- 3. gallery of the closest remaining pairs ----------
show = c.sort_values("rank", ascending=False).head(a.top)


def fig(iid, tag):
    r = meta.loc[iid]
    uri = (KIT / "data" / "images" / f"{iid}.jpg").as_uri()
    return (f'<figure><img src="{uri}" loading="lazy"><figcaption>{tag} {iid}<br><i>{html.escape(r.species)}</i>'
            f'<br>observer {r.observer_id} | {html.escape(str(r.date))}</figcaption></figure>')


cards = "".join(f"""
<div class="card {r.label}"><div class="head">{r.method} {r.score} | observer: {'same' if r.same_observer else 'other'}
 | label: <b>{r.label}</b></div><div class="row">{fig(r.train_image, 'TRAIN')}{fig(r.val_image, r.eval_side.upper())}</div></div>"""
                for r in show.itertuples())
page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Closest remaining pairs</title><style>
body{{font-family:Arial,sans-serif;margin:16px;background:#fafafa}}
.card{{display:inline-block;vertical-align:top;margin:8px;padding:8px;background:#fff;border:2px solid #ddd;border-radius:6px}}
.card.unlabelled{{border-color:#e90}} .card.A,.card.B{{border-color:#d33}}
.row{{display:flex;gap:8px}} figure{{margin:0;width:260px}} img{{width:260px;height:195px;object-fit:contain;background:#eee}}
figcaption{{font-size:12px}} .head{{font-size:13px;margin-bottom:6px}}
</style></head><body><h3>{len(show)} closest train / eval pairs that remain after the split
(orange border = never labelled, red = labelled duplicate)</h3>{cards}</body></html>"""
out = D / "verify_split.html"
out.write_text(page, encoding="utf-8")
print(f"\ngallery of the {len(show)} closest remaining pairs: {out}")
webbrowser.open(out.as_uri())
