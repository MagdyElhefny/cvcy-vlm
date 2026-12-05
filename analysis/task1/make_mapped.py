# make_mapped.py
# Maps every component's species names to canonical scientific names (taxonomy.csv synonyms / common names)
# and writes *_mapped.jsonl files used by compare.py.
#
# Usage (inside the kit folder):
#   python make_mapped.py

import json
import re
from pathlib import Path

import pandas as pd

FILES = ["val_clip.jsonl", "val_specialist.jsonl", "val_base_vlm.jsonl", "val_teammate_vlm.jsonl"]


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


tax = pd.read_csv("taxonomy.csv")
canon = set(tax.scientific_name.astype(str).str.strip())
lookup = {norm(s): s for s in canon}
for _, r in tax.iterrows():
    for c in ("common_name", "synonyms"):
        if pd.notna(r[c]):
            for alias in re.split(r"[;|,/]", str(r[c])):
                if alias.strip():
                    lookup.setdefault(norm(alias), str(r.scientific_name).strip())

for f in FILES:
    rows, changed = [], 0
    for line in Path("components", f).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        s = d.get("species") or ""
        m = lookup.get(norm(s), s) if s else ""
        changed += m != s
        rows.append(json.dumps({"image_id": str(d["image_id"]), "species": m}))
    out = Path(f.replace(".jsonl", "_mapped.jsonl"))
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"saved {out}  ({len(rows)} lines, {changed} names mapped)")
