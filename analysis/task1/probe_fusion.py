# probe_fusion.py
# Reverse-engineers what fuse.py actually does, from its outputs.
# For each val image: who answered, who agrees, which component the final answer came from.
#
# Usage (inside the kit folder):
#   python fusion/fuse.py --vlm components/val_base_vlm.jsonl     --out fused_base.jsonl
#   python fusion/fuse.py --vlm components/val_teammate_vlm.jsonl --out fused_teammate.jsonl
#   python probe_fusion.py --vlm components/val_base_vlm.jsonl     --fused fused_base.jsonl
#   python probe_fusion.py --vlm components/val_teammate_vlm.jsonl --fused fused_teammate.jsonl

import argparse
import json

import pandas as pd


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print(f"{path}: {len(rows)} lines | fields: {sorted(rows[0].keys())}")
    df = pd.DataFrame(rows)
    df["image_id"] = df["image_id"].astype(str)
    df["species"] = df["species"].fillna("")
    return df.drop_duplicates("image_id").set_index("image_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="components/val_clip.jsonl")
    ap.add_argument("--spec", default="components/val_specialist.jsonl")
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--fused", required=True)
    ap.add_argument("--meta", default="data/metadata.csv")
    a = ap.parse_args()

    clip, spec, vlm, fused = load(a.clip), load(a.spec), load(a.vlm), load(a.fused)
    meta = pd.read_csv(a.meta, dtype={"image_id": str}).set_index("image_id")

    df = pd.DataFrame({
        "C": clip.species, "S": spec.species, "V": vlm.species,
    }).join(fused.species.rename("F"), how="inner")
    df = df.join(meta.species.rename("truth"), how="left").fillna("")

    # pattern of who answered and who agrees, e.g. "C=S=V", "C=S,V-", "C,S,V all differ"
    def pattern(r):
        ans = {k: r[k] for k in "CSV" if r[k] != ""}
        if not ans:
            return "none answered"
        groups = {}
        for k, v in ans.items():
            groups.setdefault(v, []).append(k)
        parts = sorted(("=".join(g) for g in groups.values()), key=len, reverse=True)
        missing = "".join(k for k in "CSV" if k not in ans)
        return ",".join(parts) + (f" | {missing} not sure" if missing else "")

    def source(r):
        if r.F == "":
            return "not sure"
        src = [k for k in "CSV" if r[k] == r.F]
        return "=".join(src) if src else "OTHER (none of C/S/V!)"

    df["pattern"] = df.apply(pattern, axis=1)
    df["final_from"] = df.apply(source, axis=1)
    df["correct"] = (df.F != "") & (df.F == df.truth)
    df["wrong"] = (df.F != "") & (df.F != df.truth)

    pd.set_option("display.width", 200, "display.max_rows", 200)
    print("\n===== what fuse.py outputs for each agreement pattern =====")
    tab = pd.crosstab(df.pattern, df.final_from, margins=True)
    print(tab.to_string())

    print("\n===== per pattern: how often the system is right / wrong =====")
    g = df.groupby("pattern").agg(n=("F", "size"), correct=("correct", "mean"), wrong=("wrong", "mean"))
    print(g.sort_values("n", ascending=False).round(3).to_string())

    n = len(df)
    ans = df.F != ""
    print(f"\nTOTAL n={n} | accuracy={df.correct.mean():.3f} | coverage={ans.mean():.3f} "
          f"| wrong when answering={(df.wrong.sum()/max(ans.sum(),1)):.3f}")
    print(f"VLM says 'not sure' on {(df.V=='').mean():.1%} of images")

    # extra fields (confidence etc.) — summarise if present
    for name, d in [("clip", clip), ("specialist", spec), ("vlm", vlm)]:
        extra = [c for c in d.columns if c not in ("species",)]
        for c in extra:
            if pd.api.types.is_numeric_dtype(d[c]):
                print(f"{name}.{c}: min={d[c].min():.3f} median={d[c].median():.3f} max={d[c].max():.3f}")


if __name__ == "__main__":
    main()
