# check_duplicates.py
# Finds near-duplicate images between train and val (and inside each split)
# using perceptual hashing (pHash). Runs locally, no Colab needed.

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ============ 0. settings (edit these) ============
            # <-- the kit folder on your PC
from pathlib import Path

KIT = Path(r"D:\Downloads\CVCY-VLM4_kit\CVCY-VLM4")
META_CSV = KIT / "data" / "metadata.csv"
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"

THRESH = 8        # hamming distance on 64-bit pHash: 0 = identical, <=8 = very similar
REMOVE_THRESH = 4 # stricter cut used to build val_clean.csv
HASH_SIZE = 8     # 8x8 -> 64 bits
WORKERS = 4
N_SHOW = 8        # how many closest pairs to draw

OUT_DIR.mkdir(exist_ok=True)


# ============ helpers ============
def compute_hash(image_id):
    p = IMG_DIR / f"{image_id}.jpg"
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im.convert("RGB"), hash_size=HASH_SIZE)
        return image_id, h.hash.flatten()
    except Exception:
        return image_id, None


def hamming_chunks(SA, SB, thresh, chunk=1000, upper_only=False):
    """Yield (i, j, dist) for all pairs with hamming distance <= thresh.
    SA, SB are +1/-1 float32 matrices. Chunked so memory stays small."""
    nbits = SA.shape[1]
    I, J, Dv = [], [], []
    for s in range(0, len(SA), chunk):
        block = SA[s:s + chunk]
        D = ((nbits - block @ SB.T) / 2).astype(np.int16)
        i, j = np.where(D <= thresh)
        d = D[i, j]
        i = i + s
        if upper_only:
            keep = j > i
            i, j, d = i[keep], j[keep], d[keep]
        I.append(i); J.append(j); Dv.append(d)
    return np.concatenate(I), np.concatenate(J), np.concatenate(Dv)


def show_pairs(df, n, path):
    n = min(n, len(df))
    if n == 0:
        print("no pairs to show")
        return
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.2 * n))
    axes = np.atleast_2d(axes)
    for r in range(n):
        row = df.iloc[r]
        for c, (col, tag, sp_col) in enumerate([
            ("val_image", "VAL", "val_species"),
            ("train_image", "TRAIN", "train_species"),
        ]):
            with Image.open(IMG_DIR / f"{row[col]}.jpg") as im:
                axes[r, c].imshow(im.convert("RGB"))
            axes[r, c].set_title(f"{tag} {row[col]}\n{row[sp_col]} | d={row.distance}", fontsize=9)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)
    print("saved figure:", path)


def main():
    # ============ 1. load metadata ============
    assert META_CSV.exists(), f"metadata not found: {META_CSV}"
    assert IMG_DIR.exists(), f"images folder not found: {IMG_DIR}"

    meta = pd.read_csv(META_CSV)
    print("shape:", meta.shape)
    print(meta["date"].head(5).tolist())
    meta["date_parsed"] = pd.to_datetime(meta["date"], format="mixed", errors="coerce")
    print("bad dates:", meta["date_parsed"].isna().sum(), "/", len(meta))

    # ============ 2. hash every image ============
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(tqdm(ex.map(compute_hash, meta["image_id"]), total=len(meta), desc="hashing"))

    ok = {iid: h for iid, h in results if h is not None}
    failed = [iid for iid, h in results if h is None]
    print(f"hashed: {len(ok)} | failed/missing: {len(failed)}")
    if failed:
        pd.Series(failed, name="image_id").to_csv(OUT_DIR / "failed_images.csv", index=False)
    assert ok, "No image could be hashed. Check IMG_DIR."

    meta = meta[meta["image_id"].isin(ok)].reset_index(drop=True)
    H = np.stack([ok[i] for i in meta["image_id"]]).astype(np.float32)
    S = 2 * H - 1  # +1 / -1

    train_idx = np.where(meta["split"] == "train")[0]
    val_idx = np.where(meta["split"] == "val")[0]

    # ============ 3. val vs train near-duplicates ============
    vi, ti, d = hamming_chunks(S[val_idx], S[train_idx], THRESH)
    v = meta.loc[val_idx[vi]].reset_index(drop=True)
    t = meta.loc[train_idx[ti]].reset_index(drop=True)

    pairs = pd.DataFrame({
        "val_image": v["image_id"],
        "train_image": t["image_id"],
        "distance": d,
        "val_species": v["species"],
        "train_species": t["species"],
        "val_observer": v["observer_id"],
        "train_observer": t["observer_id"],
        "val_obs": v["observation_id"],
        "train_obs": t["observation_id"],
    })
    pairs["same_observer"] = pairs["val_observer"] == pairs["train_observer"]
    pairs["same_species"] = pairs["val_species"] == pairs["train_species"]
    pairs = pairs.sort_values("distance").reset_index(drop=True)
    pairs.to_csv(OUT_DIR / "val_train_near_duplicates.csv", index=False)

    # ============ 4. summary ============
    print("\n========== SUMMARY ==========")
    print(f"val images: {len(val_idx)} | train images: {len(train_idx)}")
    print(f"pairs with distance <= {THRESH}: {len(pairs)}")
    n_aff = pairs["val_image"].nunique()
    print(f"unique val images with a near-duplicate in train: {n_aff} ({n_aff / len(val_idx):.1%} of val)")
    print(f"exact matches (distance 0): {(pairs.distance == 0).sum()}")
    print(f"pairs from the SAME observer: {pairs.same_observer.sum()}")
    print(f"pairs with DIFFERENT species label: {(~pairs.same_species).sum()}  (label noise?)")
    print("\ndistance histogram:")
    print(pairs.distance.value_counts().sort_index())

    shared_obs = set(meta.loc[train_idx, "observer_id"]) & set(meta.loc[val_idx, "observer_id"])
    n_val_shared = meta.loc[val_idx, "observer_id"].isin(shared_obs).sum()
    print(f"\nshared observers: {len(shared_obs)}")
    print(f"val images from observers also in train: {n_val_shared} / {len(val_idx)} "
          f"({n_val_shared / len(val_idx):.1%})")

    # ============ 5. duplicates inside the same split ============
    def within_split(idx, name):
        i, j, dd = hamming_chunks(S[idx], S[idx], THRESH, upper_only=True)
        a = meta.loc[idx[i]].reset_index(drop=True)
        b = meta.loc[idx[j]].reset_index(drop=True)
        df = pd.DataFrame({
            "img_a": a["image_id"], "img_b": b["image_id"], "distance": dd,
            "obs_a": a["observation_id"], "obs_b": b["observation_id"],
            "observer_a": a["observer_id"], "observer_b": b["observer_id"],
        })
        df = df[df.obs_a != df.obs_b]  # same observation = expected, skip
        df.sort_values("distance").to_csv(OUT_DIR / f"within_{name}_near_duplicates.csv", index=False)
        print(f"{name}: {len(df)} near-duplicate pairs across DIFFERENT observations")

    print()
    within_split(val_idx, "val")
    within_split(train_idx, "train")

    # ============ 6. visualize the closest pairs ============
    show_pairs(pairs, N_SHOW, OUT_DIR / "closest_pairs.png")

    # ============ 7. cleaned val list ============
    leaky_val = set(pairs.loc[pairs.distance <= REMOVE_THRESH, "val_image"])
    val_df = meta.loc[val_idx]
    val_clean = val_df[~val_df["image_id"].isin(leaky_val)]
    val_clean.to_csv(OUT_DIR / "val_clean.csv", index=False)
    print(f"\nval_clean.csv saved: {len(val_clean)} images "
          f"(removed {len(leaky_val)} with distance <= {REMOVE_THRESH} to a train image)")
    print("all outputs in:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()